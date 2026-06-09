import cv2
import math
import numpy as np

try:
    from . import extractor_ops
except ImportError:
    extractor_ops = None

from feature_config import (
    CORE_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    TEMPORAL_CONTEXT_NAMES,
    build_feature_names,
)


_Converter = extractor_ops.Converter if extractor_ops is not None else object


class FeatExtractor(_Converter):
    def __init__(
        self,
        resolution,
        include_rgb_features=False,
        extended_features=True,
        temporal_context=True,
    ) -> None:
        if extractor_ops is not None:
            super().__init__(resolution)
        self.resolution = resolution
        self.include_rgb_features = include_rgb_features
        self.extended_features = extended_features
        self.temporal_context = temporal_context
        self.feature_names = build_feature_names(
            extended=extended_features,
            temporal=temporal_context,
        )
        self.base_feature_count = len(self.feature_names)

    def _events_in_box(self, events, box):
        if events is None or len(events) == 0:
            return events

        width, height = self.resolution
        box_x = box[0] * width
        box_y = box[1] * height
        box_w = max(box[2] * width, 1)
        box_h = max(box[3] * height, 1)
        idn = np.logical_and(
            np.logical_and(events[:, 1] >= box_x, events[:, 1] <= (box_x + box_w)),
            np.logical_and(events[:, 2] >= box_y, events[:, 2] <= (box_y + box_h)),
        )
        return events[idn]

    def process(self, sample, bboxes):
        if len(bboxes) == 0:
            return []

        events = sample.get("events")
        empty = events is None or len(events) == 0
        feats = []
        for box in bboxes:
            in_box = self._events_in_box(events, box) if not empty else events
            in_box_empty = in_box is None or len(in_box) == 0
            use_py = (
                empty
                or len(events) < 500
                or in_box_empty
                or self.extended_features
                or self.temporal_context
            )
            if extractor_ops is not None and not use_py:
                feat = super().process(events, box)
                if self.include_rgb_features:
                    feat = list(feat) + self.extract_rgb_feats(sample, box)
                feats.append(feat)
            else:
                feats.append(self.extract_feats(sample, box))

        return feats

    @staticmethod
    def _motion_stats(events, box, resolution):
        width, height = resolution
        box_x = box[0] * width
        box_y = box[1] * height
        box_w = max(box[2] * width, 1)
        box_h = max(box[3] * height, 1)

        if events is None or len(events) == 0:
            return 0.0, 0.0

        idn = (
            (events[:, 1] >= box_x)
            & (events[:, 1] <= (box_x + box_w))
            & (events[:, 2] >= box_y)
            & (events[:, 2] <= (box_y + box_h))
        )
        events = events[idn]
        if len(events) == 0:
            return 0.0, 0.0

        def project(window):
            image = np.zeros((height, width), dtype=np.uint8)
            xs = window[:, 1].astype(np.int32)
            ys = window[:, 2].astype(np.int32)
            valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            image[ys[valid], xs[valid]] = 255
            return image

        def largest_contour(image):
            contours = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if not contours:
                return np.array([[[0, 0]], [[1, 0]], [[1, 1]]], dtype=np.int32)
            return sorted(contours, key=cv2.contourArea, reverse=True)[0]

        def centroid(contour):
            moments = cv2.moments(contour)
            c_x = int(moments["m10"] / (moments["m00"] + np.finfo(float).eps))
            c_y = int(moments["m01"] / (moments["m00"] + np.finfo(float).eps))
            return c_x, c_y

        split = max(1, len(events) // 2)
        buffers = [events[:split], events[split:]] if split < len(events) else [events]
        contours = [largest_contour(project(buffer)) for buffer in buffers if len(buffer)]
        if not contours:
            return 0.0, 0.0
        areas = [cv2.contourArea(contour) + 1.0 for contour in contours]
        centroids = np.array([centroid(contour) for contour in contours])
        area_change = abs(areas[-1] - areas[0]) * len(areas) / sum(areas)
        if len(centroids) > 1:
            movement = float(np.linalg.norm(centroids[1:] - centroids[:-1], axis=1).sum())
        else:
            movement = 0.0
        return float(area_change), movement

    @staticmethod
    def _extended_stats(events):
        if events is None or len(events) == 0:
            return 0.0, 0.0, 0.0

        polarities = events[:, 3]
        on_count = float(np.sum(polarities > 0))
        off_count = float(np.sum(polarities <= 0))
        polarity_ratio = on_count / max(on_count + off_count, 1.0)

        if len(events) < 4:
            return polarity_ratio, 0.0, 0.0

        bins = np.array_split(events, 4)
        rates = [len(chunk) / max((chunk[-1, 0] - chunk[0, 0]) / 1_000_000.0, 1e-6) for chunk in bins if len(chunk) > 1]
        if not rates:
            return polarity_ratio, 0.0, 0.0
        rate_variance = float(np.var(rates))
        density_std = float(np.std(rates) / (np.mean(rates) + np.finfo(float).eps))
        return polarity_ratio, rate_variance, density_std

    def _temporal_context(self, sample, box):
        if not self.temporal_context:
            return []
        temporal_windows = sample.get("temporal_windows") or {}
        values = []
        for key in ("2x", "3x"):
            window = temporal_windows.get(key)
            area_change, movement = self._motion_stats(window, box, self.resolution)
            values.extend([area_change, movement])
        return values

    def extract_feats(self, sample, box):
        events = sample["events"]
        zero_count = len(self.feature_names)
        if self.include_rgb_features:
            zero_count += 6

        if events is None or len(events) == 0:
            feat = [0.0] * len(self.feature_names)
            if self.include_rgb_features:
                feat.extend(self.extract_rgb_feats(sample, box))
            return feat

        width, height = self.resolution

        box_x = box[0] * width
        box_y = box[1] * height
        box_w = max(box[2] * width, 1)
        box_h = max(box[3] * height, 1)

        idn = np.logical_and(
            np.logical_and(events[:, 1] >= box_x, events[:, 1] <= (box_x + box_w)),
            np.logical_and(events[:, 2] >= box_y, events[:, 2] <= (box_y + box_h)),
        )
        events = events[idn]
        if len(events) == 0:
            feat = [0.0] * len(self.feature_names)
            if self.include_rgb_features:
                feat.extend(self.extract_rgb_feats(sample, box))
            return feat

        def project(window):
            image = np.zeros((height, width))
            xs = window[:, 1].astype(np.int32)
            ys = window[:, 2].astype(np.int32)
            valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            image[ys[valid], xs[valid]] = 255
            return image.astype(np.uint8)

        def mcontour(count):
            contours = cv2.findContours(count, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if not contours:
                return np.array([[[0, 0]], [[1, 0]], [[1, 1]]], dtype=np.int32)
            contours = sorted(contours, key=lambda x: cv2.contourArea(x), reverse=True)
            return contours[0]

        def moment(contour):
            M = cv2.moments(contour)
            cX = int(M["m10"] / (M["m00"] + np.finfo(float).eps))
            cY = int(M["m01"] / (M["m00"] + np.finfo(float).eps))
            return cX, cY

        count = project(events)
        contour = mcontour(count)
        area = cv2.contourArea(contour)
        arc_length = cv2.arcLength(contour, True) + 1

        max_corners = 20
        corners = cv2.goodFeaturesToTrack(count, maxCorners=max_corners, qualityLevel=0.01, minDistance=10)

        buffer = np.split(events, [int(len(events) / 2)])
        buffer = [buf for buf in buffer if len(buf) != 0]
        buf_contours = [mcontour(project(buffer)) for buffer in buffer]
        buf_areas = [cv2.contourArea(buf_contour) + 1 for buf_contour in buf_contours]
        buf_moments = np.array([moment(buf_countour) for buf_countour in buf_contours])
        buf_movements = (
            np.array([buf_moments[i] - buf_moments[i - 1] for i in range(1, len(buf_moments))])
            if len(buf_moments) > 1
            else np.array([[0, 0]])
        )

        feat = [
            len(events) / (box_w * box_h),
            box_w / box_h,
            area / (box_w * box_h),
            4 * math.pi * area / arc_length**2,
            abs(buf_areas[-1] - buf_areas[0]) * len(buf_areas) / sum(buf_areas),
            np.linalg.norm(buf_movements, axis=1).sum(),
            0 if corners is None else len(corners) / max_corners,
        ]

        if self.extended_features:
            feat.extend(self._extended_stats(events))
        if self.temporal_context:
            feat.extend(self._temporal_context(sample, box))

        if self.include_rgb_features:
            feat.extend(self.extract_rgb_feats(sample, box))

        return feat

    def extract_rgb_feats(self, sample, box):
        image = sample.get("current_bgr")
        if image is None:
            return [0.0] * 6

        width, height = self.resolution
        x = max(0, min(width - 1, int(box[0] * width)))
        y = max(0, min(height - 1, int(box[1] * height)))
        w = max(1, int(box[2] * width))
        h = max(1, int(box[3] * height))
        crop = image[y : min(height, y + h), x : min(width, x + w)]
        if crop.size == 0:
            return [0.0] * 6

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0].astype(np.float32)
        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        val = hsv[:, :, 2].astype(np.float32) / 255.0
        fire_mask = (hue <= 35) & (sat >= 0.22) & (val >= 0.31)
        bright_mask = (val >= 0.72) & ((sat <= 0.38) | (hue <= 45))

        return [
            float(np.mean(sat)),
            float(np.mean(val)),
            float(np.std(val)),
            float(np.mean(fire_mask)),
            float(np.mean(bright_mask)),
            float(np.mean(hue) / 180.0),
        ]
