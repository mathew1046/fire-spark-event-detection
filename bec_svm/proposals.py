import cv2
import numpy as np

from generator import BinaryEventContour


def resize_bgr(image_path, target_width):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read frame: {image_path}")
    if target_width is None:
        return image
    height, width = image.shape[:2]
    if width == target_width:
        return image
    target_height = max(1, round(height * target_width / width))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def bgr_to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def box_iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return 0.0 if union <= 0 else inter / union


def _components(mask, min_area):
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    boxes = []
    height, width = mask.shape[:2]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area >= min_area:
            boxes.append(([x / width, y / height, w / width, h / height], area))
    return boxes


def _expand_box(box, scale, aspect_min=0.25, aspect_max=4.0):
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return box
    if w / h < aspect_min:
        w = h * aspect_min
    elif w / h > aspect_max:
        h = w / aspect_max
    cx = x + w / 2
    cy = y + h / 2
    w = min(1.0, w * scale)
    h = min(1.0, h * scale)
    x = max(0.0, min(1.0 - w, cx - w / 2))
    y = max(0.0, min(1.0 - h, cy - h / 2))
    return [x, y, w, h]


def _dedupe(scored_boxes, iou_threshold=0.75):
    kept = []
    for box, score in sorted(scored_boxes, key=lambda item: item[1], reverse=True):
        if all(box_iou_xywh(box, kept_box) < iou_threshold for kept_box, _ in kept):
            kept.append((box, score))
    return kept


def nms_detections(predictions, iou_threshold=0.4):
    by_label = {}
    for prediction in predictions:
        by_label.setdefault(prediction["label"], []).append(prediction)

    kept = []
    for label_predictions in by_label.values():
        selected = []
        for prediction in sorted(label_predictions, key=lambda item: item["score"], reverse=True):
            box = prediction.get("box", prediction.get("box_xywh_norm"))
            if all(
                box_iou_xywh(box, kept_prediction.get("box", kept_prediction.get("box_xywh_norm"))) < iou_threshold
                for kept_prediction in selected
            ):
                selected.append(prediction)
        kept.extend(selected)
    return kept


class HybridEventRgbProposer:
    def __init__(
        self,
        resolution,
        candidate_num=20,
        min_area=25,
        event_candidate_num=10,
        box_scale=1.15,
    ):
        self.resolution = resolution
        self.candidate_num = candidate_num
        self.min_area = min_area
        self.box_scale = box_scale
        self.event_detector = BinaryEventContour(
            resolution,
            candidate_num=event_candidate_num,
            min_area=min_area,
        )

    def detect(self, sample):
        boxes = []
        events = sample.get("events")
        if events is not None and len(events):
            for box in self.event_detector.detect(sample):
                boxes.append((_expand_box(box, self.box_scale), box[2] * box[3]))

        previous_gray = sample.get("previous_gray")
        current_gray = sample.get("current_gray")
        current_bgr = sample.get("current_bgr")
        if previous_gray is not None and current_gray is not None:
            boxes.extend(self._motion_boxes(previous_gray, current_gray))
        if current_bgr is not None:
            boxes.extend(self._color_boxes(current_bgr, previous_gray, current_gray))

        return [box for box, _ in _dedupe(boxes)[: self.candidate_num]]

    def _motion_boxes(self, previous_gray, current_gray):
        diff = cv2.absdiff(previous_gray, current_gray)
        _, mask = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)
        return [(_expand_box(box, 1.2), area) for box, area in _components(mask, self.min_area)]

    def _color_boxes(self, current_bgr, previous_gray, current_gray):
        hsv = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        fire = ((hue <= 35) & (sat >= 55) & (val >= 80)).astype(np.uint8) * 255
        bright = ((val >= 185) & ((sat <= 95) | (hue <= 45))).astype(np.uint8) * 255
        mask = cv2.bitwise_or(fire, bright)

        if previous_gray is not None and current_gray is not None:
            diff = cv2.absdiff(previous_gray, current_gray)
            _, motion = cv2.threshold(diff, 8, 255, cv2.THRESH_BINARY)
            motion = cv2.dilate(motion, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
            motion_color = cv2.bitwise_and(mask, motion)
            if cv2.countNonZero(motion_color) >= self.min_area:
                mask = cv2.bitwise_or(motion_color, cv2.bitwise_and(mask, cv2.dilate(motion_color, None, iterations=2)))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return [(_expand_box(box, 1.1), area) for box, area in _components(mask, self.min_area)]
