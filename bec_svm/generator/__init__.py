import cv2
import numpy as np

try:
    from . import generator_ops
except ImportError:
    generator_ops = None


class _PythonDetector:
    def __init__(self, resolution, threshold=0.88, candidate_num=1, min_area=25):
        self.resolution = resolution
        self.candidate_num = candidate_num
        self.min_area = min_area

    def detect(self, events):
        width, height = self.resolution
        image = np.zeros((height, width), dtype=np.uint8)
        xs = events[:, 1].astype(np.int32)
        ys = events[:, 2].astype(np.int32)
        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        image[ys[valid], xs[valid]] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        image = cv2.erode(cv2.dilate(image, kernel), kernel)
        contours = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]

        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(cv2.approxPolyDP(contour, 3, True))
            if w * h >= self.min_area:
                boxes.append([x / width, y / height, w / width, h / height])

        boxes.sort(key=lambda box: box[2] * box[3], reverse=True)
        return boxes[:self.candidate_num]


_Detector = generator_ops.Detector if generator_ops is not None else _PythonDetector


class BinaryEventContour(_Detector):
    def __init__(self, 
                 resolution, 
                 threshold: float = 0.88, 
                 candidate_num: int = 1, 
                 min_area: int = 25) -> None:
        super().__init__(resolution, 
                         threshold=threshold, 
                         candidate_num=candidate_num,
                         min_area=min_area)

    def detect(self, sample):
        if sample['events'] is None:
            return []

        return super().detect(sample['events'])
