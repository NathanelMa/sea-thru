"""
Object detection for Sea-thru, used both to evaluate recovered images and as a task metric:
    ObjectDetection: text-prompted (open-vocabulary) detector, YOLOE [1] or SAM 3 [2] - charts, sharks1, any object.
    ColorChart: finds a DGK color chart by its template and measures the gray-patch error psi of [3] (Eq. 18).

[1] A. Wang et al. YOLOE: Real-Time Seeing Anything. ICCV 2025 (Ultralytics, open weights).
[2] Meta AI. SAM 3: Segment Anything with Concepts, 2025 (gated weights on Hugging Face, not tested here).
[3] D. Akkaynak, T. Treibitz. Sea-thru: A Method for Removing Water From Underwater Images. CVPR 2019.
"""

from __future__ import annotations

__all__ = ["Detection", "ObjectDetection", "box_iou", "linear_to_display", "srgb_to_linear"]

from dataclasses import dataclass, field
from typing import Literal
import cv2
import numpy as np
from numpy.typing import NDArray

ND64 = NDArray[np.float64]
NDu8 = NDArray[np.uint8]

YOLOE_WEIGHTS = "yoloe-11s-seg.pt"
SAM3_MODEL = "facebook/sam3"


# -------------------------------------------------------------------------------------------------------------------- #
#                                              OBJECT DETECTION                                                        #
# -------------------------------------------------------------------------------------------------------------------- #

@dataclass
class Detection:
    """ One detected object: its prompt, confidence, box (x0, y0, x1, y1) and outline (N, 2), in image pixels """
    label: str
    confidence: float
    box: ND64
    polygon: ND64 = field(repr=False)


class ObjectDetection:
    """ Open-vocabulary object detector: finds the objects named by text prompts in an RGB image """

    _models: dict[tuple, object] = {}  # loaded once per (backend, weights, prompts)

    def __init__(self,
                 prompts: list[str],
                 backend: Literal["yoloe", "sam3"] = "yoloe",
                 weights: str = YOLOE_WEIGHTS,
                 conf: float = .05,
                 imgsz: int = 1280) -> None:
        """
        :param prompts: object names; any of them counts, e.g. ["shark"] or ["color checker", "color chart"].
        :param backend: "yoloe" (Ultralytics, open weights) or "sam3" (Meta, gated weights).
        :param weights: YOLOE weights file (yoloe backend).
        :param conf: least confidence kept. Low on purpose for hard images; callers filter further.
        :param imgsz: inference size of the long side (yoloe backend).
        """
        self.prompts = list(prompts)
        self.backend = backend
        self.weights = weights
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, image: NDu8, max_area: float = .5) -> list[Detection]:
        """
        Detect the prompted objects.
        :param image: RGB image, (H, W, 3) uint8.
        :param max_area: largest box, as a fraction of the image area ("the whole image" is not an object).
        :return: detections, most confident first.
        """
        found = self._detect_yoloe(image) if self.backend == "yoloe" else self._detect_sam3(image)
        h, w = image.shape[:2]
        found = [d for d in found if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) <= max_area * h * w]
        return sorted(found, key=lambda d: -d.confidence)

    def _model(self):
        """ The backend model, loaded once per session """
        key = (self.backend, self.weights, tuple(self.prompts))
        if key not in ObjectDetection._models:
            if self.backend == "yoloe":
                from ultralytics import YOLOE
                model = YOLOE(self.weights)
                model.set_classes(self.prompts, model.get_text_pe(self.prompts))
                ObjectDetection._models[key] = model
            else:
                import torch
                from transformers import Sam3Model, Sam3Processor
                device = "cuda" if torch.cuda.is_available() else "cpu"
                ObjectDetection._models[key] = (Sam3Model.from_pretrained(SAM3_MODEL).to(device).eval(),
                                                Sam3Processor.from_pretrained(SAM3_MODEL))
        return ObjectDetection._models[key]

    def _detect_yoloe(self, image: NDu8) -> list[Detection]:
        r = self._model().predict(np.ascontiguousarray(image[..., ::-1]), imgsz=self.imgsz, conf=self.conf,
                                  verbose=False)[0]  # BGR in
        if r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float64)
        confs = r.boxes.conf.cpu().numpy().astype(np.float64)
        classes = r.boxes.cls.cpu().numpy().astype(int)
        polygons = r.masks.xy if r.masks is not None else [None] * len(boxes)
        found = []
        for box, conf, cls, poly in zip(boxes, confs, classes, polygons):
            if poly is None or len(poly) < 3:  # no mask: the box is the outline
                poly = np.array([[box[0], box[1]], [box[0], box[3]], [box[2], box[3]], [box[2], box[1]]])
            found.append(Detection(self.prompts[cls], float(conf), box, np.asarray(poly, dtype=np.float64)))
        return found

    def _detect_sam3(self, image: NDu8) -> list[Detection]:
        import torch
        from PIL import Image
        model, processor = self._model()
        found = []
        for prompt in self.prompts:
            inputs = processor(images=Image.fromarray(image), text=prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model(**inputs)
            res = processor.post_process_instance_segmentation(outputs, threshold=self.conf, mask_threshold=.5,
                                                               target_sizes=inputs.get("original_sizes").tolist())[0]
            for mask, score in zip(res["masks"], res["scores"]):
                m = np.asarray(mask.cpu(), dtype=np.uint8)
                contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                poly = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
                x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
                found.append(Detection(prompt, float(score), np.array([x, y, x + w, y + h], np.float64), poly))
        return found


# -------------------------------------------------------------------------------------------------------------------- #
#                                                   HELPERS                                                            #
# -------------------------------------------------------------------------------------------------------------------- #

def srgb_to_linear(x: ND64) -> ND64:
    """ sRGB decoding (IEC 61966-2-1), x in [0, 1] """
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_display(I: ND64, p: float = 99.5) -> NDu8:
    """
    8-bit sRGB view of a linear image: exposure by its p-th percentile, sRGB encoding; NaN -> black.
    :param I: linear RGB image, (H, W, 3).
    :param p: percentile mapped to white.
    :return: (H, W, 3) uint8.
    """
    I = np.nan_to_num(I.astype(np.float64))
    x = np.clip(I / max(float(np.percentile(I, p)), 1e-8), 0., 1.)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1. / 2.4) - 0.055)
    return np.round(x * 255.).astype(np.uint8)


def box_iou(a: ND64, b: ND64) -> float:
    """ Intersection over union of two boxes (x0, y0, x1, y1) """
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0. else 0.
