"""s12 patch: is the face of a tracked person covered by a mask?"""

import logging
import os

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MASK_NAME = "Face Mask"
# at or above MAYBE a face is not matched to anybody; SURE_FRAMES frames at SURE that
# are at least half of the frames seen of a person confirm a mask
MASK_SURE = float(os.environ.get("FRIGATE_MASK_SURE", "0.8"))
MASK_MAYBE = 0.5
SURE_FRAMES = 2
# a masked face is often too unlike a face for the normal detection threshold
MASK_DETECTION_THRESHOLD = 0.5

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class MaskWatch:
    """Mask model (RGB 128x128, ImageNet normalisation, classes [mask, no mask])."""

    def __init__(self, model_path: str) -> None:
        self.session = None
        self.seen: dict[str, list[float]] = {}

        if not os.path.exists(model_path):
            logger.warning(f"No mask model at {model_path}, mask detection is off")
            return

        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(
                model_path, options, providers=["CPUExecutionProvider"]
            )
        except Exception as e:
            logger.error(f"Mask model could not be loaded, mask detection is off: {e}")

    def score(self, face: np.ndarray) -> float:
        rgb = cv2.cvtColor(cv2.resize(face, (128, 128)), cv2.COLOR_BGR2RGB)
        data = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        logits = self.session.run(
            None,
            {self.session.get_inputs()[0].name: np.ascontiguousarray(data[None])},
        )[0][0]
        odds = np.exp(logits - logits.max())
        return float(odds[0] / odds.sum())

    def look(self, object_id: str, face: np.ndarray) -> tuple[float, bool] | None:
        """None for a bare face, else (score, mask confirmed for this person)."""
        if self.session is None:
            return None

        score = self.score(face)
        history = self.seen.setdefault(object_id, [])
        history.append(score)
        del history[:-10]

        if score < MASK_MAYBE:
            return None

        sure = sum(s >= MASK_SURE for s in history)
        confirmed = sure >= SURE_FRAMES and sure * 2 >= len(history)
        logger.debug(f"Mask score {score:.2f} for {object_id}, confirmed: {confirmed}")
        return score, confirmed

    def forget(self, object_id: str) -> None:
        self.seen.pop(object_id, None)
