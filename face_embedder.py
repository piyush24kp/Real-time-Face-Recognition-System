"""
Face embedding module — wraps DeepFace to generate identity vectors.

Workflow:
  1. Caller provides a pre-cropped face region (BGR numpy array).
  2. We convert to RGB and resize to the model's expected input.
  3. DeepFace.represent() runs the embedding model with detection skipped
     (we already have the face crop).
  4. Returns a flat float32 numpy array (128-d for FaceNet).

First call triggers a one-time model weight download (~90 MB for FaceNet).
"""

from __future__ import annotations

import cv2
import numpy as np
from deepface import DeepFace

import config


# Expected square input size for each model
_INPUT_SIZE = {
    "Facenet":    160,
    "Facenet512": 160,
    "VGG-Face":   224,
    "ArcFace":    112,
    "DeepFace":   152,
    "OpenFace":    96,
    "DeepID":      47,
}


class FaceEmbedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        self.input_size = _INPUT_SIZE.get(model_name, 160)
        self._warm_up()

    def _warm_up(self):
        """Load model weights by running a dummy inference (one-time)."""
        print(f"[Embedder] Loading {self.model_name} "
              f"(first run downloads weights — please wait) …")
        dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        try:
            DeepFace.represent(
                img_path=dummy,
                model_name=self.model_name,
                enforce_detection=False,
                detector_backend="skip",
            )
        except Exception:
            pass   # Weight download may succeed even if this call fails
        print(f"[Embedder] {self.model_name} ready  "
              f"(embedding dim: {self.embedding_dim()})")

    def embedding_dim(self) -> int:
        dims = {
            "Facenet": 128, "Facenet512": 512, "VGG-Face": 4096,
            "ArcFace": 512, "DeepFace": 4096, "OpenFace": 128, "DeepID": 160,
        }
        return dims.get(self.model_name, 128)

    # ── Public API ───────────────────────────────────────────────────────────

    def embed_crop(self, face_bgr: np.ndarray) -> np.ndarray | None:
        """
        Generate embedding for a pre-cropped face image (BGR).
        Returns flat float32 ndarray or None on failure.
        """
        if face_bgr is None or face_bgr.size == 0:
            return None
        try:
            rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            result = DeepFace.represent(
                img_path=rgb,
                model_name=self.model_name,
                enforce_detection=False,
                detector_backend="skip",
            )
            if result:
                return np.array(result[0]["embedding"], dtype=np.float32)
        except Exception:
            pass
        return None

    def extract_and_embed(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        padding: float = 0.15,
    ) -> np.ndarray | None:
        """
        Crop a face from *frame* using *bbox* (x, y, w, h), add contextual
        padding, resize to the model's input size, then embed.
        """
        x, y, w, h = bbox
        pad_x = int(w * padding)
        pad_y = int(h * padding)
        fh, fw = frame.shape[:2]

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_y)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return None

        resized = cv2.resize(crop, (self.input_size, self.input_size))
        return self.embed_crop(resized)
