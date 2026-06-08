"""
Face detection module.

Backends:
  "opencv" — Haar Cascade (fast, frontal faces, ~1–5 ms/frame)
  "mtcnn"  — MTCNN        (accurate, handles angles, ~50–200 ms/frame)
             Falls back to OpenCV if the mtcnn package is missing.

All backends return bounding boxes as list[(x, y, w, h)] in the
coordinate space of the *original* (unscaled) frame.
"""

from __future__ import annotations

import cv2
import numpy as np

import config


class FaceDetector:
    def __init__(self, backend: str = config.DETECTION_BACKEND):
        self.backend = backend

        if backend == "opencv":
            self._init_haar()

        elif backend == "mtcnn":
            try:
                from mtcnn import MTCNN  # type: ignore
                self._mtcnn = MTCNN()
                print("[Detector] MTCNN")
            except ImportError:
                print("[Detector] MTCNN not installed (pip install mtcnn). "
                      "Falling back to OpenCV Haar Cascade.")
                self.backend = "opencv"
                self._init_haar()

        else:
            raise ValueError(f"Unknown detection backend '{backend}'. "
                             "Use 'opencv' or 'mtcnn'.")

    def _init_haar(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        print("[Detector] OpenCV Haar Cascade")

    # ── Public API ───────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return list of (x, y, w, h) bounding boxes."""
        if self.backend == "opencv":
            return self._detect_haar(frame)
        return self._detect_mtcnn(frame)

    # ── Private detection methods ─────────────────────────────────────────────

    def _detect_haar(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        scale = config.DETECTION_SCALE
        min_px = int(config.MIN_FACE_SIZE * scale)

        # Downscale + greyscale for speed
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cv2.equalizeHist(gray, gray)   # Improve contrast robustness

        raw = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_px, min_px),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if not isinstance(raw, np.ndarray) or len(raw) == 0:
            return []

        inv = 1.0 / scale
        boxes = []
        for (fx, fy, fw, fh) in raw:
            bw = int(fw * inv)
            bh = int(fh * inv)
            if bw >= config.MIN_FACE_SIZE and bh >= config.MIN_FACE_SIZE:
                boxes.append((int(fx * inv), int(fy * inv), bw, bh))
        return boxes

    def _detect_mtcnn(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mtcnn.detect_faces(rgb)
        boxes   = []
        for r in results:
            if r["confidence"] < 0.90:
                continue
            x, y, w, h = r["box"]
            x, y = max(0, x), max(0, y)
            if w >= config.MIN_FACE_SIZE and h >= config.MIN_FACE_SIZE:
                boxes.append((x, y, w, h))
        return boxes
