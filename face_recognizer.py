"""
Face recognition pipeline with threaded background processing.

Architecture for >15 FPS real-time display:

  ┌─────────────────────────────────────────────────────────┐
  │  Main thread                                            │
  │  cap.read() → feed_frame() → get_results() → imshow()  │
  │  Runs at full camera FPS (typically 25–30 FPS)          │
  └───────────────────────────┬─────────────────────────────┘
                              │ shared frame buffer (lock)
  ┌───────────────────────────▼─────────────────────────────┐
  │  Worker thread (daemon)                                 │
  │  detect → embed → match → store results                 │
  │  Runs as fast as CPU/GPU allows (5–15 FPS typical)      │
  └─────────────────────────────────────────────────────────┘

The main thread always shows the most recent recognition overlay without
waiting for the (heavier) worker to finish, keeping the display responsive.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

import config
from face_database import FaceDatabase
from face_detector import FaceDetector
from face_embedder import FaceEmbedder


@dataclass
class FaceResult:
    bbox:       tuple[int, int, int, int]   # (x, y, w, h) in pixels
    name:       str
    similarity: float


class FaceRecognizer:
    """
    High-level pipeline object.  Call start() to launch the worker thread,
    feed_frame() each camera frame, and get_results() for the latest overlay.
    """

    def __init__(self):
        self.detector = FaceDetector(backend=config.DETECTION_BACKEND)
        self.embedder = FaceEmbedder(model_name=config.EMBEDDING_MODEL)
        self.database = FaceDatabase(config.DB_PATH)

        # Shared state ── always protected by _lock
        self._frame:   np.ndarray | None  = None
        self._results: list[FaceResult]   = []
        self._lock = threading.Lock()

        self._running = False
        self._worker  = threading.Thread(
            target=self._recognition_loop,
            daemon=True,
            name="RecognitionWorker",
        )

        # Lightweight performance tracking
        self._worker_timestamps: deque[float] = deque(maxlen=20)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._worker.start()

    def stop(self):
        self._running = False

    # ── Main-thread API ───────────────────────────────────────────────────────

    def feed_frame(self, frame: np.ndarray):
        """Submit the latest camera frame for background recognition."""
        with self._lock:
            self._frame = frame   # overwrite; worker always uses newest

    def get_results(self) -> list[FaceResult]:
        """Return latest recognition results (non-blocking)."""
        with self._lock:
            return list(self._results)

    def recognition_fps(self) -> float:
        ts = self._worker_timestamps
        if len(ts) < 2:
            return 0.0
        return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)

    # ── Worker thread ─────────────────────────────────────────────────────────

    def _recognition_loop(self):
        while self._running:
            with self._lock:
                frame = self._frame

            if frame is None:
                time.sleep(0.005)
                continue

            # Detect + embed + match (heavy; no lock held)
            bboxes  = self.detector.detect(frame)
            results = []
            for bbox in bboxes:
                emb = self.embedder.extract_and_embed(frame, bbox)
                if emb is not None:
                    name, score = self.database.match(emb)
                    results.append(FaceResult(bbox=bbox, name=name, similarity=score))

            with self._lock:
                self._results = results

            self._worker_timestamps.append(time.time())

    # ── Registration ──────────────────────────────────────────────────────────

    def register_face(self, frame: np.ndarray, name: str) -> tuple[bool, str]:
        """
        Detect the largest face in *frame*, embed it, and store it under *name*.
        Returns (success, human-readable message).
        """
        bboxes = self.detector.detect(frame)
        if not bboxes:
            return False, "No face detected in frame."

        bbox = max(bboxes, key=lambda b: b[2] * b[3])   # largest face
        emb  = self.embedder.extract_and_embed(frame, bbox)
        if emb is None:
            return False, "Could not generate embedding (face may be too small or blurry)."

        self.database.add_embedding(name, emb)
        n = len(self.database.embeddings.get(name, []))
        return True, f"Stored sample #{n} for '{name}'."

    # ── Drawing ───────────────────────────────────────────────────────────────

    @staticmethod
    def draw_results(frame: np.ndarray, results: list[FaceResult]) -> np.ndarray:
        """Overlay bounding boxes and identity labels on *frame* (in-place)."""
        font      = cv2.FONT_HERSHEY_SIMPLEX
        font_size = 0.55
        thickness = 1

        for r in results:
            x, y, w, h = r.bbox
            known = r.name != config.UNKNOWN_LABEL
            color = (30, 220, 30) if known else (30, 30, 220)  # green | red

            # Bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Label text
            label = r.name
            if known and config.DISPLAY_SIMILARITY:
                label = f"{r.name}  {r.similarity:.0%}"

            (tw, th), baseline = cv2.getTextSize(label, font, font_size, thickness)
            label_y = max(y - 6, th + 4)

            # Label background
            cv2.rectangle(
                frame,
                (x, label_y - th - 4),
                (x + tw + 6, label_y + baseline),
                color,
                cv2.FILLED,
            )
            # Label text
            cv2.putText(
                frame, label,
                (x + 3, label_y - 2),
                font, font_size, (255, 255, 255), thickness, cv2.LINE_AA,
            )

        return frame
