"""
Persistent face-embedding database with cosine-similarity matching.

Storage format: {name: [np.ndarray, ...]}
Each entry holds one or more 1-D embedding vectors for the same person.
Matching checks the query against every stored vector and returns the
person whose best-matching sample exceeds SIMILARITY_THRESHOLD.
"""

from __future__ import annotations

import os
import pickle
import numpy as np

import config


class FaceDatabase:
    def __init__(self, db_path: str = config.DB_PATH):
        self.db_path = db_path
        self.embeddings: dict[str, list[np.ndarray]] = {}
        self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(self.db_path):
            with open(self.db_path, "rb") as f:
                self.embeddings = pickle.load(f)
            print(f"[DB] Loaded {self.num_people()} person(s), "
                  f"{self.num_embeddings()} total embedding(s).")

    def save(self):
        with open(self.db_path, "wb") as f:
            pickle.dump(self.embeddings, f)

    # ── Write operations ─────────────────────────────────────────────────────

    def add_embedding(self, name: str, embedding: np.ndarray):
        """Store one embedding sample for a person."""
        name = name.strip()
        if name not in self.embeddings:
            self.embeddings[name] = []
        self.embeddings[name].append(np.array(embedding).flatten())
        self.save()

    def remove_person(self, name: str) -> bool:
        if name in self.embeddings:
            del self.embeddings[name]
            self.save()
            return True
        return False

    def clear(self):
        self.embeddings.clear()
        self.save()

    # ── Matching ─────────────────────────────────────────────────────────────

    def match(self, query: np.ndarray, threshold: float = config.SIMILARITY_THRESHOLD
              ) -> tuple[str, float]:
        """
        Find the closest identity using cosine similarity.

        Returns (name, best_score).
        Returns (UNKNOWN_LABEL, best_score) when best_score < threshold
        or the database is empty.
        """
        if not self.embeddings:
            return config.UNKNOWN_LABEL, 0.0

        q = np.array(query).flatten().astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return config.UNKNOWN_LABEL, 0.0
        q = q / q_norm

        best_name  = config.UNKNOWN_LABEL
        best_score = -1.0

        for name, samples in self.embeddings.items():
            for s in samples:
                s = np.array(s).flatten().astype(np.float32)
                s_norm = np.linalg.norm(s)
                if s_norm == 0:
                    continue
                score = float(np.dot(q, s / s_norm))
                if score > best_score:
                    best_score = score
                    best_name  = name

        if best_score < threshold:
            return config.UNKNOWN_LABEL, best_score

        return best_name, best_score

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_person_stats(self) -> dict[str, int]:
        return {name: len(samples) for name, samples in self.embeddings.items()}

    def num_people(self) -> int:
        return len(self.embeddings)

    def num_embeddings(self) -> int:
        return sum(len(v) for v in self.embeddings.values())

    def is_empty(self) -> bool:
        return len(self.embeddings) == 0
