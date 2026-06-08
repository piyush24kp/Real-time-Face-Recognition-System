# ── Camera ──────────────────────────────────────────────────────────────────
CAMERA_ID    = 0
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480

# ── Face detection ───────────────────────────────────────────────────────────
# "opencv"  → Haar Cascade  (fastest, ~5 ms/frame, good for frontal faces)
# "mtcnn"   → MTCNN         (slower, ~100 ms/frame, handles angles better)
#             requires: pip install mtcnn
DETECTION_BACKEND = "opencv"
DETECTION_SCALE   = 0.5   # Downscale factor applied before detection
MIN_FACE_SIZE     = 60    # Pixels; smaller detections are discarded

# ── Embedding model ──────────────────────────────────────────────────────────
# "Facenet"    → 128-d  (fast, default)
# "Facenet512" → 512-d  (slightly more accurate, slightly slower)
# "ArcFace"    → 512-d  (state-of-the-art accuracy)
EMBEDDING_MODEL = "Facenet"

# ── Matching ─────────────────────────────────────────────────────────────────
# Cosine similarity in [−1, 1].  Values above the threshold → identity match.
# Lower threshold = more permissive (more false positives).
# Higher threshold = stricter   (more false negatives / "Unknown").
SIMILARITY_THRESHOLD = 0.65
UNKNOWN_LABEL        = "Unknown"

# ── Persistence ──────────────────────────────────────────────────────────────
DB_PATH = "known_faces.pkl"   # Binary pickle storing {name: [embedding, ...]}

# ── Display ──────────────────────────────────────────────────────────────────
DISPLAY_FPS        = True
DISPLAY_SIMILARITY = True     # Show score next to recognised name
