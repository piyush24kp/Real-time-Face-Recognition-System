# Real-time Face Recognition System

A real-time face recognition pipeline built with OpenCV and DeepFace (FaceNet). Detects faces in a live webcam stream, generates 128-dimensional embeddings, and matches them against a persistent database using cosine similarity — all while sustaining **>15 FPS** display through a threaded architecture.

---

## Skills covered

| Skill | How it's used |
|---|---|
| **OpenCV** | Webcam capture, frame preprocessing, Haar Cascade detection, display |
| **DeepFace / FaceNet** | 128-d face embedding generation |
| **Embeddings** | Storing and comparing identity vectors in a pickle database |
| **Cosine Similarity** | Matching query embeddings against stored samples |
| **Real-time Processing** | Threaded pipeline separating display from recognition |

---

## Project structure

```
├── config.py            All tunable parameters (camera, model, thresholds)
├── face_database.py     Persistent embedding store with cosine similarity matching
├── face_detector.py     Face detection — Haar Cascade or MTCNN backend
├── face_embedder.py     FaceNet embedding generation via DeepFace
├── face_recognizer.py   Threaded pipeline combining all components
├── main.py              Real-time webcam application
├── register_face.py     Enrollment CLI — webcam, image file, or batch directory
└── requirements.txt     Python dependencies
```

---

## Setup

**Requirements:** Python 3.8+, a webcam.

```bash
pip install -r requirements.txt
```

> First launch downloads the FaceNet model weights (~90 MB). This is cached locally and only happens once.

---

## Quick start

### 1. Register faces

```bash
# Interactive webcam wizard — captures 5 samples per person
python register_face.py

# Register from an existing photo
python register_face.py --image headshot.jpg "Alice"

# Batch-register an entire directory tree
python register_face.py --from-dir known_faces/
```

Expected layout for `--from-dir`:
```
known_faces/
  Alice/
    photo1.jpg
    photo2.png
  Bob/
    headshot.jpg
```

Other registration commands:
```bash
python register_face.py --list              # show all registered identities
python register_face.py --remove "Alice"   # delete a person
python register_face.py --samples 10       # capture 10 webcam samples
```

### 2. Run the live recognizer

```bash
python main.py
```

**Controls while running:**

| Key | Action |
|---|---|
| `r` | Register the face currently in frame |
| `l` | List all registered identities in the terminal |
| `d` | Delete a person from the database |
| `Space` | Pause / resume the video |
| `q` | Quit |

---

## Architecture

The pipeline uses two threads to keep the display responsive while running heavy inference in the background:

```
Main thread   cap.read() ──► feed_frame() ──► get_results() ──► imshow()
                                  │                  ▲
                           (shared frame)     (shared results)
                                  │                  │
Worker thread             detect ──► embed ──► match ──► store results
```

- **Main thread** runs at full camera FPS (~25–30 FPS) — display never blocks on inference.
- **Worker thread** runs detect → embed → match as fast as the hardware allows (typically 5–15 FPS on CPU).
- The display always overlays the most recent recognition result without waiting for the worker.

---

## How cosine similarity matching works

Each enrolled person has one or more 128-dimensional FaceNet embedding vectors stored in `known_faces.pkl`. At recognition time:

```
similarity = dot(query, stored) / (‖query‖ · ‖stored‖)
```

The query is matched against **every stored sample** for every person. The identity with the highest similarity above `SIMILARITY_THRESHOLD` (default `0.65`) is returned. If no sample exceeds the threshold the face is labelled **Unknown**.

Storing multiple samples per person (5 by default) improves robustness to lighting and pose variation.

---

## Configuration

All parameters live in [`config.py`](config.py). Key knobs:

| Parameter | Default | Notes |
|---|---|---|
| `DETECTION_BACKEND` | `"opencv"` | `"mtcnn"` is more accurate for angled faces (`pip install mtcnn`) |
| `EMBEDDING_MODEL` | `"Facenet"` | `"Facenet512"` or `"ArcFace"` for higher accuracy |
| `SIMILARITY_THRESHOLD` | `0.65` | Lower → more permissive; higher → stricter |
| `DETECTION_SCALE` | `0.5` | Fraction of original resolution used for detection; lower = faster |
| `MIN_FACE_SIZE` | `60` | Pixels; smaller detections are ignored |
| `CAMERA_ID` | `0` | Change if you have multiple cameras |

---

## Performance tips

- **Increase FPS:** lower `DETECTION_SCALE` (e.g. `0.25`) or switch to a lighter model.
- **Increase accuracy:** use `"Facenet512"` or `"ArcFace"`, raise `SIMILARITY_THRESHOLD`, register more samples.
- **GPU acceleration:** install `tensorflow[and-cuda]` — DeepFace uses it automatically.
- **Better detection angles:** switch `DETECTION_BACKEND` to `"mtcnn"`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture, image processing, display |
| `deepface` | FaceNet embedding model (pulls in TensorFlow) |
| `numpy` | Embedding arithmetic and cosine similarity |
| `Pillow` | Image loading support for DeepFace |
| `mtcnn` *(optional)* | Alternative face detection backend |
