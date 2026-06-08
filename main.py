"""
Real-time Face Recognition — main application entry point.

Controls
────────
  q          Quit
  r          Register the face currently in frame (type name in terminal)
  l          List all registered identities
  d          Delete a person from the database (type name in terminal)
  SPACE      Pause / resume video
"""

import sys
import time
from collections import deque

import cv2
import numpy as np

import config
from face_recognizer import FaceRecognizer


# ── HUD drawing helpers ───────────────────────────────────────────────────────

def _fps_from_deque(ts: deque) -> float:
    if len(ts) < 2:
        return 0.0
    return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)


def _draw_hud(frame: np.ndarray, display_fps: float, recog_fps: float,
              n_people: int, n_faces: int, paused: bool):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # FPS line (top-left)
    fps_color = (0, 220, 220)
    fps_text  = (f"Display {display_fps:4.1f} fps  |  "
                 f"Recognition {recog_fps:4.1f} fps")
    cv2.putText(frame, fps_text, (10, 22), font, 0.55, fps_color, 1, cv2.LINE_AA)

    # PAUSED indicator
    if paused:
        cv2.putText(frame, "PAUSED", (w // 2 - 50, h // 2),
                    font, 1.2, (0, 0, 220), 3, cv2.LINE_AA)

    # Status line (bottom-left)
    status = f"DB: {n_people} person(s)  |  Detected: {n_faces} face(s)"
    cv2.putText(frame, status, (10, h - 10), font, 0.48,
                (180, 180, 180), 1, cv2.LINE_AA)

    # Key hint (bottom-right)
    hint = "q=quit  r=register  l=list  d=delete  SPC=pause"
    tw   = cv2.getTextSize(hint, font, 0.40, 1)[0][0]
    cv2.putText(frame, hint, (w - tw - 8, h - 10), font, 0.40,
                (130, 130, 130), 1, cv2.LINE_AA)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("   Real-time Face Recognition System")
    print("=" * 55)

    # Build and start the pipeline
    recognizer = FaceRecognizer()
    recognizer.start()

    # Open camera
    cap = cv2.VideoCapture(config.CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # Minimise internal buffer latency

    if not cap.isOpened():
        print(f"\nERROR: Cannot open camera (ID={config.CAMERA_ID}).")
        print("Make sure the webcam is connected and not used by another app.")
        sys.exit(1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\nCamera opened:  {actual_w} × {actual_h}")
    if recognizer.database.is_empty():
        print("Database is empty — press 'r' to register a face first.")
    else:
        for name, n in recognizer.database.get_person_stats().items():
            print(f"  Loaded: {name} ({n} sample(s))")
    print("\nControls:  q=quit  r=register  l=list  d=delete  SPC=pause\n")

    display_ts: deque[float] = deque(maxlen=30)
    paused = False
    last_frame = None

    while True:
        t0 = time.perf_counter()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera. Exiting.")
                break
            last_frame = frame
            recognizer.feed_frame(frame)
        else:
            frame = last_frame.copy() if last_frame is not None else np.zeros(
                (config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)

        # Overlay recognition results
        results = recognizer.get_results()
        frame   = FaceRecognizer.draw_results(frame, results)

        # HUD
        display_ts.append(t0)
        _draw_hud(
            frame,
            display_fps=_fps_from_deque(display_ts),
            recog_fps=recognizer.recognition_fps(),
            n_people=recognizer.database.num_people(),
            n_faces=len(results),
            paused=paused,
        )

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        # ── Key handling ─────────────────────────────────────────────────────

        if key == ord("q"):
            break

        elif key == ord(" "):
            paused = not paused
            if paused:
                print("Paused.")
            else:
                print("Resumed.")

        elif key == ord("r"):
            # Register face from the next live frame
            cv2.waitKey(50)
            name = input("  Enter name to register: ").strip()
            if not name:
                print("  Cancelled (empty name).")
                continue
            ret2, snap = cap.read()
            if not ret2:
                print("  Could not capture frame.")
                continue
            ok, msg = recognizer.register_face(snap, name)
            print(f"  {'OK' if ok else 'FAIL'}: {msg}")

        elif key == ord("l"):
            stats = recognizer.database.get_person_stats()
            if stats:
                print("\n  Registered identities:")
                for person, n in sorted(stats.items()):
                    print(f"    {person:<24} {n} sample(s)")
            else:
                print("  Database is empty. Press 'r' to register.")
            print()

        elif key == ord("d"):
            cv2.waitKey(50)
            name = input("  Name to delete: ").strip()
            if recognizer.database.remove_person(name):
                print(f"  Removed '{name}' from database.")
            else:
                print(f"  '{name}' not found.")

    # Cleanup
    recognizer.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")


if __name__ == "__main__":
    main()
