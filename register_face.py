"""
Face Registration Tool — enrol people into the face database.

Usage examples
──────────────
  python register_face.py                               # Webcam wizard (5 samples)
  python register_face.py --name Alice                  # Skip the name prompt
  python register_face.py --samples 10                  # Capture 10 samples
  python register_face.py --image photo.jpg Alice       # Register from an image file
  python register_face.py --from-dir known_faces/       # Batch-register a directory tree
  python register_face.py --list                        # Show database contents
  python register_face.py --remove Alice                # Delete a person

Directory layout for --from-dir:
  known_faces/
    Alice/
      img1.jpg
      img2.png
    Bob/
      headshot.jpg
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

import config
from face_database import FaceDatabase
from face_recognizer import FaceRecognizer


_IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ── Registration modes ────────────────────────────────────────────────────────

def register_webcam(recognizer: FaceRecognizer, name: str, n_samples: int = 5):
    """Capture *n_samples* from the webcam and store them under *name*."""
    print(f"\nRegistering '{name}' — capturing {n_samples} sample(s).")
    print("Press SPACE to capture a sample, 'q' to cancel.\n")

    cap = cv2.VideoCapture(config.CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        return

    captured = 0
    win_title = f"Register: {name}"

    while captured < n_samples:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # Show detection boxes
        for (x, y, w, h) in recognizer.detector.detect(frame):
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 255), 2)

        bar_h = 40
        cv2.rectangle(display, (0, 0), (display.shape[1], bar_h), (30, 30, 30), cv2.FILLED)
        msg = (f"  {name}  —  sample {captured}/{n_samples}  "
               f"|  SPACE=capture   q=cancel")
        cv2.putText(display, msg, (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 230, 230), 1, cv2.LINE_AA)

        cv2.imshow(win_title, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Registration cancelled.")
            break

        elif key == ord(" "):
            ok, msg_txt = recognizer.register_face(frame, name)
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {msg_txt}")
            if ok:
                captured += 1
                # Flash green border to confirm
                flash = frame.copy()
                cv2.rectangle(flash, (0, 0),
                              (flash.shape[1] - 1, flash.shape[0] - 1),
                              (0, 220, 0), 6)
                cv2.imshow(win_title, flash)
                cv2.waitKey(200)

    cap.release()
    cv2.destroyAllWindows()

    if captured > 0:
        print(f"\nRegistered {captured} sample(s) for '{name}'.")
    if captured < n_samples:
        print(f"Note: only {captured}/{n_samples} samples captured.")


def register_from_image(recognizer: FaceRecognizer, image_path: str, name: str):
    """Register a single image file."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Cannot read image: {image_path}")
        return
    ok, msg = recognizer.register_face(frame, name)
    print(f"  {'OK' if ok else 'FAIL'}: {msg}  ← {image_path}")


def register_from_directory(recognizer: FaceRecognizer, root: str):
    """
    Scan *root* for sub-directories named after people.
    Each image file inside a sub-directory is registered as one sample.

    Expected layout:
        root/
          Alice/img1.jpg
          Alice/img2.png
          Bob/headshot.jpg
    """
    root_path = Path(root)
    if not root_path.is_dir():
        print(f"ERROR: '{root}' is not a directory.")
        return

    total = 0
    for person_dir in sorted(root_path.iterdir()):
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        count = 0
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in _IMG_EXTENSIONS:
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                print(f"  SKIP (unreadable): {img_path}")
                continue
            ok, msg = recognizer.register_face(frame, name)
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {name} ← {img_path.name}  ({msg})")
            if ok:
                count += 1
                total += 1
        if count:
            print(f"  → {name}: {count} sample(s) registered.\n")

    print(f"Batch complete — {total} sample(s) added in total.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Face Registration Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage")[1] if "Usage" in __doc__ else "",
    )
    parser.add_argument("--name",     help="Person's name (skips interactive prompt)")
    parser.add_argument("--samples",  type=int, default=5,
                        help="Number of webcam samples to capture (default: 5)")
    parser.add_argument("--image",    nargs=2, metavar=("IMAGE_PATH", "NAME"),
                        help="Register a single image file")
    parser.add_argument("--from-dir", metavar="DIRECTORY",
                        help="Batch-register a directory of sub-folders")
    parser.add_argument("--list",     action="store_true",
                        help="List registered faces and exit")
    parser.add_argument("--remove",   metavar="NAME",
                        help="Remove a person from the database and exit")
    args = parser.parse_args()

    # ── Fast-path commands that don't need the embedding model ────────────────
    db = FaceDatabase(config.DB_PATH)

    if args.list:
        stats = db.get_person_stats()
        if stats:
            print(f"{'Name':<24} Samples")
            print("-" * 35)
            for name, n in sorted(stats.items()):
                print(f"  {name:<22} {n}")
            print(f"\nTotal: {db.num_people()} person(s), {db.num_embeddings()} embedding(s).")
        else:
            print("Database is empty.")
        return

    if args.remove:
        if db.remove_person(args.remove):
            print(f"Removed '{args.remove}' from database.")
        else:
            print(f"'{args.remove}' not found in database.")
        return

    # ── Commands that need the recognizer (loads model) ───────────────────────
    recognizer = FaceRecognizer()   # loads detector + embedder; no thread needed

    if args.image:
        image_path, name = args.image
        register_from_image(recognizer, image_path, name)

    elif args.from_dir:
        register_from_directory(recognizer, args.from_dir)

    else:
        # Webcam registration
        name = args.name or input("Enter person's name: ").strip()
        if not name:
            print("Name cannot be empty. Exiting.")
            sys.exit(1)
        register_webcam(recognizer, name, n_samples=args.samples)


if __name__ == "__main__":
    main()
