"""Run the trained landmine YOLO model on an image, a folder of images, or a webcam.

Examples:
    python src/predict.py --model models/my_model.pt --source samples/test.jpg
    python src/predict.py --model models/my_model.pt --source samples/
    python src/predict.py --model models/my_model.pt --source 0        # webcam

Controls (while a window is open): press 'q' to quit.

Note: a "no detection" result is NOT a safety assessment.
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Landmine detection with a trained YOLO model")
    parser.add_argument("--model", required=True, help="path to the trained .pt weights file")
    parser.add_argument("--source", required=True,
                        help="image file, folder of images, or webcam index (for example 0)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="minimum confidence to keep a detection (default 0.5)")
    parser.add_argument("--save", action="store_true",
                        help="save annotated images to the 'outputs' folder")
    return parser.parse_args()


def annotate(frame, result, class_names):
    """Draw a box and label for every detection and return the number of detections."""
    count = 0
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf[0])
        label = f"{class_names[int(box.cls[0])]} {confidence:.0%}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        count += 1

    cv2.putText(frame, f"Detections: {count}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return count


def predict_images(model, paths, conf, save):
    out_dir = Path("outputs")
    if save:
        out_dir.mkdir(exist_ok=True)

    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Could not read {path}, skipping")
            continue

        result = model(frame, conf=conf, verbose=False)[0]
        count = annotate(frame, result, model.names)
        print(f"{path}: {count} detection(s)")

        if save:
            cv2.imwrite(str(out_dir / path.name), frame)

        cv2.imshow("Landmine detection (press any key for next, q to quit)", frame)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def predict_webcam(model, index, conf):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"Could not open camera {index}")
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model(frame, conf=conf, verbose=False)[0]
        annotate(frame, result, model.names)

        cv2.imshow("Landmine detection (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    args = parse_args()

    if not Path(args.model).is_file():
        raise SystemExit(f"Model file not found: {args.model}")

    model = YOLO(args.model)

    if args.source.isdigit():
        predict_webcam(model, int(args.source), args.conf)
        return

    source = Path(args.source)
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    elif source.is_file():
        paths = [source]
    else:
        raise SystemExit(f"Source not found: {args.source}")

    if not paths:
        raise SystemExit("No images found.")

    predict_images(model, paths, args.conf, args.save)


if __name__ == "__main__":
    main()
