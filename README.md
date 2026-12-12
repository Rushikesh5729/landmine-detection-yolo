# Landmine Detection Using YOLO

An experimental object detection prototype that trains a YOLO model (Ultralytics) to locate landmine-associated objects in images, video and live camera feeds.

> **Important limitation:** An ordinary RGB camera cannot reliably detect buried landmines. This model only learns the visual patterns present in its training images (for example surface objects, simulated objects or disturbed soil). A result of "no detection" is **not** a safety assessment, and the output must never be used to decide that an area is safe. Real mine detection and clearance require validated sensing systems and trained professionals.

## Overview

| Item | Detail |
|------|--------|
| Task | Object detection (bounding boxes) |
| Framework | Ultralytics YOLO, PyTorch |
| Class | `Landmine` (single class, see `classes.txt`) |
| Weights | `models/my_model.pt` (about 18 MB) |
| Inference script | `src/yolo_detect.py` |
| Input | Image, image folder, video file or USB camera |
| Output | Bounding boxes with confidence scores and an object count |

## Repository Structure

```
github_landmine_YOLO/
├── README.md
├── LICENSE              (add one, e.g. MIT)
├── requirements.txt
├── .gitignore
├── classes.txt
├── models/
│   └── my_model.pt      trained weights
├── src/
│   └── yolo_detect.py   run inference
├── samples/             a few example images
└── docs/                training curves, confusion matrix, results
```

The full training dataset (`images/` and `labels/`) is not stored in this repository because of its size. See the Dataset section.

## Setup

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run detection on a single image:

```bash
python src/yolo_detect.py --model models/my_model.pt --source samples/test.jpg
```

Other sources:

```bash
# Folder of images
python src/yolo_detect.py --model models/my_model.pt --source samples/

# Video file
python src/yolo_detect.py --model models/my_model.pt --source video.mp4

# USB webcam (index 0), displayed at 640x480
python src/yolo_detect.py --model models/my_model.pt --source usb0 --resolution 640x480

# Record webcam or video output to demo1.avi (requires --resolution)
python src/yolo_detect.py --model models/my_model.pt --source usb0 --resolution 640x480 --record
```

**Options**

| Argument | Description |
|----------|-------------|
| `--model` | Path to the `.pt` weights file (required) |
| `--source` | Image, folder, video or `usbN` camera index (required) |
| `--thresh` | Minimum confidence threshold (default 0.5) |
| `--resolution` | Display size as `WxH`, for example `640x480` |
| `--record` | Save video or webcam output as `demo1.avi` |

**Keyboard controls (while a window is open):** `q` quit, `s` pause, `p` save a screenshot as `capture.png`.

## Training

The model was trained with the Ultralytics YOLO library on a custom single-class dataset in standard YOLO format (`images/` and `labels/` with `.txt` annotation files).

Example training command (edit the values to match what you used; see `docs/args.yaml` if included):

```bash
yolo detect train data=data.yaml model=yolo11s.pt epochs=40 imgsz=640
```

> Base model: `yolo11s.pt` (Ultralytics YOLO11 small), trained for 40 epochs. Fill in: image size, batch size and training hardware (see `docs/args.yaml`).

## Dataset

> Fill in: where the images came from, how many images and labels there are, how they were annotated (for example Label Studio, Roboflow, LabelImg), the train/validation split, and what the `Landmine` class actually contains (real surface objects, inert replicas, simulated objects). State any license or usage restrictions on the data.

## Results

Metrics from training (full logs in `docs/results.csv` if included).

![Training results](docs/results.png)

| Precision-Recall curve | Confusion matrix |
|:---:|:---:|
| ![PR curve](docs/BoxPR_curve.png) | ![Confusion matrix](docs/confusion_matrix.png) |

> Fill in the final numbers from `results.csv`: precision, recall, mAP@0.5 and mAP@0.5:0.95. Recall matters most here, because a missed object is the costliest error.

## Limitations

- Trained on a limited dataset, so performance on new terrain, lighting or camera types may be much lower.
- Detects only what is visible in the image; it cannot sense buried objects.
- False negatives are possible, so a missing detection means nothing about safety.
- Intended for research and learning only.

## Future Work

- Larger and more varied dataset
- Evaluation on completely unseen locations
- Integration with a Raspberry Pi camera, drone or ground robot (research use only)

## Acknowledgements

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0), fine-tuned from `yolo11s.pt` on a custom landmine dataset.

## License

Add a license file (for example MIT) and name it here.