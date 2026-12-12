# Landmine Detection Using YOLO

An experimental object detection prototype that trains a YOLO model (Ultralytics) to locate landmine-associated objects in images and live camera feeds.

> **Important limitation:** An ordinary RGB camera cannot reliably detect buried landmines. This model only learns the visual patterns present in its training images (for example surface objects, simulated objects or disturbed soil). A result of "no detection" is **not** a safety assessment, and the output must never be used to decide that an area is safe. Real mine detection and clearance require validated sensing systems and trained professionals.

## Overview

| Item | Detail |
|------|--------|
| Task | Object detection (bounding boxes) |
| Framework | Ultralytics YOLO, PyTorch |
| Class | `Landmine` (single class, see `classes.txt`) |
| Weights | `models/my_model.pt` (about 18 MB) |
| Inference script | `src/predict.py` |
| Input | Image, image folder or webcam |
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
│   └── predict.py       run inference
├── samples/             a few example images
└── docs/                training curves, confusion matrix, results
```

The full training dataset (`images/` and `labels/`) is not stored in this repository because of its size. See the Dataset section.

## Setup

You need Python 3.10 to 3.12 (3.11 is a safe choice) and Git. Using a separate environment keeps the packages isolated. Pick one option.

**Option A: Conda (Anaconda or Miniconda)**

```bash
git clone https://github.com/Rushikesh5729/landmine-detection-yolo.git
cd landmine-detection-yolo
conda create -n yolo-env python=3.11 -y
conda activate yolo-env
pip install -r requirements.txt
```

**Option B: venv (no Anaconda needed)**

```bash
git clone https://github.com/Rushikesh5729/landmine-detection-yolo.git
cd landmine-detection-yolo
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
```

Run every command from the repository folder, with the environment active. The environment name, such as `(yolo-env)`, shows at the start of the terminal line.

**Running from VS Code:** open the repository folder (File > Open Folder), press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick your environment. New terminals will then activate it automatically.

**Troubleshooting**

| Problem | Fix |
|---------|-----|
| `No module named 'cv2'` or `'ultralytics'` | The environment isn't active, or `pip install -r requirements.txt` wasn't run in it |
| `can't open file 'src/predict.py'` | You are not in the repository folder; run `dir` or `ls` to check |
| `No images found.` | Put at least one `.jpg` or `.png` in `samples/` |
| Webcam does not open | Try another index (`--source 1`) and close other apps using the camera |

## Usage

Run detection on a single image:

```bash
python src/predict.py --model models/my_model.pt --source samples/test.jpg
```

Other sources:

```bash
# Folder of images
python src/predict.py --model models/my_model.pt --source samples/

# Webcam (index 0)
python src/predict.py --model models/my_model.pt --source 0

# Save annotated images to the outputs/ folder
python src/predict.py --model models/my_model.pt --source samples/ --save
```

| Argument | Description |
|----------|-------------|
| `--model` | Path to the `.pt` weights file (required) |
| `--source` | Image file, folder of images, or webcam index (required) |
| `--conf` | Minimum confidence threshold (default 0.5) |
| `--save` | Save annotated images to `outputs/` |

Press `q` to quit. For images, any other key moves to the next image.

## Training

The model was trained with the Ultralytics YOLO library on a custom single-class dataset in standard YOLO format (`images/` and `labels/` with `.txt` annotation files).

Example training command (edit the values to match what you used; see `docs/args.yaml` if included):

```bash
yolo detect train data=data.yaml model=yolo11s.pt epochs=40 imgsz=640
```

> Base model: `yolo11s.pt` (Ultralytics YOLO11 small), trained for 40 epochs. Fill in: image size, batch size and training hardware (see `docs/args.yaml`).

## Dataset

The model was trained on 440 images taken from a public dataset on [Roboflow](https://roboflow.com/) (dataset name and link: add here, along with its license). The images are annotated with bounding boxes for a single class, `Landmine`, in YOLO format, and were divided into training and validation sets. The exact per-split image counts were not recorded.

The full dataset is not included in this repository. To reproduce the training, download the same dataset from Roboflow in **YOLO format** and point `data.yaml` at it.

Because the dataset is small and comes from one source, the model may not generalize to other terrain, lighting or camera types.

## Results

Metrics from training (full logs in `docs/results.csv` if included).

![Training results](docs/results.png)

| Precision-Recall curve | Confusion matrix |
|:---:|:---:|
| ![PR curve](docs/BoxPR_curve.png) | ![Confusion matrix](docs/confusion_matrix.png) |

Final epoch (40) metrics on the validation set:

| Metric | Value |
|--------|-------|
| Precision | 0.92 |
| Recall | 0.93 |
| mAP@0.5 | 0.983 |
| mAP@0.5:0.95 | 0.760 |

These are validation results on a small dataset from a single source. They show how the model performed on images similar to its training data, not how it would perform in a new location. Recall matters most for this task, because a missed object is the costliest error.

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