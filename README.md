# Object Detection System 🔍

> Real-time object recognition using YOLOv8 and transfer learning on a Raspberry Pi.

## Overview

An independently developed object recognition platform using **Python**, **Raspberry Pi**, and **YOLOv8**. The system implements transfer learning with pre-trained neural networks to classify objects from live video streams, achieving a detection accuracy of **75–80%**. Optimised for real-time performance on edge hardware, this project provided deep hands-on experience in computer vision, embedded AI, and deep learning deployment.

## Features

- 🎯 **YOLOv8 Inference** — State-of-the-art object detection with You Only Look Once architecture
- 🔁 **Transfer Learning** — Fine-tuned on custom dataset using pre-trained YOLOv8 weights
- 📷 **Live Video Detection** — Real-time inference on camera feed
- ⚡ **Edge Optimised** — Runs on Raspberry Pi without cloud dependency
- 📊 **75–80% Accuracy** — Validated on held-out test set

## Detection Pipeline

```
Camera Input
    ↓
Frame Capture (OpenCV)
    ↓
Pre-processing (Resize, Normalise)
    ↓
YOLOv8 Inference (ONNX / PyTorch)
    ↓
NMS (Non-Maximum Suppression)
    ↓
Bounding Boxes + Class Labels + Confidence
    ↓
Output Display
```

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Detection Model | YOLOv8 (Ultralytics) |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch / ONNX |
| Hardware | Raspberry Pi 4 |
| Training | Transfer Learning on custom dataset |

## Project Structure

```
Object-Detection-YOLOv8/
├── detect.py               # Main detection script
├── train.py                # Transfer learning script
├── evaluate.py             # Accuracy evaluation
├── models/
│   └── best.pt             # Fine-tuned YOLOv8 weights
├── dataset/
│   ├── images/             # Training images
│   └── labels/             # YOLO format annotations
├── utils/
│   └── visualise.py        # Bounding box rendering
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

```bash
pip install ultralytics opencv-python numpy torch
```

### Run Detection

```bash
python detect.py --source 0          # Use webcam
python detect.py --source image.jpg  # Use image
```

### Train / Fine-tune

```bash
python train.py --data dataset.yaml --epochs 50 --weights yolov8n.pt
```

## Results

| Metric | Value |
|---|---|
| Detection Accuracy | 75–80% |
| Inference Speed | ~10–15 FPS (Pi 4) |
| Model Size | ~6 MB (YOLOv8n) |

## Skills Demonstrated

`Python` · `YOLOv8` · `Transfer Learning` · `OpenCV` · `Deep Learning` · `Raspberry Pi` · `Edge AI` · `Computer Vision`
