# Image Processing Algorithms from Scratch

> Fundamental image-processing algorithms implemented in Python without relying on high-level OpenCV convenience functions.

## Overview

This project was created for a Multi-Modality Image Processing course. It focuses on understanding the mathematics and low-level implementation of image loading, intensity transformation, enhancement, and resizing.

## Implemented Algorithms

- RAW grayscale and BMP image loading
- RGB-to-grayscale conversion
- Image negative transformation
- Logarithmic intensity transformation
- Gamma correction
- Nearest-neighbor interpolation
- Bilinear interpolation
- Pixel-level inspection and result visualization

## Why It Matters

Implementing these operations from first principles provides a clearer understanding of pixel coordinates, intensity mapping, interpolation weights, numerical ranges, and image artifacts.

## Project Layout

```text
DIP_Assignment1/
├── main.py
├── launch.sh
├── README.md
├── DIP_Assignment1_Report.pdf
├── data/
└── results/
```

## Run

```bash
cd DIP_Assignment1
python main.py
```

Requirements: Python, NumPy, Matplotlib, and Pillow.

For the detailed bilingual report and usage notes, see [DIP_Assignment1/README.md](DIP_Assignment1/README.md).
