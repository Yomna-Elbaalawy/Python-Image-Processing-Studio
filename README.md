# VisionCraft Studio

A desktop image-processing application built with Python, Tkinter, Pillow, OpenCV, NumPy, SciPy, and Matplotlib. It provides an interactive workspace for applying image transformations and filters, comparing the source and result, and exploring image intensity distributions.

## Features

- Import and export common image files.
- Side-by-side source and processed-image views.
- Undo the most recent filter operations, reset to the imported image, and resize the display to fit the workspace.
- Basic transforms: grayscale, negative, horizontal/vertical flip, rotation, crop, and resize/compress.
- Image enhancement: log and gamma transforms, brightness adjustment, contrast stretching, and histogram equalization.
- Pillow effects: blur, sharpen, contour, emboss, edge enhancement, median/min/max filters, and unsharp masking.
- OpenCV filters and convolution kernels, including Gaussian, median, bilateral, Laplacian, and Sobel operations.
- Frequency-domain low-pass/high-pass filters and FFT spectrum visualization.
- Gaussian, salt-and-pepper, and random-noise demonstrations.
- Color operations: RGB channel views, CMY-style inversion, HSV conversion, and pseudo-color mapping.
- Original-versus-processed intensity histogram.

## Requirements

- Python 3.8 or later.
- A graphical desktop environment with Tk support.
- Python packages listed in `requirements.txt`.

## Setup and run

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the packages and launch the application:

```bash
python -m pip install -r requirements.txt
python visioncraft_studio.py
```

Use **Import** to load an image, choose an operation from the tabs, then use **Export** to save the processed result. **Undo Last Filter** reverses the most recent operation; **Reset All** restores the imported image.

## Project structure

```text
VisionCraft-Studio/
├── README.md
├── requirements.txt
└── visioncraft_studio.py
```

## Notes

- The application requires a desktop session; it is not a command-line or web application.
- Some advanced filters are computationally intensive for large images.
- The project currently does not include an automated test suite.
