# Image Dehazing

This project applies different image dehazing techniques to hazy images using Python and OpenCV.
It compares spatial domain, frequency domain, and image restoration-based methods.

## Features

* Spatial domain dehazing
* Frequency domain dehazing
* Restoration-based dehazing using dark channel prior
* Intermediate processing step outputs
* Comparison image generation
* MSE, PSNR, entropy, and Laplacian variance metrics
* Metric graphs and summary table generation

## Project Structure

```text
ImageDehazing/
├── src/
│   ├── main.py
│   ├── methods/
│   │   ├── spatial_domain.py
│   │   ├── frequency_domain.py
│   │   └── restoration.py
│   └── utils/
│       ├── io_utils.py
│       ├── metrics.py
│       └── plot_utils.py
├── input/
│   └── .gitkeep
├── README.md
├── libraries.txt
└── .gitignore
```

## Methods Used

### 1. Spatial Domain Method

This method improves the image using:

* White balance
* HSV color space conversion
* CLAHE on the brightness channel
* Saturation enhancement
* Bilateral filtering
* Mild sharpening

### 2. Frequency Domain Method

This method works mainly on the luminance channel using:

* YCrCb color space conversion
* Homomorphic filtering
* CLAHE enhancement
* Bilateral filtering

### 3. Restoration Method

This method is based on image restoration techniques and includes:

* Dark channel prior
* Atmospheric light estimation
* Transmission map estimation
* Guided filtering
* Haze-free image recovery
* Contrast refinement

## Requirements

Install the required libraries:

```bash
pip install -r libraries.txt
```

Required libraries:

```txt
opencv-python
numpy
matplotlib
```

## How to Run

Put your hazy images inside the `input` folder.

Supported image formats:

```text
.jpg
.jpeg
.png
```

Then run the project from the main project folder:

```bash
python src/main.py
```

## Output

After running the program, an `output` folder will be created automatically.

The output folder contains:

```text
output/
├── spatial/
├── frequency/
├── restoration/
├── comparison/
├── graphs/
├── intermediate/
└── metrics_summary.csv
```

## Evaluation Metrics

The project calculates the following metrics:

* MSE vs input image
* PSNR vs input image
* Entropy
* Laplacian variance

These metrics are saved in `metrics_summary.csv`, and graph outputs are saved in the `output/graphs` folder.