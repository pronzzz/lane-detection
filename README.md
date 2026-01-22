# 🛣️ Advanced Lane Detection

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)
![NumPy](https://img.shields.io/badge/NumPy-Computation-blue?style=for-the-badge&logo=numpy)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

A robust computer vision pipeline that detects lane lines in video streams under varying lighting conditions and road curvatures. This project uses advanced image processing techniques including HSL color thresholding, perspective transformation, and polynomial fitting.

![Lane Detection Output](output_screenshot.jpg)

## ✨ Key Features

- **Advanced Preprocessing:** Uses HSL color space to isolate yellow and white lanes, making it robust against shadows and pavement changes.
- **Perspective Transform:** Warps the road view to a "bird's-eye" perspective for accurate curve calculation.
- **Sliding Window Search:** Dynamically tracks lane lines using histogram peaks and sliding windows.
- **Curvature & Offset Calculation:** Computes the radius of curvature and the vehicle's position relative to the center.
- **Temporal Smoothing:** Averaging across frames to reduce jitter and handle momentary detection failures.

## 📂 Project Structure

```
lane-detection/
├── lane_detector.py     # Core detection logic (Sliding Window, Polyfit)
├── preprocessor.py      # Image thresholding and warping utilities
├── main.py              # Entry point to process video
├── requirements.txt     # Python dependencies
├── GUIDE.md             # Detailed technical documentation
└── README.md            # Project overview
```

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.x installed.

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/pronzzz/lane-detection.git
    cd lane-detection
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### Usage

1.  Place your input video in the project directory (default expected name is `project_video.mp4`, or update `main.py`).
2.  Run the main script:
    ```bash
    python main.py
    ```
3.   The output will be saved as `output_video.mp4`.

## 🧠 How It Works

See [GUIDE.md](GUIDE.md) for a deep dive into the mathematical concepts and pipeline steps.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
