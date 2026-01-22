# 📖 Technical Guide: Advanced Lane Detection

This document details the computer vision pipeline used to detect lane lines, calculate curvature, and estimate vehicle offset.

## Pipeline Overview

1.  **Camera Calibration & Distortion Correction** (Assumed pre-calibrated for this project demo).
2.  **Color & Gradient Thresholding** (HSL Color Space).
3.  **Perspective Transform** (Bird's-Eye View).
4.  **Lane Detection** (Sliding Window & Polynomial Fit).
5.  **Curvature & Offset Calculation**.
6.  **Unwarping & Overlay**.

## 1. Preprocessing (Color Selection)

Standard RGB color space is sensitive to lighting changes (shadows, glare). We convert images to **HSL (Hue, Saturation, Lightness)** to better isolate lane lines.

-   **White Lines**: High `Lightness` values are targeted.
-   **Yellow Lines**: Specific `Hue` (~20-30) and high `Saturation` ranges are targeted.

This combination allows robust detection even when the road surface color changes or shadows are cast by trees.

## 2. Perspective Transform

To detect curvature, we map the view to a 2D "bird's-eye" perspective. This ensures parallel lane lines appear parallel, making polynomial fitting accurate.

**Source Points (Trapezoid):**
Selected based on the lane position in a standard dashboard view.
```python
src = [[585, 460], [203, 720], [1127, 720], [695, 460]]
```

**Destination Points (Rectangle):**
```python
dst = [[320, 0], [320, 720], [960, 720], [960, 0]]
```

We use `cv2.getPerspectiveTransform(src, dst)` to generate the warping matrix.

## 3. Lane Detection

### Sliding Window Search
On the first frame (or when tracking is lost):
1.  Compute a **Histogram** of the bottom half of the warped image.
2.  Identify peaks to find the starting x-positions for left and right lanes.
3.  Use **Sliding Windows** (9 vertical layers) to follow the nonzero pixels upward.
4.  Recenter windows if enough pixels are found (minpix > 50).

### Polynomial Fitting
We fit a 2nd-order polynomial to the detected pixels:
$$x = Ay^2 + By + C$$

### Search from Prior
Once lanes are found, we don't need a blind search. For subsequent frames, we search within a margin (e.g., +/- 100 pixels) around the *previous frame's* polynomial.

## 4. Curvature & Offset

**Curvature:**
Calculated using the radius of curvature formula at the base of the image ($y_{max}$).
$$R_{curve} = \frac{[1 + (2Ay + B)^2]^{3/2}}{|2A|}$$

We convert from pixel space to real-world meters using standard US highway lane dimensions:
-   $3.7$ meters wide (x-axis)
-   $30$ meters long for dashed lines (y-axis)

**Offset:**
Calculated as the difference between the image center (assumed car center) and the midpoint of the two detected lanes at the bottom of the image.

## 5. Smoothing

A simple **Exponential Moving Average** is used to smooth the polynomial coefficients frame-to-frame.
`current_fit = 0.8 * previous_fit + 0.2 * new_fit`

This prevents the lane detection from jittering excessively due to noise.
