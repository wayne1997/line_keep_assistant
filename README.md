# 🚗 Lane Keeping Assist (LKA) System
```
STUDENT: Jonathan Alexander Chiriboga Guallpa
NEPTUN CODE: DW8WI8
```

## 🎥 Demostration 

[![Haga clic para ver la demostración del LKA](images/final_result.png)](https://drive.google.com/file/d/1UmDhC2awPG0m_iWE9vEsluOVDHTiHTDa/view?usp=share_link)
<p align="center">
    <a href="https://drive.google.com/file/d/1UmDhC2awPG0m_iWE9vEsluOVDHTiHTDa/view?usp=share_link">
        <button src="images/final_result.png" alt="Haga clic para ver el video del LKA">
            Watch Video
        </button>
    </a>
</p>
## 🌟 1. Project Overview

This repository contains the implementation of a functional **Lane Keeping Assist (LKA) System** using classical **Computer Vision (CV)** techniques (OpenCV and NumPy). The system is designed to detect lane boundaries, stabilize the detection over time, and calculate the vehicle's position and the road's curvature in real-world units (meters).

The primary goal of this project is to implement the **CV baseline** pipeline, analyze its performance and fundamental limitations, and provide a clear comparison to more advanced Deep Learning approaches as specified in the lab requirements.

---

## ⚙️ 2. Core Architecture and Pipeline

The system processes each video frame through a four-stage robust pipeline:

### Phase 1: Perception & Filtering (Source File: `preprocess.py`)

This phase cleans the image to isolate lane pixels:

1.  **Thresholding:** Conversion to **HLS (S-Channel)** and application of the **Sobel X Gradient** to find lane color/purity and vertical edges, respectively.
2.  **Noise Removal:** Application of a **Region of Interest (ROI) Mask** to eliminate noise from the sky, trees, and the vehicle's hood.

### Phase 2: Geometry (Source File: `warp.py`)

This phase converts the image into a measurable space:

1.  **IPM Calibration:** Calculation of the **Perspective Transform Matrix ($\mathbf{M}$)** and its inverse ($\mathbf{M_{inv}}$) using calibrated `src_points` (perspective view) and `dst_points` (bird's-eye view). 
2.  **Warping:** Application of the matrix $\mathbf{M}$ to generate the **Bird's Eye View** of the road, where lane lines are truly parallel.

### Phase 3: Detection & Stabilization (Source File: `lane_detector.py`)

This phase tracks and models the lane lines over time:

1.  **Initial Search:** Detection of lane pixels using the **Sliding Window** method (or faster **Search by Margin** in subsequent frames).
2.  **Modeling:** Fitting a **2nd-degree polynomial** to the found pixels ($\mathbf{A}x^2 + \mathbf{B}x + \mathbf{C}$).
3.  **Temporal Smoothing:** Implementation of a **Moving Average** (or **Exponential Smoothing**) applied to the polynomial coefficients ($A, B, C$) over the last $N$ frames to **eliminate visual "jitter"** and stabilize the tracking.

### Phase 4: Control & Output (Source Files: `draw_final.py`, `main.py`)

This phase computes final metrics and displays the LKA status:

1.  **Metric Calculation:** Calculation of the **Radius of Curvature** and **Center Offset** in **meters**.
2.  **Alert System:** Activation of a visual warning (color change and text) if the absolute center offset exceeds a predefined threshold (e.g., $0.90 \text{ m}$).
3.  **Final Projection:** Usage of the inverse matrix $\mathbf{M_{inv}}$ to project the predicted lane area back onto the original frame.

---

## 🚀 3. Requirements and Setup

The project requires a stable Python environment (Python 3.10 is recommended).

### Core Requirements

```bash
pip install opencv-python numpy matplotlib
```
## 4. Performance Analysis & Failure Modes (Project Report) 
This section addresses the key learning goals: analyzing quality metrics, failure modes, the CV vs. DL comparison, and the safety implications as required by the project brief.
### 4.1 Quality Metrics
The system's performance is evaluated using three key metrics:
Per-frame Side Detection Accuracy: % of frames with correct LeftDetected: YES/NO status.
Curve Quality: Mean absolute pixel error of the fitted polyline vs. ground truth.
Temporal Stability: Standard deviation of the lateral offset on straight segments to measure "jitter."
### 4.2 Success Cases (Operational Design Domain)
The CV pipeline performs reliably under its Operational Design Domain (ODD):
Clear daylight conditions.
Well-maintained highway roads with clear lane markings.
Minimal shadows and no precipitation.
### 4.3 Failure Case Analysis
The primary weakness of this CV pipeline is its fragility and lack of generalizability. The system relies on static, hard-coded thresholds (HLS-S, Sobel-X) and fixed geometry (ROI, IPM points).
This leads to catastrophic failure in common scenarios:
Hard Shadows: A dark shadow across the lane breaks both the S-channel and Sobel thresholds, causing the algorithm to lose the line.
Faded/Worn Paint: Weak lane markings do not have enough saturation (S-channel) or a strong enough gradient (Sobel) to pass the fixed thresholds.
Rapid Light Changes: Exiting a tunnel causes the thresholds to fail due to sudden overexposure.
Complex Geometries: Merges, exits, or urban roads with complex markings confuse the sliding_window logic, which assumes two parallel-ish lines.
### 4.4 Comparison: Classical CV vs. Neural Segmentation
This analysis highlights the "cost" of the classical CV algorithm.
Classical CV (This Project): Fast to implement and computationally cheap, but brittle. It answers "Is this pixel bright and does it have an edge?"
Neural Segmentation (DL): A Deep Learning model (like U-Net) trained on a large dataset (like TuSimple or CULane) would solve these failure modes. It learns the semantic concept of a "lane," making it robust to shadows, faded paint, and varied lighting. It answers "Is this pixel part of a lane, regardless of its current brightness?"
## 5. Future Work & Extensions
While this project implements a robust CV baseline, several extensions (as outlined in the project brief) are possible:
Quality-Aware LKA: Implement a "driver takeover" event if the confidence score for either lane drops below a threshold for N consecutive frames.
Advanced Domain Adaptation: Test the pipeline on night or rain clips, using techniques like CLAHE or comparing its failure against a pre-trained DL model.
Curvature & Speed Advisory: Use the calculated radius of curvature to suggest a safe cornering speed.
Camera-to-Meters: Implement a more robust pixel-to-meter conversion using homography scaling.