# src/lane_detector.py (Crea este nuevo archivo)

import numpy as np
import cv2

# src/line_detector.py (or src/metrics.py)

import numpy as np


def calculate_confidence_and_flags(left_inds, right_inds, img_height, img_width):
    """
    Calculates confidence based on pixel count and determines the detection flags.

    left_inds/right_inds: Indices of pixels found by the sliding window/search margin.
    """

    # 1. Normalization: Define maximum expected pixel count for a clean, full line
    # NOTE: This value must be manually tuned based on the warped image size.
    MAX_PIXELS_EXPECTED = 15000

    # Count pixels found
    left_pixel_count = len(left_inds)
    right_pixel_count = len(right_inds)

    # Calculate Raw Confidence (capped at 1.0)
    left_conf = min(1.0, left_pixel_count / MAX_PIXELS_EXPECTED)
    right_conf = min(1.0, right_pixel_count / MAX_PIXELS_EXPECTED)

    # 2. Detection Flags (Using the threshold tau ≈ 0.6)
    TAU = 0.60
    left_detected = left_conf > TAU
    right_detected = right_conf > TAU

    # In a real system, confidence would also include the polynomial fit residual and temporal consistency.

    return left_detected, right_detected, left_conf, right_conf

def find_and_fit_lanes(binary_warped, left_fit_smoothed=None, right_fit_smoothed=None):
    """
    Finds the lane line pixels using the "Sliding Windows" method,
    fits a second-degree polynomial, and returns the raw coefficients.
    Uses the smoothed coefficients (if provided) for the final drawing.
    """

    histogram = np.sum(binary_warped[binary_warped.shape[0]*2//3:,:], axis=0)

    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255

    midpoint = np.int64(histogram.shape[0]//2)
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    nwindows = 9
    window_height = np.int64(binary_warped.shape[0]//nwindows)

    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base

    margin = 100
    minpix = 50

    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window+1)*window_height
        win_y_high = binary_warped.shape[0] - window*window_height
        
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                          (nonzerox >= win_xleft_low) &  (nonzerox < win_xleft_high)).nonzero()[0]
        good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                           (nonzerox >= win_xright_low) &  (nonzerox < win_xright_high)).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        if len(good_left_inds) > minpix:
            leftx_current = np.int64(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = np.int64(np.mean(nonzerox[good_right_inds]))

    try:
        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)
    except ValueError:
        pass

    leftx = nonzerox[left_lane_inds] if len(left_lane_inds) > 0 else np.array([])
    lefty = nonzeroy[left_lane_inds] if len(left_lane_inds) > 0 else np.array([]) 
    rightx = nonzerox[right_lane_inds] if len(right_lane_inds) > 0 else np.array([])
    righty = nonzeroy[right_lane_inds] if len(right_lane_inds) > 0 else np.array([])

    default_fit = np.array([0., 0., 0.])
    left_fit = default_fit
    right_fit = default_fit

    if len(lefty) > minpix:
        left_fit = np.polyfit(lefty, leftx, 2)
    
    if len(righty) > minpix:
        right_fit = np.polyfit(righty, rightx, 2)

    if left_fit_smoothed is not None and right_fit_smoothed is not None:
        draw_left_fit = left_fit_smoothed
        draw_right_fit = right_fit_smoothed
    else:
        draw_left_fit = left_fit
        draw_right_fit = right_fit

    ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])

    left_fitx = draw_left_fit[0]*ploty**2 + draw_left_fit[1]*ploty + draw_left_fit[2]
    right_fitx = draw_right_fit[0]*ploty**2 + draw_right_fit[1]*ploty + draw_right_fit[2]

    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255

    if len(left_lane_inds) > 0:
        out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [255, 0, 0]   # Rojo para izquierda
    if len(right_lane_inds) > 0:
        out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [0, 0, 255] # Azul para derecha


    if not np.array_equal(draw_left_fit, default_fit):
        left_line_pts = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        cv2.polylines(out_img, np.int32(left_line_pts), isClosed=False, color=(0, 255, 0), thickness=5)
    
    if not np.array_equal(draw_right_fit, default_fit):
        right_line_pts = np.array([np.transpose(np.vstack([right_fitx, ploty]))])
        cv2.polylines(out_img, np.int32(right_line_pts), isClosed=False, color=(0, 255, 0), thickness=5)

    return left_fit, right_fit, out_img, left_fitx, right_fitx, ploty, left_lane_inds, right_lane_inds


def measure_curvature_and_position(ploty, left_fit, right_fit,left_fitx, right_fitx, img_shape):
    ym_per_pix = 30 / 720
    xm_per_pix = 3.7 / 700

    y_eval = np.max(ploty)

    left_fit_cr = np.polyfit(ploty*ym_per_pix, left_fitx*xm_per_pix, 2)
    right_fit_cr = np.polyfit(ploty*ym_per_pix, right_fitx*xm_per_pix, 2)

    left_curverad = ((1 + (2*left_fit_cr[0]*y_eval*ym_per_pix + left_fit_cr[1])**2)**1.5) / np.abs(2*left_fit_cr[0])
    right_curverad = ((1 + (2*right_fit_cr[0]*y_eval*ym_per_pix + right_fit_cr[1])**2)**1.5) / np.abs(2*right_fit_cr[0])

    center_of_lane_base = (left_fitx[-1] + right_fitx[-1]) / 2
    center_offset_pix = center_of_lane_base - img_shape[1]/2
    center_offset_m = center_offset_pix * xm_per_pix
    
    return left_curverad, right_curverad, center_offset_m

