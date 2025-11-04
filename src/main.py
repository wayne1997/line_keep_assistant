import cv2
import numpy as np

from final_draw import draw_final_lines
from line_detector import find_and_fit_lanes, calculate_confidence_and_flags  # Necesitas adaptar esta función
from line_detector import measure_curvature_and_position
from preprocess import PreprocessVideo
from src.overlay import CSVWriter
from warp import warp_function



def process_video(file_path: str = ''):
    csv_writer = CSVWriter("per_frame.csv")
    #State variables init
    LEFT_FIT_HISTORY = []
    RIGHT_FIT_HISTORY = []
    HISTORY_LENGTH = 10

    # Variables for saving past states of points
    left_fit_prev = None 
    right_fit_prev = None

    pre_process = PreprocessVideo()
    cap = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"Error opening video file: {file_path}")
        return

    #Get the video properties such as: height and weight
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f'Video opened successfully {file_path}')
    print(f'Dimensions {frame_width} x {frame_height} | FPS: {fps}')
    print('Press Q to exit')

    # Video process loop
    while(cap.isOpened()):
        ret, frame = cap.read()
        if ret:
            #FASE 1: Perception
            # In this step is necessary to work into a HLS color space to get a binary image.
            # Based on this image we can detect the abrupt change on the image pixels using Sobel filters.
            processed_binary = pre_process.combined_threshold(frame)
            # In this project we propuse a region of interest that is represented by a parallelogram.
            processed_binary = pre_process.region_of_interest(processed_binary)

            warped_frame, Minv = warp_function(processed_binary)

            left_fit, right_fit, visualized_lanes, left_fitx_raw, right_fitx_raw, ploty, left_inds, right_inds = find_and_fit_lanes(
                warped_frame, left_fit_prev, right_fit_prev
            )

            LEFT_FIT_HISTORY.append(left_fit)
            RIGHT_FIT_HISTORY.append(right_fit)

            if len(LEFT_FIT_HISTORY) > HISTORY_LENGTH:
                LEFT_FIT_HISTORY.pop(0)
            left_fit_smoothed = np.mean(LEFT_FIT_HISTORY, axis=0)

            if len(RIGHT_FIT_HISTORY) > HISTORY_LENGTH:
                RIGHT_FIT_HISTORY.pop(0)
            right_fit_smoothed = np.mean(RIGHT_FIT_HISTORY, axis=0)

            # --- D. USE SOFT COEFFICIENTS---
            left_fitx = left_fit_smoothed[0]*ploty**2 + left_fit_smoothed[1]*ploty + left_fit_smoothed[2]
            right_fitx = right_fit_smoothed[0]*ploty**2 + right_fit_smoothed[1]*ploty + right_fit_smoothed[2]

            left_curverad, right_curverad, center_offset_m = measure_curvature_and_position(
                ploty, left_fit_smoothed, right_fit_smoothed, left_fitx, right_fitx, frame.shape
            )

            final_result = draw_final_lines(frame, warped_frame, Minv, left_fitx, right_fitx, ploty)

            # A. Calcular Confianza y Banderas
            left_detected, right_detected, left_conf, right_conf = calculate_confidence_and_flags(
                left_inds, right_inds, frame_height, frame_width
            )

            # B. Escribir la fila en el CSV
            csv_writer.write_row(left_detected, right_detected, left_conf, right_conf, center_offset_m)


            left_fit_prev = left_fit_smoothed
            right_fit_prev = right_fit_smoothed

            DEVIATION_THRESHOLD_M = 0.30

            if abs(center_offset_m) > DEVIATION_THRESHOLD_M:
                alert_text = "ALERT! | CARREL DEVIATION"
                alert_color = (0, 0, 255)
            else:
                alert_text = "LKA ACTIVE | OK"
                alert_color = (0,255,0)

            #Style Text Parameters
            font = cv2.FONT_HERSHEY_SIMPLEX
            alert_pos = (frame_width-600, 50)
            font_scale = 1
            font_thickness = 2
            outline_color = (0, 0, 0)
            outline_thickness = font_thickness + 2

            cv2.putText(final_result, alert_text, alert_pos, font, font_scale,
            outline_color, outline_thickness, cv2.LINE_AA)
            cv2.putText(final_result, alert_text, alert_pos, font, font_scale,
            alert_color, font_thickness, cv2.LINE_AA)

            cv2.imshow('LKA Pipeline - Final Result', final_result)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        else:
            break

    #Clean resources
    cap.release()
    cv2.destroyAllWindows()
    csv_writer.close()
    print('Processing finished')

def main():
    FILE_PATH = '/Users/ander/Developer/Master/SensorVehicles/line_keep_assistant/data/testing/ideal_testing.mp4'
    process_video(FILE_PATH)


if __name__ == '__main__':
    main()