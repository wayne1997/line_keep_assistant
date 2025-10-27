import os
from pathlib import Path
import cv2
import numpy as np

from final_draw import draw_final_lines
from line_detector import find_and_fit_lanes, measure_curvature_and_position
from preprocess import PreprocessVideo
from warp import warp_function

def process_video(scale_factor: float = 0.8, file_path: str = ''):
    pre_process = PreprocessVideo()
    cap = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"Error opening video file {file_path}")
        return

    #Get the video properties such as: height and weight
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f'Video opened successfully {file_path}')
    print(f'Dimensions {frame_width} x {frame_height} | FPS: {fps}')
    print('Press Q to exit')

    #Video process loop
    while(cap.isOpened()):
        ret, frame = cap.read()
        if ret:
            # processed_frame = frame
            processed_binary = pre_process.combined_threshold(frame)
            processed_binary = pre_process.region_of_interest(processed_binary)
            warped_frame, Minv = warp_function(processed_binary)
            left_fit, right_fit, visualized_lanes, left_fitx, right_fitx, ploty = \
            find_and_fit_lanes(warped_frame)
            # FASE 3b: Cálculo Métrico (Curvatura y Desplazamiento)
            left_curverad, right_curverad, center_offset_m = measure_curvature_and_position(
                ploty, left_fit, right_fit, left_fitx, right_fitx, frame.shape 
            )
            final_result = draw_final_lines(frame, warped_frame, Minv, left_fitx, right_fitx, ploty)
            avg_curverad = (left_curverad + right_curverad) / 2
            text_rad = "Radio de Curvatura: " + "{:0.2f}".format(avg_curverad) + " m"
            cv2.putText(final_result, text_rad, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            if center_offset_m > 0:
                direction = "derecha"
            else:
                direction = "izquierda"
            text_off = "Desplazamiento del Centro: " + "{:0.2f}".format(abs(center_offset_m)) + " m a la " + direction
            cv2.putText(final_result, text_off, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            # Mostrar el frame procesado
            cv2.imshow('LKA Pipeline - Resultado Final', final_result)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        else:
            break

    #Clean resources
    cap.release()
    cv2.destroyAllWindows()
    print('Processing finished')

def main():
    FILE_PATH = '/Users/alexthg/Developer/University/vehicles_sensors_course/line_detector/data/test_two.mp4'
    SCALE_FACTOR = 0.8
    process_video(SCALE_FACTOR, FILE_PATH)


if __name__ == '__main__':
    main()