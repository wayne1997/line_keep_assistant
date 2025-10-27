import os
from pathlib import Path
import cv2
import numpy as np

def draw_final_lines(undist_img, warped_img, Minv, left_fitx, right_fitx, ploty):
    # Crear una imagen negra para dibujar las líneas
    warp_zero = np.zeros_like(warped_img).astype(np.uint8)
    color_warp = np.dstack((warp_zero, warp_zero, warp_zero))

    # Definir los puntos para el polígono de relleno (el área de carril)
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    pts = np.hstack((pts_left, pts_right))

    # Rellenar el área de carril (en verde)
    cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))

    # Proyectar el área coloreada de vuelta al espacio original (usando Minv)
    newwarp = cv2.warpPerspective(color_warp, Minv, (undist_img.shape[1], undist_img.shape[0]))
    
    # Combinar la imagen original con la proyección coloreada
    result = cv2.addWeighted(undist_img, 1, newwarp, 0.3, 0)

    return result