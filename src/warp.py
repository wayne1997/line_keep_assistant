import cv2
import numpy as np
#TODO: Analizar el codigo fuente y construir una documentacion adecuada.
def warp_function(img):
    img_size = (img.shape[1], img.shape[0]) # (Ancho, Alto)

    # -------------------------------------------------------------
    # 1. Puntos Fuente (Source Points - SRC) - LA VISTA DEL CONDUCTOR
    # Estos puntos deben ser calibrados a tu video. Representan un trapecio
    # que cubre la carretera en perspectiva.
    #
    # ADVERTENCIA: DEBES AJUSTAR ESTOS 4 PUNTOS CON PRECISIÓN.
    # -------------------------------------------------------------
    src_points = np.float32([
        (585, 340),  # Superior izquierda (cerca del punto de fuga)
        (705, 340),  # Superior derecha
        (1120, 720), # Inferior derecha (cerca del coche)
        (190, 720)   # Inferior izquierda
    ])

    # 2. Puntos Destino (Destination Points - DST) - LA VISTA CENITAL
    # Estos puntos definen un rectángulo perfecto, forzando la paralelización.
    offset_x = 300 # Margen desde los bordes para centrar el carril
    offset_y = 200

    dst_points = np.float32([
        (offset_x, offset_y),             # Superior izquierda del rectángulo
        (img_size[0] - offset_x, 0), # Superior derecha del rectángulo
        (img_size[0] - offset_y, img_size[1]), # Inferior derecha del rectángulo
        (offset_x, img_size[1]-50)    # Inferior izquierda del rectángulo
    ])

    # 3. Calcular la Matriz de Transformación (M) y su inversa (Minv)
    # M: Para deformar la imagen de SRC a DST (perspectiva a cenital).
    # Minv: Necesaria más adelante para dibujar las líneas sobre el frame original.
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    Minv = cv2.getPerspectiveTransform(dst_points, src_points) 
    
    # 4. Aplicar la Transformación de Perspectiva
    warped_img = cv2.warpPerspective(img, M, img_size, flags=cv2.INTER_LINEAR)

    return warped_img, Minv