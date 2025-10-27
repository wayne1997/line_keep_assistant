# src/lane_detector.py (Crea este nuevo archivo)

import numpy as np
import cv2

def find_and_fit_lanes(binary_warped):
    """
    Encuentra los píxeles de las líneas de carril usando el método de "Ventanas Deslizantes" 
    y ajusta un polinomio de segundo grado a la izquierda y a la derecha.
    """

    # Tomar un histograma de la mitad inferior de la imagen
    histogram = np.sum(binary_warped[binary_warped.shape[0]*2//3:,:], axis=0)

    # Crear una imagen de salida para dibujar las ventanas y líneas
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255

    # Encontrar el pico de la mitad izquierda y derecha del histograma
    midpoint = np.int64(histogram.shape[0]//2)
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    # Definir el número de ventanas (windows) y su altura
    nwindows = 9
    window_height = np.int64(binary_warped.shape[0]//nwindows)
    
    # Identificar todos los píxeles blancos (nonzero) en la imagen
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    
    # Puntos iniciales
    leftx_current = leftx_base
    rightx_current = rightx_base
    
    # Definir el ancho de la ventana y el número mínimo de píxeles
    margin = 100
    minpix = 50
    
    # Listas para almacenar los índices de píxeles de las líneas
    left_lane_inds = []
    right_lane_inds = []

    # Bucle a través de las ventanas
    for window in range(nwindows):
        # ... (Lógica para definir los límites de las ventanas)
        win_y_low = binary_warped.shape[0] - (window+1)*window_height
        win_y_high = binary_warped.shape[0] - window*window_height
        
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin
        
        # ... (Lógica para identificar píxeles dentro de los límites de cada ventana)
        good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                          (nonzerox >= win_xleft_low) &  (nonzerox < win_xleft_high)).nonzero()[0]
        good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                           (nonzerox >= win_xright_low) &  (nonzerox < win_xright_high)).nonzero()[0]
        
        # Añadir los índices de píxeles a las listas
        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)
        
        # Si encuentras suficientes píxeles, recentra la siguiente ventana
        if len(good_left_inds) > minpix:
            leftx_current = np.int64(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = np.int64(np.mean(nonzerox[good_right_inds]))

    # Concatenar los índices
    try:
        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)
    except ValueError:
        # Esto ocurre si no se encuentran píxeles en alguna ventana
        pass

    # Extraer las coordenadas de los píxeles de las líneas
    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds] 
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]

    # -------------------------------------------------------------------------
    # 3. Ajustar el polinomio de 2° grado (Ax^2 + Bx + C)
    # -------------------------------------------------------------------------
    left_fit = np.polyfit(lefty, leftx, 2)
    right_fit = np.polyfit(righty, rightx, 2)


    # -------------------------------------------------------------------------
    # 4. Generar líneas del polinomio para la visualización
    # -------------------------------------------------------------------------
    # Genera valores Y (verticales) para trazar la línea
    ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])
    
    # Calcula los valores X (horizontales) correspondientes usando el polinomio
    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
    right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]

    # Crear una imagen de salida para dibujar las líneas (debe ser a color)
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
    
    # Colorear los píxeles de las líneas encontradas (opcional, pero ayuda a debuggear)
    out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [255, 0, 0]   # Rojo para izquierda
    out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [0, 0, 255] # Azul para derecha

    # 5. Dibujar las líneas del polinomio (en verde)
    
    # Usamos cv2.polylines para dibujar la curva suave
    left_line_pts = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    cv2.polylines(out_img, np.int32(left_line_pts), isClosed=False, color=(0, 255, 0), thickness=5)
    
    right_line_pts = np.array([np.transpose(np.vstack([right_fitx, ploty]))])
    cv2.polylines(out_img, np.int32(right_line_pts), isClosed=False, color=(0, 255, 0), thickness=5)
    
    # -------------------------------------------------------------------------
    # Devolvemos la imagen con el ajuste dibujado
    # -------------------------------------------------------------------------
    return left_fit, right_fit, out_img, left_fitx, right_fitx, ploty

# src/lane_detector.py (Añadir al final de find_and_fit_lanes o en una nueva función)

def measure_curvature_and_position(ploty, left_fit, right_fit,left_fitx, right_fitx, img_shape):
    # Conversión de píxeles a metros (estándar Udacity)
    ym_per_pix = 30 / 720  # 30 metros de carretera cubiertos por 720 píxeles
    xm_per_pix = 3.7 / 700 # 3.7 metros de ancho de carril cubiertos por 700 píxeles de ancho IPM
    
    # 1. Recalcular los ajustes polinomiales usando unidades métricas
    # Seleccionamos el punto más cercano (el final de la imagen) para el cálculo de radio
    y_eval = np.max(ploty) 
    
    # Recalcular los polinomios ajustados con la conversión métrica (para obtener los coeficientes A, B, C en metros)
    left_fit_cr = np.polyfit(ploty*ym_per_pix, left_fitx*xm_per_pix, 2)
    right_fit_cr = np.polyfit(ploty*ym_per_pix, right_fitx*xm_per_pix, 2)
    
    # 2. Calcular el Radio de Curvatura (fórmula: R = [1 + (2Ay + B)^2]^(3/2) / |2A|)
    left_curverad = ((1 + (2*left_fit_cr[0]*y_eval*ym_per_pix + left_fit_cr[1])**2)**1.5) / np.abs(2*left_fit_cr[0])
    right_curverad = ((1 + (2*right_fit_cr[0]*y_eval*ym_per_pix + right_fit_cr[1])**2)**1.5) / np.abs(2*right_fit_cr[0])
    
    # 3. Calcular el Desplazamiento del Coche (Center Offset)
    # Asumimos que el centro del coche está en la base de la imagen (x_center = img_shape[1]/2)
    center_of_lane_base = (left_fitx[-1] + right_fitx[-1]) / 2 # Posición media del carril en el píxel base
    center_offset_pix = center_of_lane_base - img_shape[1]/2
    center_offset_m = center_offset_pix * xm_per_pix
    
    return left_curverad, right_curverad, center_offset_m

