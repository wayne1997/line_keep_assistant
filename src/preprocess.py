import cv2
import numpy as np

class PreprocessVideo:

    def region_of_interest(self, img):
        img_height = img.shape[0]
        img_width = img.shape[1]

        vertices = np.array([
            [(img_width * 0.05,  img_height * 0.90),  # Inferior Izquierda (Recortando el capó)
            (img_width * 0.35, img_height * 0.52),  # Superior Izquierda (Recortando el horizonte/cielo)
            (img_width * 0.65, img_height * 0.52),  # Superior Derecha
            (img_width * 0.95,  img_height * 0.90)]   # Inferior Derecha
        ], dtype=np.int32)

        # Crea una matriz de ceros (negra) con el tamaño de la imagen de entrada
        mask = np.zeros_like(img)

        # Rellena el polígono de los vértices con valor 255 (blanco)
        cv2.fillPoly(mask, vertices, 255)

        # Aplica la máscara: realiza un AND lógico entre la imagen binaria
        # y la máscara. Solo los píxeles blancos que estén DENTRO del trapecio
        # permanecerán blancos.
        masked_img = cv2.bitwise_and(img, mask)

        return masked_img


    def combined_threshold(self, img):
        """
        Combina la umbralización de Color y Gradiente para un resultado robusto.
        """
        # 1. Obtener el umbral de Saturación (Color)
        # Umbrales típicos de S-channel: (170, 255) para amarillas brillantes o (100, 255) para un rango más amplio.
        s_binary = self.hls_select(img, thresh=(90, 255))

        # 2. Obtener el umbral de Sobel (Gradiente) en X (bordes verticales)
        # Umbrales típicos de Sobel: (30, 100)
        sobel_binary = self.abs_sobel_thresh(img, orient='x', thresh=(30, 100))

        # 3. Combinar las dos máscaras (operación OR lógica)
        # Queremos que un píxel sea blanco (1) si pasó el test de COLOR O el test de GRADIENTE.
        combined_binary = np.zeros_like(s_binary)
        combined_binary[(s_binary == 1) | (sobel_binary == 1)] = 255
        # Multiplicamos por 255 para que el output sea visible como imagen (0 o 255)

        return combined_binary

    def abs_sobel_thresh(self, img, orient='x', thresh=(75, 100)):
        """
        Aplica el filtro Sobel para detectar bordes verticales (orient='x').
        Esto es crucial para encontrar los bordes afilados de las líneas de carril.
        """
        # 1. Convertir a escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. Aplicar el filtro Sobel según la orientación
        if orient == 'x':
            abs_sobel = np.absolute(cv2.Sobel(gray, cv2.CV_64F, 1, 0)) # Sobel en X
        elif orient == 'y':
            abs_sobel = np.absolute(cv2.Sobel(gray, cv2.CV_64F, 0, 1)) # Sobel en Y
        else:
            return np.zeros_like(gray)

        # 3. Escalar a 8-bit y convertir a entero
        scaled_sobel = np.uint8(255 * abs_sobel / np.max(abs_sobel))

        # 4. Aplicar el umbral binario
        binary_output = np.zeros_like(scaled_sobel)
        binary_output[(scaled_sobel >= thresh[0]) & (scaled_sobel <= thresh[1])] = 1

        return binary_output

    def hls_select(self, img, thresh=(100, 255)):
        """
            Aplica umbralización al canal S (Saturación) del espacio de color HLS.
            Esto ayuda a aislar el color de las líneas de carril (blanco/amarillo)
            independientemente de las sombras o la iluminación.
        """

        #1. Convert from RGB to HLS
        hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)

        #2. Seleccionar el canal de saturación (S)
        # HLS tiene tres canales: H (0), L(1), S(2)
        s_channel = hls[:,:, 2]

        # 3. Aplicar el umbral binario al canal S
        binary_output = np.zeros_like(s_channel)
        binary_output[(s_channel >= thresh[0]) & (s_channel <= thresh[1])] = 1

        return binary_output