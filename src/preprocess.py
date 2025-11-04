import cv2
import numpy as np

class PreprocessVideo:

    def hls_select(self, img, thresh=(100, 255)):
        """
            Applies the threshold to the channel-s (saturation) in a HLS color space system.
            This is beneficial for splitting the color related to the carrel lines (white and yellow).
            This process is independent to the brightness or lightning.
        """
        #1. Convert from RGB to HLS
        hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
        #2. Getting the S-Channel
        #HLS has three channels - Hue(0)/Light(1)/Saturation(2) <- The projects works with this space
        s_channel = hls[:,:, 2]
        # 3. Get values between 100 and 255 from the binary form of the S-Channel
        binary_output = np.zeros_like(s_channel)
        binary_output[(s_channel >= thresh[0]) & (s_channel <= thresh[1])] = 1
        return binary_output

    def combined_threshold(self, img):
        """
        Combines the threshold of color and the gradient for a stronger result.
        """
        # Get the saturation threshold for yellow lines on S-Channel (100, 255)
        s_binary = self.hls_select(img, thresh=(90, 255))
        #2. Getting the Sobel Threshold for vertical borders | Typical Sobel thresholds (30, 100)
        sobel_binary = self.abs_sobel_thresh(img, orient='x', thresh=(30, 100))
        #3, Masks combination using a function OR
        #If the pixel is white that means it passed the color test or gradient color.
        combined_binary = np.zeros_like(s_binary)
        combined_binary[(s_binary == 1) | (sobel_binary == 1)] = 255
        return combined_binary

    def abs_sobel_thresh(self, img, orient='x', thresh=(90, 100)):
        """
        Applies the filter Sobel for detecting vertical borders. This is important
        for carrel lines detection.
        """
        # 1. Convert the image into gray scale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 2. Apply the filter based on the orientation
        if orient == 'x':
            abs_sobel = np.absolute(cv2.Sobel(gray, cv2.CV_64F, 1, 0)) # Sobel en X
        elif orient == 'y':
            abs_sobel = np.absolute(cv2.Sobel(gray, cv2.CV_64F, 0, 1)) # Sobel en Y
        else:
            return np.zeros_like(gray)
        scaled_sobel = np.uint8(255 * abs_sobel / np.max(abs_sobel))
        # 4. Applying the binary threshold
        binary_output = np.zeros_like(scaled_sobel)
        binary_output[(scaled_sobel >= thresh[0]) & (scaled_sobel <= thresh[1])] = 1
        return binary_output

    def region_of_interest(self, img):
        """
        Creates a parallelogram as a region of interest. For this project
        it is considered to build a polygon and applying a mask (It operates with a
        function AND).
        """
        img_height = img.shape[0]
        img_width = img.shape[1]
        vertices = np.array([
            [(img_width * 0.03,  img_height * 0.90),  # Bottom left (Remove the hood(capo) area)
            (img_width * 0.35, img_height * 0.52),  # Top left (Cut the horizon )
            (img_width * 0.60, img_height * 0.52),  # Top right
            (img_width * 0.85,  img_height * 0.9)]   # Top right
        ], dtype=np.int32)
        # Crates a black mask based on image size
        mask = np.zeros_like(img)
        #Fill the polygon with white spaces
        cv2.fillPoly(mask, vertices, 255)
        # Applying the mask using a logic function AND
        masked_img = cv2.bitwise_and(img, mask)
        return masked_img