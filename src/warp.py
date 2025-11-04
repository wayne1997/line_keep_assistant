import cv2
import numpy as np
def warp_function(img):
    img_size = (img.shape[1], img.shape[0])
    src_points = np.float32([
        (585, 340),
        (705, 340),
        (1120, 720),
        (190, 720)
    ])
    offset_x = 300
    offset_y = 200
    dst_points = np.float32([
        (offset_x, offset_y),
        (img_size[0] - offset_x, 0),
        (img_size[0] - offset_y, img_size[1]),
        (offset_x, img_size[1]-50)
    ])
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    Minv = cv2.getPerspectiveTransform(dst_points, src_points)
    warped_img = cv2.warpPerspective(img, M, img_size, flags=cv2.INTER_LINEAR)
    return warped_img, Minv