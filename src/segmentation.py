import cv2
import numpy as np

def segment_leaf(image):
    # BGR → HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Green color range (leaf detect karne ke liye)
    lower = np.array([10,20,10])
    upper = np.array([100, 255, 255])

    # mask create karo
    mask = cv2.inRange(hsv, lower, upper)

    # original image pe mask apply
    result = cv2.bitwise_and(image, image, mask=mask)

    return result