"""
Second version of the image for the CNN: skeleton + grayscale photo of the hand
Static Sign Language Alphabet Recognition System using CNN

Used by crossval_gray.py and app.py. In a fist (E, M, N, S, T) the skeleton
shows the thumb poorly, so the CNN also gets the real hand, cut out with the
same square as the skeleton. The image has 4 channels: 3 skeleton + 1 gray.
"""

import cv2
import numpy as np

from hand import IMAGE_SIZE, MARGIN, hand_size, skeleton


def gray_crop(image, points):
    """The square around the hand, in gray, 96 x 96. Same square as skeleton()."""
    size = int(np.ceil(hand_size(points) * MARGIN))
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    left, top = np.round(middle - size / 2).astype(int)
    crop = np.full((size, size), 128, np.uint8)          # gray outside the photo
    x1, y1 = max(left, 0), max(top, 0)
    x2, y2 = min(left + size, image.shape[1]), min(top + size, image.shape[0])
    if x1 < x2 and y1 < y2:
        crop[y1 - top:y2 - top, x1 - left:x2 - left] = cv2.cvtColor(
            image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_AREA if size > IMAGE_SIZE else cv2.INTER_LINEAR)


def skeleton_and_gray(image, points):
    """96 x 96 x 4: the skeleton and the gray hand, exactly on top of each other."""
    return np.dstack([skeleton(points), gray_crop(image, points)])
