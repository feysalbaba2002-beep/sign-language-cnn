"""
Find the hand in a photo and draw it as a skeleton
Static Sign Language Alphabet Recognition System using CNN

Used by train.py and app.py, so the CNN always gets the same kind of image:
a coloured hand skeleton on black, without the background of the photo.

MediaPipe finds the 21 points of the hand. It only gives the points: the
letter is recognised by our own CNN. Works without internet, because the
MediaPipe model is saved in model/hand_landmarker.task.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

TASK_FILE = Path(__file__).resolve().parent / "model" / "hand_landmarker.task"

SEARCH_SIZE = 400                       # longest side of the photo when searching
# These settings were chosen with the photos of P01 only, never the test person
MIN_CONFIDENCE = 0.1                    # low: the checks below remove wrong hands
BORDERS = (0, 0.15, 0.30, 0.45, 0.60)   # grey borders to try
ANGLES = (0, -20, 20)                   # small rotations to try, in degrees
PHOTO_TRIES = [(border, angle) for border in BORDERS for angle in ANGLES]
CAMERA_TRIES = [(0.15, angle) for angle in ANGLES]    # fewer, to stay fast
SAME = 0.15                             # points this close (x hand size) = same skeleton
MIN_VOTES = 2                           # tries that must give the same skeleton
MIN_SIZE = 0.6                          # smaller than this x the largest = wrong
GREY = (128, 128, 128)
MARGIN = 1.3                            # the square is 1.3 times the hand size
IMAGE_SIZE = 96                         # size of the image for the CNN

# Each finger: its points, starting at the wrist (0), and its colour (BGR)
FINGERS = (
    ((0, 1, 2, 3, 4), (0, 0, 255)),          # thumb: red
    ((0, 5, 6, 7, 8), (0, 255, 255)),        # index: yellow
    ((0, 9, 10, 11, 12), (0, 255, 0)),       # middle: green
    ((0, 13, 14, 15, 16), (255, 128, 0)),    # ring: blue
    ((0, 17, 18, 19, 20), (255, 0, 255)),    # little: pink
)


@lru_cache(maxsize=1)
def detector():
    """Load MediaPipe once, the first time it is needed."""
    from mediapipe.tasks.python import BaseOptions, vision
    if not TASK_FILE.exists():
        raise FileNotFoundError(f"Missing file: {TASK_FILE}")
    # Give the bytes, not the path: some Windows paths cause problems
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=TASK_FILE.read_bytes()),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=MIN_CONFIDENCE,
        min_hand_presence_confidence=MIN_CONFIDENCE))


def search(small, border, angle):
    """One try on a 400 px RGB image. Returns (points, score) or None."""
    import mediapipe as mp
    border = int(SEARCH_SIZE * border)
    padded = cv2.copyMakeBorder(small, border, border, border, border,
                                cv2.BORDER_CONSTANT, value=GREY)
    height, width = padded.shape[:2]
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    if angle:
        padded = cv2.warpAffine(padded, turn, (width, height), borderValue=GREY)
    result = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=padded))
    if not result.hand_landmarks:
        return None
    points = np.array([[(p.x * width, p.y * height) for p in result.hand_landmarks[0]]])
    points = cv2.transform(points, cv2.invertAffineTransform(turn))[0]    # turn back
    # The only score MediaPipe gives for a hand is its left/right score
    return points - border, result.handedness[0][0].score


def hand_size(points):
    return max((points.max(axis=0) - points.min(axis=0)).max(), 1)


def choose(found):
    """The best of several (points, score), or None if they are not reliable."""
    # A real hand gives the same skeleton in several tries, a wrong one does not
    votes = [sum(np.linalg.norm(other - points, axis=1).mean() < SAME * hand_size(points)
                 for other, _ in found) for points, _ in found]
    if max(votes, default=0) < MIN_VOTES:
        return None
    found = [f for f, v in zip(found, votes) if v >= max(MIN_VOTES, max(votes) / 2)]
    # Leave out tiny skeletons inside the hand, then take the highest score
    largest = max(hand_size(points) for points, _ in found)
    found = [f for f in found if hand_size(f[0]) >= MIN_SIZE * largest]
    return max(found, key=lambda f: f[1])[0]


def find_hand(image, tries=PHOTO_TRIES):
    """The 21 points (x, y) in pixels of this BGR image, or None if no hand."""
    scale = SEARCH_SIZE / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    found = [search(small, border, angle) for border, angle in tries]
    points = choose([f for f in found if f])
    return None if points is None else points / scale      # back to the original photo


def draw(image, points, thickness):
    """Draw the skeleton on this image."""
    points = np.round(points).astype(int).tolist()
    for finger, colour in FINGERS:
        for a, b in zip(finger, finger[1:]):
            cv2.line(image, points[a], points[b], colour, thickness, cv2.LINE_AA)


def skeleton(points):
    """The image for the CNN: the hand centred on black, 96 x 96 pixels."""
    low, high = points.min(axis=0), points.max(axis=0)
    square = max((high - low).max() * MARGIN, 1)
    corner = (low + high) / 2 - square / 2
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    draw(image, (points - corner) * IMAGE_SIZE / square, 2)
    return image


def hand_image(image):
    """Photo in, skeleton image out. None if there is no hand."""
    points = find_hand(image)
    return None if points is None else skeleton(points)
