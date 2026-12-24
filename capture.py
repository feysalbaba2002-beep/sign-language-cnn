"""
Step 4: Photo capture program
Static Sign Language Alphabet Recognition System using CNN

Saves hand photos into one folder per letter:
    dataset/raw/A/P01_A_01.jpg
P01 is the person's code. Never use real names.

Run:  python capture.py        laptop camera (camera 0)
      python capture.py 1      second camera, for example a phone

Only the area inside the green box is saved, so keep faces outside it.

Take a photo: CLICK inside the green box, or press SPACE or ENTER.

Keys (click the camera window first):
    U     = undo last photo of this letter
    N     = next letter     B = previous letter
    Q     = quit (you can continue later with the same code)
"""

import re
import sys
from pathlib import Path

import cv2

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PHOTOS_PER_LETTER = 10
DATA_DIR = Path(__file__).resolve().parent / "dataset" / "raw"
WINDOW = "Sign capture"
BOX_SHARE = 0.65          # box size compared with the picture height

GREEN, WHITE, YELLOW = (0, 200, 0), (255, 255, 255), (0, 220, 255)


def ask_person():
    while True:
        code = input("Person code (P01, P02, ...): ").strip().upper()
        if re.fullmatch(r"P\d{2}", code):
            return code
        print("Please type P and two numbers, for example P01")


def photo_path(person, letter, number):
    return DATA_DIR / letter / f"{person}_{letter}_{number:02d}.jpg"


def saved_numbers(person, letter):
    return [n for n in range(1, PHOTOS_PER_LETTER + 1)
            if photo_path(person, letter, n).exists()]


def next_unfinished(person, start):
    """Index of the next letter that still needs photos, or None if all done."""
    for step in range(len(LETTERS)):
        i = (start + step) % len(LETTERS)
        if len(saved_numbers(person, LETTERS[i])) < PHOTOS_PER_LETTER:
            return i
    return None


def write(img, text, y, color=WHITE, size=0.7):
    # Black outline first, so the text is readable on any background
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


def camera_number():
    if len(sys.argv) < 2:
        return 0
    if not sys.argv[1].isdigit():
        sys.exit("The camera must be a number, for example: capture.py 1")
    return int(sys.argv[1])


def main():
    number = camera_number()
    person = ask_person()
    for letter in LETTERS:
        (DATA_DIR / letter).mkdir(parents=True, exist_ok=True)

    index = next_unfinished(person, 0)
    if index is None:
        print(f"{person} already has all photos.")
        return

    camera = cv2.VideoCapture(number)
    if not camera.isOpened():
        print(f"Cannot open camera {number}. Close other apps that use it, "
              "or try another number (0, 1, 2).")
        return

    cv2.namedWindow(WINDOW)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)   # keep it in front

    clicks = []

    def on_mouse(event, mouse_x, mouse_y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((mouse_x, mouse_y))

    cv2.setMouseCallback(WINDOW, on_mouse)
    message = ""
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("The webcam stopped sending pictures.")
                break

            # Phones send big pictures: shrink them so the window fits the screen
            shrink = 640 / max(frame.shape[:2])
            if shrink < 1:
                frame = cv2.resize(frame, None, fx=shrink, fy=shrink,
                                   interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
            side = int(min(height, width) * BOX_SHARE)
            x, y = 20, (height - side) // 2
            hand = frame[y:y + side, x:x + side].copy()

            letter = LETTERS[index]
            numbers = saved_numbers(person, letter)

            # The screen works like a mirror. The saved photo is NOT mirrored.
            screen = cv2.flip(frame, 1)
            left = width - x - side
            cv2.rectangle(screen, (left, y), (left + side, y + side), GREEN, 2)
            write(screen, f"{person}  Letter {letter}  {len(numbers)}/{PHOTOS_PER_LETTER}",
                  32, YELLOW, 0.9)
            write(screen, message, 62)
            write(screen, "CLICK box or SPACE = photo  U undo  N next  B back  Q quit",
                  height - 14, WHITE, 0.55)
            cv2.imshow(WINDOW, screen)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

            clicked = any(left <= cx <= left + side and y <= cy <= y + side
                          for cx, cy in clicks)
            clicks.clear()

            if clicked or key in (ord(" "), 13):
                free = [n for n in range(1, PHOTOS_PER_LETTER + 1) if n not in numbers]
                if not free:
                    message = f"{letter} is full. Press N"
                    continue
                path = photo_path(person, letter, free[0])
                if not cv2.imwrite(str(path), hand):
                    print("Could not save", path)
                    break
                message = f"Saved {path.name}"
                if len(free) == 1:          # that was the last one needed
                    following = next_unfinished(person, index)
                    if following is None:
                        print(f"Finished! {person} has all {len(LETTERS)} letters.")
                        break
                    index = following
                    message = f"{letter} done. Now show {LETTERS[index]}"
            elif key in (ord("u"), ord("U")) and numbers:
                photo_path(person, letter, numbers[-1]).unlink()
                message = "Last photo removed"
            elif key in (ord("n"), ord("N")):
                index, message = (index + 1) % len(LETTERS), ""
            elif key in (ord("b"), ord("B")):
                index, message = (index - 1) % len(LETTERS), ""
    finally:
        camera.release()
        cv2.destroyAllWindows()

    total = sum(len(saved_numbers(person, l)) for l in LETTERS)
    print(f"{person}: {total} of {len(LETTERS) * PHOTOS_PER_LETTER} photos saved in {DATA_DIR}")


if __name__ == "__main__":
    main()
