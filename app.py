"""
Step 8: the recognition app (for the defense)
Static Sign Language Alphabet Recognition System using CNN

Run:  python app.py

Show a hand sign inside the green box, or upload a photo.
The app finds the hand and draws it as a skeleton, the same way as train.py.
The trained CNN gives every letter a score, and the app shows the highest one.
Works without internet.
"""

import json
import os
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from PIL import Image, ImageTk

from capture import BOX_SHARE          # same green box as when the photos were taken
from hand import CAMERA_TRIES, draw, find_hand, skeleton   # same as in train.py
from hand_gray import skeleton_and_gray

HERE = Path(__file__).resolve().parent
# To switch version, change only this name:
#   sign_cnn_long.keras        skeleton only
#   sign_cnn_gray.keras   skeleton + grayscale hand (from crossval_gray.py)
MODEL_FILE = HERE / "model" / "sign_cnn_long.keras"
LABELS_FILE = HERE / "model" / "labels.json"

MIN_CONFIDENCE = 0.60    # below this the app says "Not sure"
AVERAGE_OF = 10          # number of camera predictions that are averaged
VIEW_WIDTH, VIEW_HEIGHT = 640, 480


# ---------- Prepare the image and ask the CNN ----------

class Recognizer:
    def __init__(self):
        from tensorflow import keras
        self.model = keras.models.load_model(MODEL_FILE)
        self.labels = json.loads(LABELS_FILE.read_text())
        _, size, _, channels = self.model.input_shape         # 96, and 3 or 4 channels
        self.use_gray = channels == 4
        empty = np.zeros((size, size, 3), np.uint8)           # warm up both models
        find_hand(empty)
        self.scores(empty, np.array([[0, 0], [1, 1]] + [[0, 1]] * 19))

    def scores(self, photo, points):
        """One score per letter for the hand with these 21 points in the photo."""
        image = skeleton_and_gray(photo, points) if self.use_gray else skeleton(points)
        image = image.astype("float32")
        # No division by 255 here: the model does it in its first layer
        return np.asarray(self.model(image[None], training=False))[0]


def green_box(frame):
    """Position of the box in the camera picture, the same as in capture.py."""
    height, width = frame.shape[:2]
    side = int(min(height, width) * BOX_SHARE)
    return 20, (height - side) // 2, side


def shrink(image, width, height):
    """Make the image smaller if it does not fit. Never makes it bigger."""
    scale = min(width / image.shape[1], height / image.shape[0], 1)
    if scale == 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def read_photo(path):
    """Read the whole photo, upright. None if it cannot be opened."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# ---------- The window ----------

class App:
    def __init__(self, root, recognizer):
        self.root = root
        self.recognizer = recognizer
        self.camera = None
        self.timer = None
        self.recent = deque(maxlen=AVERAGE_OF)

        root.title("Sign Language Alphabet Recognition (CNN)")
        root.protocol("WM_DELETE_WINDOW", self.close)

        bar = ttk.Frame(root, padding=10)
        bar.pack(fill="x")
        ttk.Button(bar, text="Start camera", command=self.start_camera).pack(side="left")
        ttk.Label(bar, text="Camera number:").pack(side="left", padx=(12, 4))
        self.camera_number = tk.StringVar(value="0")
        ttk.Combobox(bar, textvariable=self.camera_number, values=("0", "1", "2", "3"),
                     width=3, state="readonly").pack(side="left")
        ttk.Button(bar, text="Stop camera", command=self.stop_camera).pack(side="left", padx=12)
        ttk.Button(bar, text="Upload photo", command=self.upload).pack(side="left")

        body = ttk.Frame(root, padding=(10, 0, 10, 10))
        body.pack()
        self.view = tk.Canvas(body, width=VIEW_WIDTH, height=VIEW_HEIGHT,
                              bg="#222222", highlightthickness=0)
        self.view.pack(side="left")
        side = ttk.Frame(body, padding=(20, 0, 0, 0), width=280, height=VIEW_HEIGHT)
        side.pack(side="left")
        side.pack_propagate(False)
        ttk.Label(side, text="This sign is", font=("Arial", 18)).pack(pady=(10, 0))
        self.letter = ttk.Label(side, font=("Arial", 130, "bold"))
        self.letter.pack(expand=True)
        self.confidence = ttk.Label(side, font=("Arial", 18))
        self.confidence.pack()
        self.top3 = ttk.Label(side, font=("Arial", 16), justify="left")
        self.top3.pack(pady=(16, 10))
        self.clear("Start the camera\nor upload a photo")

    def clear(self, text=""):
        self.recent.clear()
        self.letter.config(text="-", font=("Arial", 130, "bold"))
        self.confidence.config(text="")
        self.top3.config(text=text)

    def show_picture(self, image):
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(picture, master=self.root)   # keep a reference
        self.view.delete("all")
        self.view.create_image(VIEW_WIDTH // 2, VIEW_HEIGHT // 2, image=self.photo)

    def show_no_hand(self):
        self.clear("Show one hand clearly")
        self.letter.config(text="No hand found", font=("Arial", 28, "bold"))

    def show_result(self, scores):
        best = np.argsort(scores)[::-1][:3]
        labels = self.recognizer.labels
        if scores[best[0]] >= MIN_CONFIDENCE:
            self.letter.config(text=labels[best[0]], font=("Arial", 130, "bold"))
        else:
            self.letter.config(text="Not sure", font=("Arial", 40, "bold"))
        self.confidence.config(text=f"Confidence: {scores[best[0]]:.0%}")
        self.top3.config(text="Top 3\n" + "\n".join(
            f"{place}.  {labels[i]}   {scores[i]:.0%}" for place, i in enumerate(best, 1)))

    # ----- camera -----

    def start_camera(self):
        self.stop_camera()
        number = int(self.camera_number.get())
        self.camera = cv2.VideoCapture(number)
        if not self.camera.isOpened():
            self.stop_camera()
            messagebox.showerror("Camera", f"Cannot open camera {number}.\n\nClose other apps "
                                 "that use it, allow camera access in the computer's "
                                 "settings, or choose another number.", parent=self.root)
            return
        self.next_frame()

    def next_frame(self):
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            messagebox.showerror("Camera", "The camera stopped sending pictures.",
                                 parent=self.root)
            return
        frame = shrink(frame, 640, 640)            # the same size as in capture.py
        x, y, side = green_box(frame)

        # Search only the box, NOT mirrored, just like the saved photos
        box = frame[y:y + side, x:x + side]
        points = find_hand(box, CAMERA_TRIES)
        if points is None:
            self.show_no_hand()
        else:
            self.recent.append(self.recognizer.scores(box, points))
            self.show_result(np.mean(self.recent, axis=0))
            draw(frame, points + (x, y), 2)

        # The person sees a mirrored picture, just like in capture.py
        screen = cv2.flip(frame, 1)
        left = frame.shape[1] - x - side
        cv2.rectangle(screen, (left, y), (left + side, y + side), (0, 200, 0), 2)
        self.show_picture(shrink(screen, VIEW_WIDTH, VIEW_HEIGHT))

        self.timer = self.root.after(30, self.next_frame)     # window stays responsive

    def stop_camera(self):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.camera:
            self.camera.release()
            self.camera = None
        self.view.delete("all")
        self.clear()

    # ----- photo -----

    def upload(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a photo of one hand sign",
            filetypes=[("Photos", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"), ("All files", "*")])
        if not path:
            return
        image = read_photo(path)
        if image is None:
            messagebox.showerror("Photo", "Cannot open this file. Use a JPG or PNG photo.",
                                 parent=self.root)
            return
        self.stop_camera()
        points = find_hand(image)
        picture = shrink(image, VIEW_WIDTH, VIEW_HEIGHT)
        if points is None:
            self.show_no_hand()
        else:
            self.show_result(self.recognizer.scores(image, points))
            draw(picture, points * picture.shape[1] / image.shape[1], 2)
        self.show_picture(picture)

    def close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        root.withdraw()
        messagebox.showerror("No trained model", "Train the CNN first:\n\npython train.py")
        return
    print("Loading the trained CNN...")
    App(root, Recognizer())
    root.mainloop()


if __name__ == "__main__":
    main()
