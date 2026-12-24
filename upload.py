"""
Step 4 (upload version): add phone photos to the dataset
Static Sign Language Alphabet Recognition System using CNN

1. Type the person's code (P01, P02, ...). Never use real names.
2. Click a letter.
3. Click "Upload photos" and choose that person's photos of that letter.

Photos are saved as dataset/raw/A/P01_A_01.jpg, the same as capture.py.
Each photo is cut to the square in its middle and made smaller. Hidden phone
details, such as the GPS location, are not kept. The original is not changed.
"""

import io
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PHOTOS_PER_LETTER = 10
PHOTO_SIZE = 400
THUMB_SIZE = 130
DATA_DIR = Path(__file__).resolve().parent / "dataset" / "raw"


def photo_path(person, letter, number):
    return DATA_DIR / letter / f"{person}_{letter}_{number:02d}.jpg"


def saved_numbers(person, letter):
    return [n for n in range(1, PHOTOS_PER_LETTER + 1)
            if photo_path(person, letter, n).exists()]


def prepare(source):
    """Turn the photo upright, cut the middle square, shrink it, return JPG bytes."""
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    image = ImageOps.fit(image, (PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.LANCZOS)
    clean = Image.new("RGB", image.size)      # new picture = no hidden details
    clean.paste(image)
    output = io.BytesIO()
    clean.save(output, "JPEG", quality=95)
    return output.getvalue()


def find_same(data):
    """Return an already saved photo that is exactly the same, or None."""
    for path in DATA_DIR.glob("*/*.jpg"):
        if path.stat().st_size == len(data) and path.read_bytes() == data:
            return path
    return None


def add_photos(person, letter, sources):
    """Save the photos. Returns (how many were saved, list of problems)."""
    saved, problems = 0, []
    for source in sources:
        name = Path(source).name
        used = saved_numbers(person, letter)
        free = [n for n in range(1, PHOTOS_PER_LETTER + 1) if n not in used]
        if not free:
            problems.append(f"{name}: {letter} already has {PHOTOS_PER_LETTER} photos")
            continue
        try:
            data = prepare(source)
        except Exception:
            problems.append(f"{name}: cannot open this file (use JPG or PNG)")
            continue
        same = find_same(data)
        if same:
            problems.append(f"{name}: already saved as {same.name}")
            continue
        path = photo_path(person, letter, free[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        saved += 1
    return saved, problems


class App:
    def __init__(self, root):
        self.root = root
        self.letter = "A"
        self.thumbs = []
        root.title("Sign photo upload")

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Person code:").pack(side="left")
        self.code = tk.StringVar(value="P01")
        self.code.trace_add("write", lambda *_: self.refresh())
        ttk.Entry(top, textvariable=self.code, width=6).pack(side="left", padx=6)
        self.total = ttk.Label(top)
        self.total.pack(side="left", padx=12)

        grid = ttk.Frame(root, padding=(10, 0))
        grid.pack()
        self.buttons = {}
        for i, letter in enumerate(LETTERS):
            button = ttk.Button(grid, width=8, command=lambda l=letter: self.choose(l))
            button.grid(row=i // 9, column=i % 9, padx=2, pady=2)
            self.buttons[letter] = button

        bar = ttk.Frame(root, padding=10)
        bar.pack(fill="x")
        self.title = ttk.Label(bar, font=("Arial", 16, "bold"))
        self.title.pack(side="left")
        self.upload_button = ttk.Button(bar, command=self.upload)
        self.upload_button.pack(side="left", padx=14)
        ttk.Label(bar, text="Click a photo below to delete it").pack(side="left")

        self.area = ttk.Frame(root, padding=10, width=740, height=300)
        self.area.pack()
        self.area.grid_propagate(False)
        self.refresh()

    def person(self):
        code = self.code.get().strip().upper()
        return code if re.fullmatch(r"P\d{2}", code) else None

    def choose(self, letter):
        self.letter = letter
        self.refresh()

    def refresh(self):
        person = self.person()
        for child in self.area.winfo_children():
            child.destroy()
        self.thumbs = []

        total = 0
        for letter, button in self.buttons.items():
            count = len(saved_numbers(person, letter)) if person else 0
            total += count
            mark = " \u2713" if count == PHOTOS_PER_LETTER else ""
            button.config(text=f"{letter}  {count}/{PHOTOS_PER_LETTER}{mark}")

        self.upload_button.config(text=f"Upload photos of {self.letter}",
                                  state="normal" if person else "disabled")
        self.title.config(text=f"Letter {self.letter}")
        if not person:
            self.total.config(text="Type P and two numbers, for example P01")
            return
        self.total.config(text=f"{person}: {total} of {len(LETTERS) * PHOTOS_PER_LETTER} photos")

        for i, number in enumerate(saved_numbers(person, self.letter)):
            path = photo_path(person, self.letter, number)
            try:
                with Image.open(path) as image:
                    thumb = ImageTk.PhotoImage(
                        image.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE)), master=self.root)
            except OSError:
                thumb = ImageTk.PhotoImage(
                    Image.new("RGB", (THUMB_SIZE, THUMB_SIZE), "red"), master=self.root)
            self.thumbs.append(thumb)
            label = tk.Label(self.area, image=thumb, cursor="hand2")
            label.grid(row=i // 5, column=i % 5, padx=4, pady=4)
            label.bind("<Button-1>", lambda _event, p=path: self.delete(p))

    def upload(self):
        person, letter = self.person(), self.letter
        files = filedialog.askopenfilenames(
            parent=self.root, title=f"Choose {person}'s photos of letter {letter}",
            filetypes=[("Photos", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"),
                       ("All files", "*")])
        if not files:
            return
        saved, problems = add_photos(person, letter, files)
        self.refresh()
        if problems:
            shown = "\n".join(problems[:10])
            if len(problems) > 10:
                shown += f"\n... and {len(problems) - 10} more"
            messagebox.showwarning("Some photos were skipped",
                                   f"Saved {saved}.\n\nSkipped:\n{shown}", parent=self.root)

    def delete(self, path):
        if messagebox.askyesno("Delete photo", f"Delete {path.name}?", parent=self.root):
            path.unlink(missing_ok=True)
            self.refresh()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
