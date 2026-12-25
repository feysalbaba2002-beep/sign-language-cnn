"""
Steps 5, 6 and 7: clean the photos, split them, train the CNN and test it
Static Sign Language Alphabet Recognition System using CNN

Run:  python train.py

Reads the photos in dataset/raw, finds the hand in each one and draws it as a
skeleton (see hand.py). The CNN learns from the skeletons, not from the photos,
so it cannot learn the background. Writes:
    model/sign_cnn.keras       the trained CNN (used by app.py)
    model/labels.json          the letters, in the order the CNN uses
    results/...                numbers and figures for Chapter 4

The photos are split by PERSON, not by photo, so the test shows how well the
CNN works on people it has never seen.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)

from hand import IMAGE_SIZE, hand_image      # the same preparation as in app.py

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "dataset" / "raw"
MODEL_DIR = HERE / "model"
RESULTS_DIR = HERE / "results"

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
BATCH_SIZE = 16
MAX_EPOCHS = 40
PATIENCE = 10            # stop early after 10 epochs without improvement
PHOTOS_PER_EPOCH = 1000  # with few photos, each one is shown several times
LEARNING_RATE = 0.001
SEED = 42


# ---------- Step 5: load, clean and split ----------

def load_photos():
    """Read all photos and draw the skeletons. Reports broken files and copies.

    A photo without a hand is kept with "image": None, so it can be counted.
    """
    photos, broken, copies, seen = [], [], [], {}
    for letter in LETTERS:
        for path in sorted((RAW_DIR / letter).glob("*.jpg")):
            match = re.fullmatch(rf"(P\d{{2}})_{letter}_(\d{{2}})", path.stem)
            if not match:
                broken.append(f"{path.name} (wrong name or wrong folder)")
                continue
            data = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                broken.append(f"{path.name} (cannot open)")
                continue
            code = hashlib.md5(data).hexdigest()
            if code in seen:
                copies.append(f"{path.name} is a copy of {seen[code]}")
                continue
            seen[code] = path.name
            photos.append({
                "image": hand_image(image),
                "path": path,
                "label": LETTERS.index(letter),
                "person": match[1],
                "number": int(match[2]),
            })
    return photos, broken, copies


def split_people(people):
    """7 / 1 / 2 people when there are 10. Returns train, validation, test."""
    if len(people) < 4:
        return people[:-1], [], people[-1:]        # trial run only
    tests = max(1, round(len(people) * 0.2))
    return people[:-tests - 1], [people[-tests - 1]], people[-tests:]


def split_photos(photos):
    people = sorted({p["person"] for p in photos})
    if len(people) < 2:
        sys.exit("Photos of at least 2 people are needed.")
    train_people, val_people, test_people = split_people(people)
    test = [p for p in photos if p["person"] in test_people]
    if val_people:
        train = [p for p in photos if p["person"] in train_people]
        val = [p for p in photos if p["person"] in val_people]
        note = "Split by person"
    else:
        # Too few people: photos 9 and 10 of the training people check the training
        train = [p for p in photos if p["person"] in train_people and p["number"] <= 8]
        val = [p for p in photos if p["person"] in train_people and p["number"] > 8]
        val_people = [f"photos 09-10 of {', '.join(train_people)}"]
        note = "TRIAL RUN: too few people. Do not use these numbers in the thesis"
    return (train, val, test), (train_people, val_people, test_people), note


def with_hand(photos):
    return [p for p in photos if p["image"] is not None]


def no_hand_report(photos):
    """How many photos had no hand, per person and per letter."""
    lost = [p for p in photos if p["image"] is None]
    lines = [f"Photos with no hand found: {len(lost)} of {len(photos)}"]
    for person in sorted({p["person"] for p in photos}):
        total = sum(p["person"] == person for p in photos)
        labels = [p["label"] for p in lost if p["person"] == person]
        letters = ", ".join(f"{l} {labels.count(i)}" for i, l in enumerate(LETTERS)
                            if i in labels)
        lines.append(f"  {person}: {len(labels)} of {total}" + (f" ({letters})" if letters else ""))
    return lines


def save_samples(photos):
    """One training photo of each letter next to its skeleton."""
    figure, axes = plt.subplots(6, 10, figsize=(15, 10))
    for axis in axes.flat:
        axis.axis("off")
    for i, letter in enumerate(LETTERS):
        same = [p for p in photos if p["label"] == i]
        if not same:
            continue
        # Prefer a photo with a hand
        photo = (with_hand(same) or same)[0]
        left, right = axes.flat[2 * i], axes.flat[2 * i + 1]
        original = cv2.imdecode(np.fromfile(photo["path"], np.uint8), cv2.IMREAD_COLOR)
        left.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        left.set_title(letter)
        if photo["image"] is None:
            right.set_title("no hand")
        else:
            right.imshow(cv2.cvtColor(photo["image"], cv2.COLOR_BGR2RGB))
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "skeleton_samples.png", dpi=120)
    plt.close(figure)


def to_arrays(photos):
    return (np.stack([p["image"] for p in photos]).astype("float32"),
            np.array([p["label"] for p in photos]))


# ---------- Step 6: the CNN ----------

def build_model(keras, channels=3):
    layers = keras.layers
    # Augmentation works only during training. No flip: it can change a sign.
    augmentation = keras.Sequential([
        layers.RandomRotation(0.04, fill_mode="nearest"),
        layers.RandomTranslation(0.15, 0.15, fill_mode="nearest"),
        layers.RandomZoom((-0.35, 0.15), fill_mode="nearest"),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.3),
    ], name="augmentation")

    model = keras.Sequential(name="sign_cnn")
    model.add(keras.Input((IMAGE_SIZE, IMAGE_SIZE, channels)))
    model.add(augmentation)
    model.add(layers.Rescaling(1 / 255, name="normalization"))
    for block, filters in enumerate((32, 64, 128, 128), start=1):
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False,
                                name=f"conv{block}"))
        model.add(layers.BatchNormalization(name=f"batchnorm{block}"))
        model.add(layers.Activation("relu", name=f"relu{block}"))
        model.add(layers.MaxPooling2D(name=f"pool{block}"))
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dropout(0.2, name="dropout1"))
    model.add(layers.Dense(128, activation="relu", name="fully_connected"))
    model.add(layers.Dropout(0.2, name="dropout2"))
    model.add(layers.Dense(len(LETTERS), activation="softmax", name="output"))
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# ---------- Step 7: results for Chapter 4 ----------

def save_training_graph(history):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, key, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        epochs = range(1, len(history[key]) + 1)
        axis.plot(epochs, history[key], label="Training")
        axis.plot(epochs, history[f"val_{key}"], label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=title)
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "training_graph.png", dpi=200)
    plt.close(figure)


def save_confusion_matrix(truth, guess):
    matrix = confusion_matrix(truth, guess, labels=range(len(LETTERS)))
    figure, axis = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(matrix, display_labels=LETTERS).plot(
        ax=axis, cmap="Blues", colorbar=False)
    axis.set(xlabel="Predicted letter", ylabel="Actual letter")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close(figure)

    mistakes = [(matrix[a, p], LETTERS[a], LETTERS[p])
                for a in range(len(LETTERS)) for p in range(len(LETTERS))
                if a != p and matrix[a, p]]
    return sorted(mistakes, key=lambda m: -m[0])


def main():
    print("Finding the hand in every photo...")
    photos, broken, copies = load_photos()
    if not photos:
        sys.exit(f"No photos found in {RAW_DIR}")
    missing = [l for i, l in enumerate(LETTERS) if not any(p["label"] == i for p in photos)]
    if missing:
        sys.exit(f"No photos for: {' '.join(missing)}")

    # Split first, then leave out the photos without a hand
    all_groups, people, note = split_photos(photos)
    train, val, test = (with_hand(group) for group in all_groups)
    if not train or not val or not test:
        sys.exit("One of the three groups is empty. Check the photos.")

    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    used = len(train) + len(val) + len(test)
    lines = [note, "", f"Photos used: {used}",
             f"Broken files skipped: {len(broken)}", f"Copies skipped: {len(copies)}"]
    lines += [f"  - {text}" for text in broken + copies]
    for name, group, who in zip(("Training", "Validation", "Test"), (train, val, test), people):
        lines.append(f"{name}: {len(group)} photos "
                     f"({100 * len(group) / used:.0f}%) - {', '.join(who)}")
    lines += [""] + no_hand_report(photos)
    untrained = [l for i, l in enumerate(LETTERS) if not any(p["label"] == i for p in train)]
    if untrained:
        lines.append(f"Letters with no training skeleton: {' '.join(untrained)}")
    print("\n" + "\n".join(lines) + "\n")
    (RESULTS_DIR / "dataset_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_samples(all_groups[0])

    print("Starting TensorFlow...")
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)

    x_train, y_train = to_arrays(train)
    x_val, y_val = to_arrays(val)
    x_test, y_test = to_arrays(test)
    repeats = max(1, PHOTOS_PER_EPOCH // len(x_train))
    train_data = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                  .shuffle(len(x_train), seed=SEED).repeat(repeats)
                  .batch(BATCH_SIZE).prefetch(2))

    model = build_model(keras)
    with open(RESULTS_DIR / "model_summary.txt", "w", encoding="utf-8") as file:
        model.summary(print_fn=lambda text, **_: file.write(text + "\n"))

    history = model.fit(
        train_data, validation_data=(x_val, y_val), epochs=MAX_EPOCHS, verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE,
                                          restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=4,
                                              min_lr=1e-5),
        ]).history

    model.save(MODEL_DIR / "sign_cnn.keras")
    (MODEL_DIR / "labels.json").write_text(json.dumps(LETTERS))
    save_training_graph(history)

    guess = model.predict(x_test, verbose=0).argmax(axis=1)
    accuracy = accuracy_score(y_test, guess)
    correct, all_test = (y_test == guess).sum(), len(all_groups[2])
    report = classification_report(y_test, guess, labels=range(len(LETTERS)),
                                   target_names=LETTERS, digits=3, zero_division=0)
    mistakes = save_confusion_matrix(y_test, guess)

    text = [note, "", f"Test accuracy, photos with a hand: {accuracy:.1%} ({correct} of {len(y_test)})",
            f"Test accuracy, all photos (no hand = wrong): "
            f"{correct / all_test:.1%} ({correct} of {all_test})",
            f"Epochs trained: {len(history['loss'])}", "", "Photos with a hand only:", report, "Most common mistakes:"]
    text += [f"  {actual} read as {wrong}: {count} times" for count, actual, wrong in mistakes[:10]]
    (RESULTS_DIR / "test_results.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text))
    print(f"\nModel saved in {MODEL_DIR}\nFigures and numbers saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
