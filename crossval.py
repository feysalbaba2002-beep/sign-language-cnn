"""
Step 7b: leave-one-person-out cross-validation, then the final CNN for the app
Static Sign Language Alphabet Recognition System using CNN

Run:  python crossval.py

Trains on all people except one and tests on that person, once for every
person. Each time a new CNN is trained, with the settings of train.py.
After that, one final CNN is trained on all people for app.py. Writes:
    cache/skeletons/                                skeletons, so each photo is processed once
    results/crossval_7people_results.txt            all the numbers for Chapter 4
    results/crossval_7people_confusion_matrix.png   all test people together
    model/sign_cnn.keras, labels.json               the final CNN (replaces the old one)
    model/trained_on.json                           the people this CNN was trained on

The number in the names is the number of people in dataset/raw. The results of
the first 5 people (crossval_results.txt, crossval_confusion_matrix.png) are kept.
Run test_new_people.py BEFORE this file: afterwards the CNN knows all the people.
"""

import hashlib
import json
import sys
from collections import Counter

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import hand
import train
from train import (BATCH_SIZE, HERE, LETTERS, MODEL_DIR, PHOTOS_PER_EPOCH,
                   RESULTS_DIR, SEED, build_model, no_hand_report, plt,
                   to_arrays, with_hand)

CACHE_DIR = HERE / "cache" / "skeletons"
OLD_CACHE_DIR = HERE / "dataset" / "skeletons"      # skeletons of P01 to P05: only read
TRAINED_ON = MODEL_DIR / "trained_on.json"
EPOCHS = 40        # fixed before any test: the maximum in train.py. No early stopping
NO_HAND = -1       # the "guess" for a photo without a hand: always wrong


# ---------- Skeletons, saved on disk ----------

# Part of every file name: if hand.py changes, the skeletons are made again
HAND_CODE = (HERE / "hand.py").read_bytes()


def cached_hand_image(image):
    """Same as hand_image, but each photo is processed only once."""
    name = hashlib.md5(HAND_CODE + image.tobytes()).hexdigest() + ".png"
    path = CACHE_DIR / name
    for file in (path, OLD_CACHE_DIR / name):
        if file.exists() and file.stat().st_size:
            saved = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
            if saved is not None:
                return saved if saved.any() else None
    result = hand.hand_image(image)
    # A black picture means: no hand found
    picture = np.zeros((hand.IMAGE_SIZE, hand.IMAGE_SIZE, 3), np.uint8) if result is None else result
    cv2.imencode(".png", picture)[1].tofile(path)
    return result


# ---------- Training ----------

def train_model(photos):
    """A new CNN, trained for a fixed number of epochs on these photos only."""
    import tensorflow as tf
    from tensorflow import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)         # the same start every time

    x, y = to_arrays(with_hand(photos))
    data = (tf.data.Dataset.from_tensor_slices((x, y))
            .shuffle(len(x), seed=SEED).repeat(max(1, PHOTOS_PER_EPOCH // len(x)))
            .batch(BATCH_SIZE).prefetch(2))
    model = build_model(keras, x.shape[-1])
    # As in train.py, but it follows the TRAINING loss: the test person is never used
    slower = keras.callbacks.ReduceLROnPlateau("loss", factor=0.5, patience=4, min_lr=1e-5)
    model.fit(data, epochs=EPOCHS, verbose=2, callbacks=[slower])
    return model


def predict(model, photos):
    """One guess per photo, NO_HAND where there is no skeleton."""
    guess = np.full(len(photos), NO_HAND)
    found = np.array([p["image"] is not None for p in photos])
    if found.any():
        images, _ = to_arrays(with_hand(photos))
        guess[found] = model.predict(images, verbose=0).argmax(axis=1)
    return guess


def cross_validate(photos, people):
    """Every person is the test person once. Returns person, truth and guess per photo."""
    persons, truth, guess = [], [], []
    for person in people:
        print(f"\n===== Test person {person}: training on the others =====", flush=True)
        test = [p for p in photos if p["person"] == person]
        model = train_model([p for p in photos if p["person"] != person])
        persons += [person] * len(test)
        truth += [p["label"] for p in test]
        guess += predict(model, test).tolist()
    return np.array(persons), np.array(truth), np.array(guess)


# ---------- Who trained the saved CNN ----------

def file_code(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_trained_on(model_file, people):
    """The .keras file does not say who trained it, so write it next to it."""
    TRAINED_ON.write_text(json.dumps(
        {"people": list(people), "model_sha256": file_code(model_file)}, indent=2) + "\n")


# ---------- Results ----------

def person_table(people, persons, truth, guess):
    """Accuracy per person, then average and standard deviation over the people."""
    lines = ["Person   All photos (no hand = wrong)   Only photos with a hand"]
    scores = []
    for person in people:
        mine = persons == person
        found = mine & (guess != NO_HAND)
        right = (mine & (truth == guess)).sum()
        scores.append((right / mine.sum(), right / max(found.sum(), 1)))
        lines.append(f"{person:<9}{scores[-1][0]:>6.1%}  ({right} of {mine.sum()})".ljust(40)
                     + f"{scores[-1][1]:>6.1%}  ({right} of {found.sum()})")
    average, deviation = np.mean(scores, axis=0), np.std(scores, axis=0, ddof=1)
    lines.append(f"{'Average':<9}{average[0]:>6.1%}".ljust(40) + f"{average[1]:>6.1%}")
    lines.append(f"{'Std dev':<9}{deviation[0]:>6.1%}".ljust(40) + f"{deviation[1]:>6.1%}")
    return lines, average, deviation


def letter_table(truth, guess):
    """Precision, recall and F1-score of every letter."""
    precision, recall, f1, count = precision_recall_fscore_support(
        truth, guess, labels=range(len(LETTERS)), average=None, zero_division=0)
    lines = ["Letter  Precision  Recall  F1-score  Photos"]
    lines += [f"{l:<8}{p:>9.3f}{r:>8.3f}{f:>10.3f}{n:>8}"
              for l, p, r, f, n in zip(LETTERS, precision, recall, f1, count)]
    lines.append(f"{'Average':<8}{precision.mean():>9.3f}{recall.mean():>8.3f}"
                 f"{f1.mean():>10.3f}{count.sum():>8}")
    return lines


def save_confusion_matrix(truth, guess, name="crossval_confusion_matrix.png"):
    """All test people together. The last column counts photos without a hand."""
    names = LETTERS + ["no hand"]
    columns = np.where(guess == NO_HAND, len(LETTERS), guess)
    matrix = confusion_matrix(truth, columns, labels=range(len(names)))[:-1]
    figure, axis = plt.subplots(figsize=(11, 10))
    axis.imshow(matrix, cmap="Blues")
    for row, column in np.argwhere(matrix):
        value = matrix[row, column]
        axis.text(column, row, value, ha="center", va="center", fontsize=8,
                  color="white" if value > matrix.max() / 2 else "black")
    axis.set_xticks(range(len(names)), names)
    axis.get_xticklabels()[-1].set_rotation(90)
    axis.set_yticks(range(len(LETTERS)), LETTERS)
    axis.set(xlabel="Predicted letter", ylabel="Actual letter")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / name, dpi=200)
    plt.close(figure)


def main():
    for folder in (CACHE_DIR, MODEL_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("Finding the hand in every photo (slow only the first time)...", flush=True)
    train.hand_image = cached_hand_image        # load_photos now uses the saved skeletons
    photos, broken, copies = train.load_photos()
    people = sorted({p["person"] for p in photos})
    if len(people) < 3:
        sys.exit("Photos of at least 3 people are needed.")
    name = f"crossval_{len(people)}people"      # the 5-person files have no number: kept
    print("\n".join(no_hand_report(photos)))

    persons, truth, guess = cross_validate(photos, people)
    table, average, deviation = person_table(people, persons, truth, guess)
    found = guess != NO_HAND
    mistakes = Counter((LETTERS[t], LETTERS[g]) for t, g in zip(truth[found], guess[found])
                       if t != g)
    text = [f"Leave-one-person-out cross-validation with {len(people)} people",
            f"Each person was tested by a CNN trained only on the other {len(people) - 1}.",
            f"Fixed training: {EPOCHS} epochs, seed {SEED}, no early stopping.",
            "Note: the hand search settings in hand.py were chosen with photos of P01.", "",
            f"Broken files skipped: {len(broken)}", f"Copies skipped: {len(copies)}"]
    text += [f"  - {line}" for line in broken + copies]
    text += no_hand_report(photos) + [""] + table
    text += ["", "Per letter, all photos (no hand = wrong):"] + letter_table(truth, guess)
    text += ["", "Per letter, only photos with a hand:"] + letter_table(truth[found], guess[found])
    text += ["", "Most common mistakes:"]
    text += [f"  {a} read as {b}: {n} times" for (a, b), n in mistakes.most_common(15)]
    text += ["", "Final model (model/sign_cnn.keras, used by app.py):",
             f"Trained on all {len(people)} people, so no person is left to test it.",
             "Its accuracy on a new person is ESTIMATED by the cross-validation above:",
             f"{average[0]:.1%} +/- {deviation[0]:.1%} on all photos (average +/- standard deviation)."]
    # Save before the last training, so the results are safe if it is stopped
    (RESULTS_DIR / f"{name}_results.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    save_confusion_matrix(truth, guess, f"{name}_confusion_matrix.png")

    print("\n===== Final model: training on all people =====", flush=True)
    model = train_model(photos)
    model.save(MODEL_DIR / "sign_cnn.keras")
    save_trained_on(MODEL_DIR / "sign_cnn.keras", people)
    (MODEL_DIR / "labels.json").write_text(json.dumps(LETTERS))
    print("\n" + "\n".join(text))
    print(f"\nFinal model saved in {MODEL_DIR}\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
