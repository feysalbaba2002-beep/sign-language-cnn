"""
Step 7d: test the current CNN on new people, without any training
Static Sign Language Alphabet Recognition System using CNN

Run this BEFORE crossval.py:  python test_new_people.py

model/sign_cnn.keras was trained on P01 to P05 and has never seen P06 and P07.
crossval.py replaces it with a CNN trained on everybody, and then this test is
no longer possible: the program checks model/trained_on.json and stops. Writes:
    results/new_people_results.txt           all the numbers for Chapter 4
    results/new_people_confusion_matrix.png  P06 and P07 together
"""

import json
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

import crossval
import train
from crossval import (NO_HAND, cached_hand_image, file_code, letter_table,
                      person_table, predict, save_confusion_matrix)
from train import LETTERS, MODEL_DIR, RESULTS_DIR, no_hand_report

NEW_PEOPLE = ["P06", "P07"]
FISTS = "EMNST"
MODEL_FILE = MODEL_DIR / "sign_cnn.keras"


def check_model():
    """The people the CNN was trained on. Stops if the test would not be fair."""
    if not MODEL_FILE.exists():
        sys.exit(f"STOP: {MODEL_FILE} is missing.")
    try:
        record = json.loads(crossval.TRAINED_ON.read_text())
        people, code = record["people"], record["model_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit(f"STOP: cannot read {crossval.TRAINED_ON}, so it is not known "
                 "who trained this model.")
    if code != file_code(MODEL_FILE):
        sys.exit(f"STOP: {MODEL_FILE.name} is not the model described in "
                 f"{crossval.TRAINED_ON.name}.\nIt was replaced (for example by train.py), so it "
                 "is not known if it was trained on the new people.")
    seen = [p for p in NEW_PEOPLE if p in people]
    if seen:
        sys.exit(f"STOP: this model was trained on {', '.join(seen)}, so it cannot be tested "
                 f"on them as new people.\nTrained on: {', '.join(people)}. "
                 "Put back the model of P01 to P05 and its trained_on.json first.")
    return people


def fist_table(truth, guess):
    """Recall and F1-score of the letters that look like a fist."""
    labels = [LETTERS.index(l) for l in FISTS]
    _, recall, f1, count = precision_recall_fscore_support(
        truth, guess, labels=labels, average=None, zero_division=0)
    lines = ["Letter   Recall  F1-score  Photos"]
    lines += [f"{l:<8}{r:>7.3f}{f:>10.3f}{n:>8}" for l, r, f, n in zip(FISTS, recall, f1, count)]
    lines.append(f"{'Average':<8}{recall.mean():>7.3f}{f1.mean():>10.3f}{count.sum():>8}")
    return lines


def main():
    trained_on = check_model()
    crossval.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Finding the hand in every photo (slow only the first time)...", flush=True)
    train.hand_image = cached_hand_image
    # All photos are read, so a new photo that is a copy of a training photo is left out
    photos, broken, copies = train.load_photos()
    photos = [p for p in photos if p["person"] in NEW_PEOPLE]
    missing = [n for n in NEW_PEOPLE if not any(p["person"] == n for p in photos)]
    if missing:
        sys.exit(f"STOP: no photos of {', '.join(missing)} in {train.RAW_DIR}")

    from tensorflow import keras
    model = keras.models.load_model(MODEL_FILE)
    guess = predict(model, photos)
    persons = np.array([p["person"] for p in photos])
    truth = np.array([p["label"] for p in photos])
    found = guess != NO_HAND

    table, _, _ = person_table(NEW_PEOPLE, persons, truth, guess)
    mistakes = Counter((LETTERS[t], LETTERS[g]) for t, g in zip(truth[found], guess[found])
                       if t != g)
    text = [f"Test on new people: {', '.join(NEW_PEOPLE)}",
            f"The CNN was trained only on {', '.join(trained_on)}. No training in this test.", "",
            f"Broken files skipped (all people): {len(broken)}",
            f"Copies skipped (all people): {len(copies)}",
            *[f"  - {line}" for line in broken + copies],
            *no_hand_report(photos), "",
            *table[:-1],            # without the standard deviation: only two people
            "", "Per letter, all photos (no hand = wrong):", *letter_table(truth, guess),
            "", "Per letter, only photos with a hand:", *letter_table(truth[found], guess[found]),
            "", "Fist letters, all photos (no hand = wrong):", *fist_table(truth, guess),
            "", "Fist letters, only photos with a hand:", *fist_table(truth[found], guess[found]),
            "", "Most common mistakes:",
            *[f"  {a} read as {b}: {n} times" for (a, b), n in mistakes.most_common(15)]]
    (RESULTS_DIR / "new_people_results.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    save_confusion_matrix(truth, guess, "new_people_confusion_matrix.png")
    print("\n" + "\n".join(text))
    print(f"\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
