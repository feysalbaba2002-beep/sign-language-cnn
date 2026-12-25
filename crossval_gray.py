"""
Step 7c: the same cross-validation with skeleton + grayscale hand (4 channels)
Static Sign Language Alphabet Recognition System using CNN

Run crossval.py first, then:  python crossval_gray.py

Only the input image is different from crossval.py. The CNN blocks, the people,
the seed and the 40 epochs are the same. Nothing of the first version is
overwritten. Writes:
    results/crossval_gray_results.txt           both versions compared
    results/crossval_gray_confusion_matrix.png  all test people together
    model/sign_cnn_gray.keras                   final CNN, trained on all people
    cache/points/                               hand points, so each photo is searched once
"""

import hashlib
import re
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

import train
from crossval import (EPOCHS, HAND_CODE, NO_HAND, cross_validate, letter_table,
                      person_table, save_confusion_matrix, train_model)
from hand import find_hand
from hand_gray import skeleton_and_gray
from train import HERE, LETTERS, MODEL_DIR, RESULTS_DIR, SEED, no_hand_report

POINTS_DIR = HERE / "cache" / "points"
OLD_RESULTS = RESULTS_DIR / "crossval_results.txt"
FISTS = "EMNST"          # the letters this version should improve


def four_channel_image(image):
    """Photo in, 4-channel image out. None if there is no hand."""
    path = POINTS_DIR / (hashlib.md5(HAND_CODE + image.tobytes()).hexdigest() + ".npy")
    if path.exists() and path.stat().st_size:
        points = np.load(path)
    else:
        points = find_hand(image)
        points = np.zeros((0, 2)) if points is None else points    # empty = no hand
        np.save(path, points)
    return skeleton_and_gray(image, points) if len(points) else None


# ---------- Compare with the first version ----------

def read_old_results():
    """Accuracy per person and recall, F1 per letter from crossval_results.txt."""
    if not OLD_RESULTS.exists():
        sys.exit("Run crossval.py first: its results are needed for the comparison.")
    text = OLD_RESULTS.read_text(encoding="utf-8")
    people = {person: (int(right) / int(total), int(right2) / max(int(found), 1))
              for person, right, total, right2, found in re.findall(
                  r"^(P\d\d) .*?\((\d+) of (\d+)\).*?\((\d+) of (\d+)\)$", text, re.M)}
    # The first letter table is the one with all photos
    table = text.split("Per letter, all photos")[1].split("Per letter, only")[0]
    letters = {letter: (float(recall), float(f1)) for letter, recall, f1 in re.findall(
        r"^([A-Z]) +[\d.]+ +([\d.]+) +([\d.]+) +\d+$", table, re.M)}
    if not people or len(letters) != len(LETTERS):
        sys.exit(f"Cannot read {OLD_RESULTS.name}. Run crossval.py again.")
    return people, letters


def compare_people(old, people, persons, truth, guess):
    lines = ["          All photos (no hand = wrong)    Only photos with a hand",
             "Person    Skeleton   +Gray   Change       Skeleton   +Gray   Change"]
    rows = []
    for person in people:
        mine = persons == person
        right = (mine & (truth == guess)).sum()
        found = (mine & (guess != NO_HAND)).sum()
        rows.append((old[person][0], right / mine.sum(), old[person][1], right / max(found, 1)))
    rows = np.array(rows)

    def line(name, a, b, c, d):
        return (f"{name:<10}{a:>8.1%}{b:>8.1%}{100 * (b - a):>+9.1f}"
                f"{c:>15.1%}{d:>8.1%}{100 * (d - c):>+9.1f}")
    lines += [line(person, *row) for person, row in zip(people, rows)]
    lines += [line("Average", *rows.mean(axis=0)), line("Std dev", *rows.std(axis=0, ddof=1))]
    better = (rows[:, 1] > rows[:, 0]).sum()
    lines.append(f"Better on all photos for {better} of {len(people)} people")
    return lines


def compare_letters(old, truth, guess):
    _, recall, f1, _ = precision_recall_fscore_support(
        truth, guess, labels=range(len(LETTERS)), average=None, zero_division=0)
    rows = np.array([(old[l][0], r, old[l][1], f) for l, r, f in zip(LETTERS, recall, f1)])
    lines = ["          Recall                         F1-score",
             "Letter    Skeleton   +Gray   Change       Skeleton   +Gray   Change"]

    def line(name, a, b, c, d):
        return f"{name:<10}{a:>8.3f}{b:>8.3f}{b - a:>+9.3f}{c:>15.3f}{d:>8.3f}{d - c:>+9.3f}"
    lines += [line(l + (" *" if l in FISTS else ""), *row) for l, row in zip(LETTERS, rows)]
    fists = [LETTERS.index(l) for l in FISTS]
    lines += [line("Average", *rows.mean(axis=0)), line("Fists *", *rows[fists].mean(axis=0))]
    return lines


def main():
    old_people, old_letters = read_old_results()       # check this before the long training
    POINTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Finding the hand in every photo (slow only the first time)...", flush=True)
    train.hand_image = four_channel_image       # load_photos now makes 4-channel images
    photos, broken, copies = train.load_photos()
    people = sorted({p["person"] for p in photos})
    if people != sorted(old_people):
        sys.exit("The people are not the same as in crossval_results.txt. Run crossval.py again.")
    print("\n".join(no_hand_report(photos)))

    persons, truth, guess = cross_validate(photos, people)
    found = guess != NO_HAND
    table, average, deviation = person_table(people, persons, truth, guess)
    mistakes = Counter((LETTERS[t], LETTERS[g]) for t, g in zip(truth[found], guess[found])
                       if t != g)

    text = ["COMPARISON: skeleton only (crossval.py) and skeleton + grayscale hand",
            f"Same CNN blocks, same people, seed {SEED}, {EPOCHS} epochs. Only the input differs.",
            "", *compare_people(old_people, people, persons, truth, guess),
            "", "Per letter, all photos (no hand = wrong). * = fist letters:",
            *compare_letters(old_letters, truth, guess),
            "", "", "DETAILS of skeleton + grayscale hand", "",
            f"Broken files skipped: {len(broken)}", f"Copies skipped: {len(copies)}",
            *no_hand_report(photos), "", *table,
            "", "Per letter, all photos (no hand = wrong):", *letter_table(truth, guess),
            "", "Per letter, only photos with a hand:", *letter_table(truth[found], guess[found]),
            "", "Most common mistakes:",
            *[f"  {a} read as {b}: {n} times" for (a, b), n in mistakes.most_common(15)],
            "", "Final model (model/sign_cnn_gray.keras):",
            f"Trained on all {len(people)} people, so no person is left to test it.",
            "Its accuracy on a new person is ESTIMATED by the cross-validation above:",
            f"{average[0]:.1%} +/- {deviation[0]:.1%} on all photos."]
    # Save before the last training, so the results are safe if it is stopped
    (RESULTS_DIR / "crossval_gray_results.txt").write_text("\n".join(text) + "\n",
                                                           encoding="utf-8")
    save_confusion_matrix(truth, guess, "crossval_gray_confusion_matrix.png")

    print("\n===== Final model: training on all people =====", flush=True)
    train_model(photos).save(MODEL_DIR / "sign_cnn_gray.keras")
    print("\n" + "\n".join(text))
    print(f"\nFinal model saved in {MODEL_DIR}\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
