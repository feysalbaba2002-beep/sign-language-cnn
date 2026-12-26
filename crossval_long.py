"""
Step 7e: the same cross-validation with a longer training
Static Sign Language Alphabet Recognition System using CNN

Run crossval.py first, then:  python crossval_long.py

The 7-person training was too short: the loss was still falling at epoch 40.
Only the training is different here, with settings fixed before seeing any result:
    100 epochs, the learning rate falls from 0.001 to almost 0 (cosine decay)
    augmentation for centred skeletons: same small rotation, shift and zoom of 5%,
    no brightness and contrast
The CNN layers, the input, the split by person and the seed are the same.
Nothing of the other versions is overwritten. Writes:
    results/crossval_7people_long_results.txt           both versions compared
    results/crossval_7people_long_confusion_matrix.png  all test people together
    model/sign_cnn_long.keras                           final CNN, trained on all people
"""

import sys
from collections import Counter

import crossval
import crossval_gray
import train
from crossval import (NO_HAND, cached_hand_image, letter_table, person_table,
                      save_confusion_matrix)
from train import (BATCH_SIZE, LEARNING_RATE, LETTERS, MODEL_DIR, PHOTOS_PER_EPOCH,
                   RESULTS_DIR, SEED, build_model, no_hand_report, to_arrays, with_hand)

EPOCHS = 100
ROTATION = 0.04          # as in train.py
SHIFT = ZOOM = 0.05      # the skeleton is already centred and has a fixed size

NAME = "crossval_7people_long"
OLD_RESULTS = RESULTS_DIR / "crossval_7people_results.txt"
MODEL_FILE = MODEL_DIR / "sign_cnn_long.keras"
training_accuracy = []   # of the last epoch, one number for each trained CNN


# ---------- Training ----------

def build_long_model(keras, channels, steps):
    """The CNN of train.py with another augmentation and learning rate."""
    layers = keras.layers
    augmentation = keras.Sequential([
        layers.RandomRotation(ROTATION, fill_mode="nearest"),
        layers.RandomTranslation(SHIFT, SHIFT, fill_mode="nearest"),
        layers.RandomZoom((-ZOOM, ZOOM), fill_mode="nearest"),
    ], name="augmentation")
    old = build_model(keras, channels)
    if old.layers[0].name != "augmentation":
        sys.exit("The first layer in train.py is not the augmentation any more.")
    model = keras.Sequential([keras.Input(old.input_shape[1:]), augmentation, *old.layers[1:]],
                             name="sign_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(
            keras.optimizers.schedules.CosineDecay(LEARNING_RATE, decay_steps=steps)),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_long_model(photos):
    """As train_model in crossval.py. The test person is never used."""
    import tensorflow as tf
    from tensorflow import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    x, y = to_arrays(with_hand(photos))
    data = (tf.data.Dataset.from_tensor_slices((x, y))
            .shuffle(len(x), seed=SEED).repeat(max(1, PHOTOS_PER_EPOCH // len(x)))
            .batch(BATCH_SIZE).prefetch(2))
    model = build_long_model(keras, x.shape[-1], steps=EPOCHS * int(data.cardinality()))
    history = model.fit(data, epochs=EPOCHS, verbose=2).history
    training_accuracy.append(history["accuracy"][-1])
    return model


def main():
    # Check the old results before the long training
    if not OLD_RESULTS.exists():
        sys.exit(f"{OLD_RESULTS} is missing: it is needed for the comparison.")
    crossval_gray.OLD_RESULTS = OLD_RESULTS
    old_people, old_letters = crossval_gray.read_old_results()
    crossval.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("Finding the hand in every photo (slow only the first time)...", flush=True)
    train.hand_image = cached_hand_image
    photos, broken, copies = train.load_photos()
    people = sorted({p["person"] for p in photos})
    if people != sorted(old_people):
        sys.exit(f"The people are not the same as in {OLD_RESULTS.name}.")

    crossval.train_model = train_long_model      # cross_validate now uses the long training
    persons, truth, guess = crossval.cross_validate(photos, people)
    found = guess != NO_HAND
    table, average, deviation = person_table(people, persons, truth, guess)
    mistakes = Counter((LETTERS[t], LETTERS[g]) for t, g in zip(truth[found], guess[found])
                       if t != g)

    # The tables of crossval_gray.py, with other titles
    by_person = crossval_gray.compare_people(old_people, people, persons, truth, guess)[2:]
    by_letter = crossval_gray.compare_letters(old_letters, truth, guess)[2:]
    comparison = [
        "COMPARISON: 40 epochs (crossval.py) and long training (crossval_long.py)",
        "Same CNN layers, input, people and seed. Only the training differs.", "",
        "          All photos (no hand = wrong)    Only photos with a hand",
        "Person   40 epochs    Long   Change      40 epochs    Long   Change",
        *by_person, "", "Per letter, all photos (no hand = wrong). * = fist letters:",
        "          Recall                         F1-score",
        "Letter   40 epochs    Long   Change      40 epochs    Long   Change",
        *by_letter]
    text = [*comparison, "", "", "DETAILS of the long training", "",
            f"{EPOCHS} epochs, seed {SEED}, no early stopping, settings fixed before any result.",
            f"Learning rate: cosine decay from {LEARNING_RATE} to 0.",
            f"Augmentation: rotation {ROTATION:.0%} of a full turn, shift {SHIFT:.0%}, "
            f"zoom {ZOOM:.0%}. No brightness or contrast.",
            "Training accuracy at the last epoch, per test person: "
            + ", ".join(f"{p} {a:.1%}" for p, a in zip(people, training_accuracy)), "",
            f"Broken files skipped: {len(broken)}", f"Copies skipped: {len(copies)}",
            *no_hand_report(photos), "", *table,
            "", "Per letter, all photos (no hand = wrong):", *letter_table(truth, guess),
            "", "Per letter, only photos with a hand:", *letter_table(truth[found], guess[found]),
            "", "Most common mistakes:",
            *[f"  {a} read as {b}: {n} times" for (a, b), n in mistakes.most_common(15)],
            "", f"Final model (model/{MODEL_FILE.name}, not used by app.py):",
            f"Trained on all {len(people)} people, so no person is left to test it.",
            "Its accuracy on a new person is ESTIMATED by the cross-validation above:",
            f"{average[0]:.1%} +/- {deviation[0]:.1%} on all photos (average +/- standard deviation)."]
    # Save before the last training, so the results are safe if it is stopped
    (RESULTS_DIR / f"{NAME}_results.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    save_confusion_matrix(truth, guess, f"{NAME}_confusion_matrix.png")

    print("\n===== Final model: training on all people =====", flush=True)
    train_long_model(photos).save(MODEL_FILE)
    print("\n" + "\n".join(comparison))
    print(f"\nFinal model saved in {MODEL_FILE}\nAll results saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
