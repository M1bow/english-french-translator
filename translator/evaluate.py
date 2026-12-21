"""evaluate.py - Group 2 (Aya): results table for the 3 versions and LM perplexity.

Run from any folder:  python translator/evaluate.py
"""

import csv
import os
import random

from preprocess import DATA_DIR, load_corpus
from lm import perplexity, train_lm
from translate import translate, translate_with_lm, translate_word_by_word

VERSIONS = [("1. Word by word", translate_word_by_word),
            ("2. + bigram LM", translate_with_lm),
            ("3. + LM + rules", translate)]


def load_test_sentences(path=os.path.join(DATA_DIR, "test_sentences.csv")):
    """Read test_sentences.csv into (english, reference) pairs.  # LAB04"""
    with open(path, encoding="utf-8", newline="") as f:
        return [(row["english"].strip(), row["reference"].strip()) for row in csv.DictReader(f)]


def word_accuracy(predicted, reference):
    """Percent of positions where the predicted word equals the reference word.  # LAB04"""
    pred, ref = predicted.lower().split(), reference.lower().split()
    longest = max(len(pred), len(ref))
    if longest == 0:
        return 100.0
    return 100.0 * sum(p == r for p, r in zip(pred, ref)) / longest


NEW_TESTS = os.path.join(DATA_DIR, "test_sentences_new.csv")
V2_TESTS = os.path.join(DATA_DIR, "test_sentences_v2.csv")   # 40 sentences with the new words
DATASET_TESTS = os.path.join(DATA_DIR, "dataset_test.csv")    # 388 held-out pairs of the 50k dataset


def score_set(tests):
    """Outputs of the 3 versions and their average word accuracy on a test set.  # LAB04"""
    rows = [(english, reference, [fn(english) for _name, fn in VERSIONS])
            for english, reference in tests]
    accuracy = {name: sum(word_accuracy(r[2][i], r[1]) for r in rows) / len(rows)
                for i, (name, _fn) in enumerate(VERSIONS)}
    return rows, accuracy


def evaluate_all():
    """Accuracy on both test sets, and perplexity for k = 1 and k = 0.1.  # LAB04"""
    rows, accuracy = score_set(load_test_sentences())
    new_rows, new_accuracy = score_set(load_test_sentences(NEW_TESTS))
    v2_rows, v2_accuracy = score_set(load_test_sentences(V2_TESTS))
    ds_rows, ds_accuracy = score_set(load_test_sentences(DATASET_TESTS))
    # Perplexity on real outside French: the held-out dataset references, never seen by the LM.
    from translate import LM
    ds_ppl = perplexity([ref for _en, ref in load_test_sentences(DATASET_TESTS)], LM)

    # Perplexity: train on 90% of the corpus, test on the other 10% (never seen in training).
    corpus = load_corpus()
    random.Random(42).shuffle(corpus)
    cut = len(corpus) // 10
    held_out, train = corpus[:cut], corpus[cut:]
    ppl = {k: perplexity(held_out, train_lm(train, k=k)) for k in (1.0, 0.1)}
    return {"rows": rows, "accuracy": accuracy, "perplexity": ppl,
            "new_rows": new_rows, "new_accuracy": new_accuracy,
            "v2_rows": v2_rows, "v2_accuracy": v2_accuracy,
            "ds_rows": ds_rows, "ds_accuracy": ds_accuracy, "ds_perplexity": ds_ppl,
            "held_out": len(held_out), "train": len(train)}


def print_results_table(results):
    """Print the per-sentence outputs, the 3-row table and the perplexities.  # LAB04"""
    print("Per sentence (final version):")
    for english, reference, outputs in results["rows"]:
        mark = "ok " if outputs[2].lower() == reference.lower() else "   "
        print(f"  {mark}{english:<32} -> {outputs[2]:<32} (ref: {reference})")
    print("\nVersion            Word accuracy")
    for name, acc in results["accuracy"].items():
        print(f"{name:<18} {acc:6.1f} %")
    print(f"\nLM perplexity on {results['held_out']} held-out French lines "
          f"(trained on the other {results['train']}):")
    for k, value in results["perplexity"].items():
        print(f"  k = {k:<4} {value:7.2f}")
    wrong = [r for r in results["rows"] if r[2][2].lower() != r[1].lower()]
    print(f"\nExact matches: {len(results['rows']) - len(wrong)} of {len(results['rows'])}")

    new = results["new_rows"]
    new_wrong = [r for r in new if r[2][2].lower() != r[1].lower()]
    print(f"\nFresh test set: {len(new)} sentences written after the rules, never tuned on")
    for name, acc in results["new_accuracy"].items():
        print(f"{name:<18} {acc:6.1f} %")
    print(f"Exact matches: {len(new) - len(new_wrong)} of {len(new)}. Wrong ones:")
    for english, reference, outputs in new_wrong:
        print(f"  {english:<36} -> {outputs[2]:<38} (ref: {reference})")

    v2 = results["v2_rows"]
    v2_wrong = [r for r in v2 if r[2][2].lower() != r[1].lower()]
    print(f"\nNew-words test set: {len(v2)} sentences using the added words, written before any run")
    for name, acc in results["v2_accuracy"].items():
        print(f"{name:<18} {acc:6.1f} %")
    print(f"Exact matches: {len(v2) - len(v2_wrong)} of {len(v2)}. Wrong ones:")
    for english, reference, outputs in v2_wrong:
        print(f"  {english:<36} -> {outputs[2]:<38} (ref: {reference})")

    ds = results["ds_rows"]
    ds_wrong = [r for r in ds if r[2][2].lower() != r[1].lower()]
    print(f"\nDataset test set: {len(ds)} held-out pairs of the 50k English-French dataset "
          "(never seen by the LM, never used to tune)")
    for name, acc in results["ds_accuracy"].items():
        print(f"{name:<18} {acc:6.1f} %")
    print(f"Exact matches: {len(ds) - len(ds_wrong)} of {len(ds)}")
    print(f"LM perplexity on their French (k = 0.1, the translator's LM): {results['ds_perplexity']:.2f}")
    print("First 10 wrong ones:")
    for english, reference, outputs in ds_wrong[:10]:
        print(f"  {english:<36} -> {outputs[2]:<38} (ref: {reference})")


if __name__ == "__main__":
    print_results_table(evaluate_all())
