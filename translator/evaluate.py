import csv
import math
import random
from preprocess import clean, load_dictionary
from lm import train_lm, score, perplexity
from translate import (
    translate_word_by_word,
    translate_with_lm,
    translate,
    _lm_model,
    _french_corpus,
)


def load_test_sentences(path="data/test_sentences.csv"):
    """Load test sentences with reference translations. # LAB04"""
    test_pairs = []
    try:
        with open(path, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                test_pairs.append((row['english'].strip(), row['reference'].strip()))
    except FileNotFoundError:
        alt_path = path.replace("data/", "development/temporary_data/")
        if alt_path != path:
            return load_test_sentences(alt_path)
        raise
    return test_pairs


def word_accuracy(predicted, reference):
    """Compute word-level accuracy between predicted and reference French sentences. # LAB04"""
    pred_tokens = predicted.lower().split()
    ref_tokens = reference.lower().split()
    pred_tokens = predicted.lower().split()
    ref_tokens = reference.lower().split()

    if not ref_tokens:
        return 100.0 if not pred_tokens else 0.0

    # Count matching words at each position
    matches = sum(1 for p, r in zip(pred_tokens, ref_tokens) if p == r)
    # Accuracy = matches / max(len(pred), len(ref)) * 100
    max_len = max(len(pred_tokens), len(ref_tokens))
    return (matches / max_len) * 100 if max_len > 0 else 0.0


def evaluate_all():
    """Evaluate all 3 versions on test set and compute LM perplexity. # LAB04"""
    test_pairs = load_test_sentences()

    results = {
        'word_by_word': [],
        'with_lm': [],
        'with_lm_rules': [],
        'perplexity_k1': None,
        'perplexity_k01': None,
    }

    for english, reference in test_pairs:
        # Version 1: Word by word
        v1 = translate_word_by_word(english)
        acc1 = word_accuracy(v1, reference)
        results['word_by_word'].append((english, reference, v1, acc1))

        # Version 2: + LM
        v2 = translate_with_lm(english)
        acc2 = word_accuracy(v2, reference)
        results['with_lm'].append((english, reference, v2, acc2))

        # Version 3: + LM + Rules
        v3 = translate(english)
        acc3 = word_accuracy(v3, reference)
        results['with_lm_rules'].append((english, reference, v3, acc3))

    # Compute average accuracies
    avg_v1 = sum(r[3] for r in results['word_by_word']) / len(results['word_by_word'])
    avg_v2 = sum(r[3] for r in results['with_lm']) / len(results['with_lm'])
    avg_v3 = sum(r[3] for r in results['with_lm_rules']) / len(results['with_lm_rules'])

    results['avg_accuracy'] = {
        'word_by_word': avg_v1,
        'with_lm': avg_v2,
        'with_lm_rules': avg_v3,
    }

    # LM Perplexity on 10% held-out French corpus
    random.seed(42)
    corpus_copy = _french_corpus.copy()
    random.shuffle(corpus_copy)
    holdout_size = max(1, len(corpus_copy) // 10)
    holdout = corpus_copy[:holdout_size]

    # Train models with k=1 and k=0.1
    model_k1 = train_lm(_french_corpus, k=1.0)
    model_k01 = train_lm(_french_corpus, k=0.1)

    results['perplexity_k1'] = perplexity(holdout, model_k1)
    results['perplexity_k01'] = perplexity(holdout, model_k01)

    return results


def print_results_table(results):
    """Print formatted results table. # LAB04"""
    print("=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    # Per-sentence details
    print("\nPer-sentence breakdown:")
    print("-" * 80)
    print(f"{'English':<30} {'Reference':<30} {'V1 (WBW)':<25} {'V2 (+LM)':<25} {'V3 (+LM+Rules)':<25}")
    print("-" * 80)

    for i in range(len(results['word_by_word'])):
        eng, ref, v1, a1 = results['word_by_word'][i]
        _, _, v2, a2 = results['with_lm'][i]
        _, _, v3, a3 = results['with_lm_rules'][i]

        # Truncate long strings for display
        eng_disp = (eng[:27] + "...") if len(eng) > 30 else eng
        ref_disp = (ref[:27] + "...") if len(ref) > 30 else ref
        v1_disp = (v1[:22] + "...") if len(v1) > 25 else v1
        v2_disp = (v2[:22] + "...") if len(v2) > 25 else v2
        v3_disp = (v3[:22] + "...") if len(v3) > 25 else v3

        print(f"{eng_disp:<30} {ref_disp:<30} {v1_disp:<25} {v2_disp:<25} {v3_disp:<25}")

    # Summary
    print("-" * 80)
    print("\nAverage Word Accuracy:")
    print(f"  1. Word-by-word:        {results['avg_accuracy']['word_by_word']:.1f}%")
    print(f"  2. + Bigram LM:         {results['avg_accuracy']['with_lm']:.1f}%")
    print(f"  3. + LM + Reorder Rules: {results['avg_accuracy']['with_lm_rules']:.1f}%")

    print("\nLM Perplexity (10% held-out French corpus):")
    print(f"  k=1.0:   {results['perplexity_k1']:.2f}")
    print(f"  k=0.1:   {results['perplexity_k01']:.2f}")

    print("\n" + "=" * 80)
    print("HONEST LIMITS:")
    print("- Short simple sentences only (~250 word vocabulary)")
    print("- No gender/verb agreement beyond written rules")
    print("- Next step: statistical or neural translation model")
    print("=" * 80)


if __name__ == "__main__":
    results = evaluate_all()
    print_results_table(results)
