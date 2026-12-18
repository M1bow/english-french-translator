"""
evaluate.py — Compare translation/correction accuracy across 3 versions:
    1. word-by-word
    2. + LM (using lm.py bigram model)
    3. + LM + rules
"""

from lm import perplexity, score, tokenize, train_lm


def word_accuracy(predictions, references):
    """
    Compute word-level accuracy between predicted sentences and reference sentences.

    Each item in `predictions` and `references` is a string (French sentence).
    Comparison is done position-by-position on tokenized words up to max length
    so missing or extra words are penalized properly.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length.")

    correct = 0
    total = 0

    for pred, ref in zip(predictions, references):
        pred_tokens = tokenize(pred)
        ref_tokens = tokenize(ref)
        max_len = max(len(pred_tokens), len(ref_tokens))
        total += max_len
        for i in range(min(len(pred_tokens), len(ref_tokens))):
            if pred_tokens[i] == ref_tokens[i]:
                correct += 1

    acc = (correct / total) if total > 0 else 0.0
    return acc, correct, total



def translate_word_by_word(src_sentence, lexicon):
    """Version 1: simple word-by-word lookup (pick the first candidate)."""
    words = src_sentence.lower().split()
    out = []
    for w in words:
        candidates = lexicon.get(w, [w])
        out.append(candidates[0])
    return " ".join(out)


def translate_with_lm(src_sentence, lexicon, lm_model):
    """Version 2: pick the candidate maximizing P(w_i | w_{i-1}) from lm.py."""
    words = src_sentence.lower().split()
    out = []
    prev = "<s>"

    for w in words:
        candidates = lexicon.get(w, [w])
        best_word = max(candidates, key=lambda cand: score(cand, prev, lm_model))
        out.append(best_word)
        prev = best_word

    return " ".join(out)


def apply_rules(tokens):
    """Apply your French post-processing/grammar rules to a list of tokens."""
    # Example rule: elision for "le/la + vowel" -> "l'..."
    vowels = ("a", "e", "i", "o", "u", "y", "h", "é", "è", "ê", "à")
    fixed = []
    i = 0
    while i < len(tokens):
        w = tokens[i]
        if w in ("le", "la") and i + 1 < len(tokens) and tokens[i + 1].startswith(vowels):
            fixed.append("l'" + tokens[i + 1])
            i += 2
        else:
            fixed.append(w)
            i += 1
    return fixed


def translate_with_lm_and_rules(src_sentence, lexicon, lm_model):
    """Version 3: LM decoding followed by rule-based post-processing."""
    lm_sentence = translate_with_lm(src_sentence, lexicon, lm_model)
    tokens = tokenize(lm_sentence)
    return " ".join(apply_rules(tokens))



def evaluate_all(test_pairs, lexicon, lm_model):
    """
    Args:
        test_pairs: list of (source_sentence, reference_french_sentence)
        lexicon: dict mapping source word -> list of French candidate words
        lm_model: dict returned by lm.train_lm(train_sentences, k=...)
    """
    sources = [src for src, _ in test_pairs]
    references = [ref for _, ref in test_pairs]

    versions = [
        ("word-by-word", [translate_word_by_word(s, lexicon) for s in sources]),
        ("+ LM", [translate_with_lm(s, lexicon, lm_model) for s in sources]),
        ("+ LM + rules", [translate_with_lm_and_rules(s, lexicon, lm_model) for s in sources]),
    ]

    print(f"Test set size : {len(test_pairs)} sentences")
    print(f"LM Perplexity : {perplexity(references, lm_model):.2f}\n")
    print(f"{'Version':<18}{'Accuracy':>12}{'Correct / Total':>20}")
    print("-" * 50)

    results = {}
    for name, preds in versions:
        acc, correct, total = word_accuracy(preds, references)
        results[name] = {
            "accuracy": acc,
            "correct": correct,
            "total": total,
            "predictions": preds,
        }
        print(f"{name:<18}{acc * 100:>11.2f}%{f'{correct} / {total}':>20}")

    return results


if __name__ == "__main__":
    # Example dummy data — replace with your actual train/test data and lexicon
    train_french = [
        "le chat est noir",
        "le chien est petit",
        "le chat dort",
        "l'ami est grand",
    ]
    lm_model = train_lm(train_french, k=1.0)

    lexicon = {
        "the": ["le", "la"],
        "cat": ["chat"],
        "is": ["est"],
        "black": ["noir"],
        "friend": ["ami"],
        "tall": ["grand"],
    }

    test_pairs = [
        ("the cat is black", "le chat est noir"),
        ("the friend is tall", "l'ami est grand"),
    ]

    evaluate_all(test_pairs, lexicon, lm_model)