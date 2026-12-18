"""
lm.py — French Bigram Language Model (LAB04)

Required interface:
    train_lm(sentences, k=1.0)
    score(word2, word1, model)
    sentence_log_probability(sentence, model)
    perplexity(sentences, model)

The model uses add-k (Laplace) smoothing:
    P(w2 | w1) = (C(w1, w2) + k) / (C(w1) + k * V)

`sentences` must be French sentences (strings). The returned model is a
plain dictionary so it is easy to inspect and use from other project files.
Only the Python standard library is required.
"""

from collections import Counter
import math
import re
import unicodedata


_START = "<s>"
_END = "</s>"
_UNK = "<unk>"
_TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*", flags=re.UNICODE)


def tokenize(sentence):
    """Lowercase and tokenize a French sentence, preserving accented letters."""
    if sentence is None:
        return []
    sentence = unicodedata.normalize("NFC", str(sentence)).lower()
    # Apostrophes are retained inside tokens (e.g. l'eau, aujourd'hui).
    return _TOKEN_RE.findall(sentence)


def train_lm(sentences, k=1.0):
    """
    Train a French bigram language model with add-k smoothing.

    Args:
        sentences: iterable of French sentence strings.
        k: positive smoothing constant (k=1 gives Laplace smoothing).

    Returns:
        A dictionary containing bigram/unigram counts and vocabulary metadata.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0 for add-k smoothing.")

    unigram_counts = Counter()
    sentence_count = 0
    bigram_counts = Counter()
    vocabulary = set()

    for sentence in sentences:
        sentence_count += 1
        words = tokenize(sentence)
        # Add sentence boundary tokens so the model learns sentence starts
        # and predicts an end-of-sentence token.
        sequence = [_START] + words + [_END]
        vocabulary.update(words)
        vocabulary.add(_END)
        unigram_counts.update(sequence[:-1])
        bigram_counts.update(zip(sequence[:-1], sequence[1:]))

    # Include <unk> so unseen words can be scored without zero probability.
    vocabulary.add(_UNK)
    vocab_size = len(vocabulary)

    return {
        "unigram_counts": unigram_counts,
        "bigram_counts": bigram_counts,
        "vocabulary": vocabulary,
        "vocab_size": vocab_size,
        "k": float(k),
        "total_sentences": sentence_count,
    }


def _normalise_word(word, model):
    """Map unseen words to <unk>; keep sentence-boundary tokens unchanged."""
    if word in (_START, _END, _UNK):
        return word
    word = unicodedata.normalize("NFC", str(word)).lower()
    return word if word in model["vocabulary"] else _UNK


def score(word2, word1, model):
    """
    Return the smoothed conditional probability P(word2 | word1).

    The argument order is intentionally score(word2, word1, model), matching
    the project interface.
    """
    w1 = _normalise_word(word1, model)
    w2 = _normalise_word(word2, model)
    count_bigram = model["bigram_counts"][(w1, w2)]
    count_context = model["unigram_counts"][w1]
    k = model["k"]
    vocab_size = model["vocab_size"]
    return (count_bigram + k) / (count_context + k * vocab_size)


def sentence_log_probability(sentence, model):
    """Return the natural-log probability of a French sentence."""
    words = tokenize(sentence)
    sequence = [_START] + words + [_END]
    log_probability = 0.0
    for word1, word2 in zip(sequence[:-1], sequence[1:]):
        probability = score(word2, word1, model)
        log_probability += math.log(probability)
    return log_probability


def perplexity(sentences, model):
    """
    Compute corpus perplexity over the supplied French sentences.

    The denominator is the number of predicted tokens, including </s> but
    excluding the initial <s>. Lower perplexity means better prediction.
    """
    total_log_probability = 0.0
    total_tokens = 0

    for sentence in sentences:
        words = tokenize(sentence)
        total_log_probability += sentence_log_probability(sentence, model)
        total_tokens += len(words) + 1  # include </s>

    if total_tokens == 0:
        return float("inf")

    return math.exp(-total_log_probability / total_tokens)


def _self_test():
    corpus = [
        "Le chat est noir.",
        "Le chien est petit.",
        "Le chat dort.",
    ]
    model = train_lm(corpus, k=1.0)

    assert model["bigram_counts"][("le", "chat")] == 2
    assert 0.0 < score("chat", "le", model) <= 1.0
    assert 0.0 < score("inconnu", "le", model) <= 1.0
    assert sentence_log_probability("Le chat est noir.", model) < 0
    assert perplexity(corpus, model) > 0
    # Add-k probabilities for a given context sum to one over the vocabulary.
    for context in ("<s>", "le", "chat"):
        total = sum(score(word, context, model) for word in model["vocabulary"])
        assert abs(total - 1.0) < 1e-9, (context, total)


if __name__ == "__main__":
    _self_test()
    print("lm.py self-tests passed.")