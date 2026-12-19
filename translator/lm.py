"""lm.py - Group 2 (Aya): French bigram language model with add-k smoothing.

Contract (team plan):
    train_lm(sentences, k)              bigram counts with add-k smoothing
    score(word2, word1, model)          P(word2 | word1)
    perplexity(sentences, model)        perplexity on held-out sentences

A sentence can be a string ("le chat noir") or a token list (["le", "chat", "noir"]).
Standard library only.
"""

import math
import re
from collections import Counter, defaultdict

START, END = "<s>", "</s>"


def tokens_of(sentence):
    """Lowercase tokens; undo elision so "j'aime" counts as "je aime".  # LAB04"""
    if not isinstance(sentence, str):
        sentence = " ".join(str(t) for t in sentence)
    # The translator builds "je aime", "le eau" first and puts the apostrophe back
    # at the very end (rule 5), so the LM must see the same un-elided words.
    sentence = re.sub(r"\b([jnld])'", r"\1e ", sentence.lower())
    return sentence.split()


def train_lm(sentences, k=1.0):
    """Count unigrams and bigrams of French sentences, with add-k smoothing.  # LAB04"""
    bigram_counts = defaultdict(Counter)
    unigram_counts = Counter()
    vocab = {END}
    for sentence in sentences:
        padded = [START] + tokens_of(sentence) + [END]
        vocab.update(padded[1:])
        for w1, w2 in zip(padded, padded[1:]):
            bigram_counts[w1][w2] += 1
            unigram_counts[w1] += 1
    return {"bigram_counts": bigram_counts, "unigram_counts": unigram_counts,
            "vocab": vocab, "k": k}


def score(word2, word1, model):
    """P(word2 | word1) = (C(word1 word2) + k) / (C(word1) + k*V).  # LAB04"""
    k, V = model["k"], len(model["vocab"])
    c12 = model["bigram_counts"].get(word1, {}).get(word2, 0)
    c1 = model["unigram_counts"].get(word1, 0)
    return (c12 + k) / (c1 + k * V)


def sentence_log_probability(sentence, model):
    """log P(sentence) as a sum of bigram log probabilities.  # LAB04"""
    padded = [START] + tokens_of(sentence) + [END]
    return sum(math.log(score(w2, w1, model)) for w1, w2 in zip(padded, padded[1:]))


def perplexity(sentences, model):
    """exp(-average log probability per bigram) over held-out sentences.  # LAB04"""
    total_log_prob, total_tokens = 0.0, 0
    for sentence in sentences:
        total_log_prob += sentence_log_probability(sentence, model)
        total_tokens += len(tokens_of(sentence)) + 1      # +1 for </s>
    return math.exp(-total_log_prob / total_tokens) if total_tokens else float("inf")


if __name__ == "__main__":
    toy = train_lm(["le chat noir", "la voiture rouge", "la rive de la rivière"], k=1.0)
    print("P(chat | le) =", round(score("chat", "le", toy), 3))
    print("P(chat | la) =", round(score("chat", "la", toy), 3))
    print("perplexity =", round(perplexity(["le chat rouge"], toy), 2))
