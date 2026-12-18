import math
from collections import Counter, defaultdict
from nltk.tokenize import word_tokenize

def train_lm(sentences, k=1.0):
    """Train a French bigram language model with add-k smoothing. # LAB04"""
    bigram_counts = defaultdict(Counter)
    unigram_counts = Counter()
    vocab = set()

    for sentence in sentences:
        if isinstance(sentence, str):
            tokens = word_tokenize(sentence.lower())
        else:
            tokens = [str(t).lower() for t in sentence]

        padded = ['<s>'] + tokens + ['</s>']
        for i in range(len(padded) - 1):
            w1 = padded[i]
            w2 = padded[i+1]
            bigram_counts[w1][w2] += 1
            unigram_counts[w1] += 1
            vocab.add(w1)
            vocab.add(w2)

    return {
        'bigram_counts': bigram_counts,
        'unigram_counts': unigram_counts,
        'vocab': vocab,
        'k': k
    }

def score(word2, word1, model):
    """Compute the bigram probability P(word2 | word1) with add-k smoothing. # LAB04"""
    bigram_counts = model['bigram_counts']
    unigram_counts = model['unigram_counts']
    vocab = model['vocab']
    k = model['k']
    V = len(vocab)

    c_w1_w2 = bigram_counts.get(word1, {}).get(word2, 0)
    c_w1 = unigram_counts.get(word1, 0)

    probability = (c_w1_w2 + k) / (c_w1 + k * V)
    return probability

def sentence_log_probability(sentence, model):
    """Compute the log probability of a sentence under the bigram LM. # LAB04"""
    if isinstance(sentence, str):
        tokens = word_tokenize(sentence.lower())
    else:
        tokens = [str(t).lower() for t in sentence]

    padded = ['<s>'] + tokens + ['</s>']
    log_prob = 0.0
    for i in range(len(padded) - 1):
        w1 = padded[i]
        w2 = padded[i+1]
        p = score(w2, w1, model)
        log_prob += math.log(p) if p > 0 else float('-inf')
    return log_prob

def perplexity(sentences, model):
    """Compute perplexity of the language model on a corpus of sentences. # LAB04"""
    total_log_prob = 0.0
    total_tokens = 0

    for sentence in sentences:
        if isinstance(sentence, str):
            tokens = word_tokenize(sentence.lower())
        else:
            tokens = [str(t).lower() for t in sentence]

        padded = ['<s>'] + tokens + ['</s>']
        for i in range(len(padded) - 1):
            w1 = padded[i]
            w2 = padded[i+1]
            p = score(w2, w1, model)
            if p > 0:
                total_log_prob += math.log(p)
            else:
                total_log_prob += math.log(1e-10)
            total_tokens += 1

    if total_tokens == 0:
        return float('inf')

    cross_entropy = -total_log_prob / total_tokens
    return math.exp(cross_entropy)
