"""preprocess.py - Group 1, Ahmed. Cleaning and spelling fix for the English -> French translator.

Contract (team plan, page 1):
    clean(text) -> list[str]            clean("The Red car!") returns ["the", "red", "car"]
    fix_spelling(word, vocab) -> str    nearest dictionary word by edit distance (LAB03)

vocab can be any container of English words, e.g. the dict from Omar's
load_dictionary("data/dictionary.csv"). Standard library only.
Run `python preprocess.py` to see the demo and run the self-checks.
"""

import re
import unicodedata

# Decision log for slide 4 (LAB02):
#   NFC Unicode .......... "cafe\u0301" and "café" become the same string
#   lowercase ............ dictionary and French corpus are lowercase
#   contractions ......... "don't" -> "do not", so "not" stays and can be translated
#   punctuation .......... split off and dropped; numbers are kept
#   no stop-word removal . "the", "a", "not" all need a French word
#   no stemming .......... "cats" must stay plural
#   spelling fix ......... only for words not in the dictionary, edit distance <= 2
#                          (<= 1 for words of 4 letters or fewer, so "café" is not turned into "cat")

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "can't": "cannot", "won't": "will not",
    "i'm": "i am", "you're": "you are", "he's": "he is", "she's": "she is", "it's": "it is",
    "we're": "we are", "they're": "they are", "i've": "i have", "i'll": "i will", "let's": "let us",
}

_APOSTROPHES = re.compile(r"[\u2018\u2019\u02bc`\u00b4]")
_TOKEN = re.compile(r"\w+(?:'\w+)?|[^\w\s]", flags=re.UNICODE)


def clean(text):
    """Normalise an English sentence and return its lowercase word tokens.  # LAB02"""
    if not text:
        return []
    text = unicodedata.normalize("NFC", str(text))
    text = _APOSTROPHES.sub("'", text).lower()
    tokens = []
    for tok in _TOKEN.findall(text):          # regex tokenizer splits punctuation off
        tok = CONTRACTIONS.get(tok, tok)
        for piece in tok.replace("'", " ").split():
            if any(ch.isalnum() for ch in piece):   # drop punctuation, emoji, symbols
                tokens.append(piece)
    return tokens


def min_edit_distance(source, target):
    """Unit-cost minimum edit distance (insert, delete, substitute).  # LAB03"""
    n, m = len(source), len(target)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if source[i - 1] == target[j - 1] else 1
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + sub_cost)
    return D[n][m]


def fix_spelling(word, vocab, max_distance=2):
    """Return the nearest vocab word within the edit limit, else the word unchanged.  # LAB03"""
    if word in vocab or word.isdigit() or len(word) < 3:
        return word
    limit = min(max_distance, 1) if len(word) <= 4 else max_distance
    best, best_key = word, None
    for candidate in vocab:
        if abs(len(candidate) - len(word)) > limit:
            continue
        d = min_edit_distance(word, candidate)
        key = (d, abs(len(candidate) - len(word)), candidate)   # same answer on every run
        if d <= limit and (best_key is None or key < best_key):
            best, best_key = candidate, key
    return best


def preprocess(text, vocab):
    """Convenience: clean() then fix_spelling() on every token.  # LAB02 + LAB03"""
    return [fix_spelling(tok, vocab) for tok in clean(text)]


def _self_test():
    """Checks that the contract examples hold.  # LAB02 + LAB03"""
    assert clean("The Red car!") == ["the", "red", "car"]
    assert clean("I don't like the RED car!!") == ["i", "do", "not", "like", "the", "red", "car"]
    assert clean("I don\u2019t like milk.") == ["i", "do", "not", "like", "milk"]
    assert clean("  the DOG is   small!!! ") == ["the", "dog", "is", "small"]
    assert clean("cafe\u0301") == clean("café") == ["café"]
    assert clean("I have 3 cats.") == ["i", "have", "3", "cats"]
    assert clean("") == [] and clean(None) == []
    assert min_edit_distance("cat", "coat") == 1 and min_edit_distance("kitten", "sitting") == 3
    vocab = {"house": [], "she": [], "reads": [], "a": [], "book": [], "milk": [], "cat": [],
             "the": [], "i": [], "do": [], "not": [], "like": [], "received": []}
    assert fix_spelling("hous", vocab) == "house"
    assert fix_spelling("recieved", vocab) == "received"
    assert fix_spelling("café", vocab) == "café"
    assert fix_spelling("xylophone", vocab) == "xylophone"
    assert fix_spelling("teh", vocab) == "teh"   # known limit: a letter swap costs 2 edits
    assert preprocess("She reeds a bok.", vocab) == ["she", "reads", "a", "book"]


if __name__ == "__main__":
    demo_vocab = {"house", "she", "reads", "a", "book", "i", "do", "not", "like", "the", "milk"}
    print(clean("I don't like the RED car!!"))
    print("fix_spelling('hous') ->", fix_spelling("hous", demo_vocab))
    print(preprocess("She reeds a bok.", demo_vocab))
    _self_test()
    print("All preprocess checks passed.")
