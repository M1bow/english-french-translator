"""preprocess.py - Group 1 (Ahmed: clean, fix_spelling; Omar: load_dictionary).

Contract (team plan, page 1):
    clean(text) -> list[str]            clean("The Red car!") returns ["the", "red", "car"]
    load_dictionary(path) -> dict       {"bank": [("banque", "noun"), ("rive", "noun")], ...}
    fix_spelling(word, vocab) -> str    nearest dictionary word by edit distance (LAB03)

vocab can be any container of English words, e.g. the dict from load_dictionary().
Standard library only. Run `python preprocess.py` to see the demo, run the
self-checks and check the files in data/.
"""

import csv
import os
import re
import unicodedata

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Every row of dictionary.csv must use one of these tags (no blank or "unknown").
POS_TAGS = {"noun", "verb", "adj", "adv", "det", "pron", "prep", "conj", "num"}

# Decision log for slide 4 (LAB02):
#   NFC Unicode .......... "cafe\u0301" and "café" become the same string
#   lowercase ............ dictionary and French corpus are lowercase
#   contractions ......... "don't" -> "do not", so "not" stays and can be translated
#   punctuation .......... split off and dropped; numbers are kept
#   no stop-word removal . "the", "a", "not" all need a French word
#   no stemming .......... "cats" must stay plural
#   spelling fix ......... only for words not in the dictionary, edit distance <= 2,
#                          ties go to the longer word ("bok" -> "book", not "boy")
#                          (<= 1 for words of 4 letters or fewer, so "café" is not turned into "cat")

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "can't": "cannot", "won't": "will not",
    "i'm": "i am", "you're": "you are", "he's": "he is", "she's": "she is", "it's": "it is",
    "we're": "we are", "they're": "they are", "i've": "i have", "i'll": "i will", "let's": "let us",
    "that's": "that is", "what's": "what is", "there's": "there is", "here's": "here is",
    "where's": "where is", "who's": "who is", "haven't": "have not", "hasn't": "has not",
    "couldn't": "could not", "wouldn't": "would not", "shouldn't": "should not",
    "you've": "you have", "we've": "we have", "they've": "they have",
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


def load_dictionary(path=os.path.join(DATA_DIR, "dictionary.csv")):
    """Read dictionary.csv (english,french,pos) into {english: [(french, pos), ...]}.  # LAB02"""
    dictionary = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            english = row["english"].strip().lower()
            pair = (row["french"].strip().lower(), row["pos"].strip().lower())
            if pair[1] not in POS_TAGS:
                raise ValueError(f"dictionary.csv: {english!r} -> {pair[0]!r} has POS {pair[1]!r}")
            if english and pair not in dictionary.setdefault(english, []):
                dictionary[english].append(pair)
    return dictionary

def load_corpus(path=os.path.join(DATA_DIR, "french_corpus.txt")):
    """Read french_corpus.txt into a list of token lists, one per sentence.  # LAB04"""
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]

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


def load_english_words(path=os.path.join(DATA_DIR, "english_words.txt")):
    """About 9,900 common English words (Google 10,000 list, cleaned), one per line.  # LAB03"""
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def fix_spelling(word, vocab, max_distance=2, known_words=()):
    """Return the nearest vocab word within the edit limit, else the word unchanged.  # LAB03

    A real English word (in known_words) is never "corrected", even when it is not in
    vocab: "hate" must not become "have" just because the dictionary lacks "hate".
    """
    if word in vocab or word in known_words or word.isdigit() or len(word) < 3:
        return word
    limit = min(max_distance, 1) if len(word) <= 4 else max_distance
    best, best_key = word, None
    for candidate in vocab:
        if abs(len(candidate) - len(word)) > limit:
            continue
        d = min_edit_distance(word, candidate)
        # ties: prefer the longer word (a missing letter is the most common typo), then a-z
        key = (d, -len(candidate), candidate)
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
    assert fix_spelling("bok", {"book": [], "boy": []}) == "book"
    assert fix_spelling("hate", {"have": []}) == "have"                 # without a word list...
    assert fix_spelling("hate", {"have": []}, known_words={"hate"}) == "hate"   # ...and with one
    english = load_english_words()
    assert "hate" in english and "reeds" not in english and "bok" not in english


def _check_data():
    """Checks the three data files against the team contract.  # LAB02 + LAB03"""
    with open(os.path.join(DATA_DIR, "dictionary.csv"), encoding="utf-8") as f:
        assert f.readline().strip() == "english,french,pos"
    d = load_dictionary()
    assert len(d) >= 250, len(d)
    assert d["bank"] == [("banque", "noun"), ("rive", "noun")]
    with open(os.path.join(DATA_DIR, "dictionary.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(r["english"].strip() and r["french"].strip() for r in rows), "blank field"
    bad_pos = [r for r in rows if r["pos"].strip().lower() not in POS_TAGS]
    assert not bad_pos, bad_pos                               # no unknown or missing POS
    for english, pairs in d.items():
        assert clean(english) == [english], english          # every key is one clean token
        for french, pos in pairs:
            assert french == french.lower() and " " not in french, french
    corpus = load_corpus()
    assert len(corpus) >= 300, len(corpus)
    for sent in corpus:
        for tok in sent:
            assert tok == tok.lower() and all(ch.isalpha() or ch in "'-" for ch in tok), tok
    with open(os.path.join(DATA_DIR, "test_sentences.csv"), encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["english", "reference"]
        tests = list(reader)
    missing = sorted({w for t in tests for w in preprocess(t["english"], d) if w not in d})
    assert not missing, missing                               # every test word is translatable
    corpus_words = {tok for sent in corpus for tok in sent}
    french = {fr for pairs in d.values() for fr, _ in pairs}
    # every French candidate must appear in the corpus so the LM can score it;
    # "ai" is the one exception, because French always writes it as "j'ai"
    unseen = french - corpus_words - {"ai"}
    assert not unseen, sorted(unseen)
    print(f"dictionary: {len(d)} English words, {len(rows)} rows, every row has a POS tag "
          f"({', '.join(sorted(POS_TAGS))})")
    print(f"corpus: {len(corpus)} sentences, {len(corpus_words)} distinct words, "
          f"{len(french & corpus_words)}/{len(french)} dictionary French words seen in it")
    print(f"test set: {len(tests)} pairs, every word covered by the dictionary")

if __name__ == "__main__":
    vocab = load_dictionary()
    print(clean("I don't like the RED car!!"))
    print("fix_spelling('hous') ->", fix_spelling("hous", vocab))
    print(preprocess("She reeds a bok.", vocab))
    print("bank ->", vocab["bank"])
    _self_test()
    _check_data()
    print("All preprocess checks passed.")
