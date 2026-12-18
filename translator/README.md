# English to French translator

A small rule-based translator for short English sentences, built only from the
course labs (LAB02 preprocessing, LAB03 edit distance, LAB04 bigram language
model) and the Python standard library plus nltk.

## How to run

From inside the `translator/` folder:

```
python evaluate.py
```

To check Group 1's code and data on their own:

```
python preprocess.py
```

## How it works

1. `clean()` lowercases, normalises Unicode, expands contractions and drops punctuation (LAB02).
2. `fix_spelling()` fixes words that are not in the dictionary, up to 2 edits (LAB03).
3. `load_dictionary()` gives every English word its French candidates, e.g. bank -> banque, rive.
4. The bigram language model trained on `data/french_corpus.txt` picks the best candidate (LAB04).
5. Reorder rules move French adjectives after the noun (the red car -> la voiture rouge).

## Files

| File | What it is | Who |
|---|---|---|
| `preprocess.py` | `clean()`, `fix_spelling()`, `min_edit_distance()` | Ahmed (Group 1) |
| `preprocess.py` | `load_dictionary()`, `load_corpus()` | Omar (Group 1) |
| `data/dictionary.csv` | 323 English words, 466 rows (english,french,pos), every row POS-tagged | Omar (Group 1) |
| `data/french_corpus.txt` | 728 lowercase French sentences for the LM | Omar (Group 1) |
| `data/test_sentences.csv` | 25 English/French test pairs, 4 of them noisy | Ahmed (Group 1) |
| `lm.py`, `translate.py`, `evaluate.py`, `demo.ipynb` | Language model, translation, evaluation, demo | Aya and Mariam (Group 2) |
| `slides.pdf` | Presentation | All four |
| `README.md` | This file | Group 1 |

## Team

- Group 1, data and cleaning: Ahmed, Omar
- Group 2, engine and evaluation: Aya, Mariam

## Limits

Short sentences only, about 320 known words, no French elision or agreement
beyond the reorder rules, and a swapped letter ("teh") costs 2 edits so it is
not fixed. A real next step would be a statistical or neural model.
