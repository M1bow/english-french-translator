# English to French translator

A small translator for short English sentences, built only from the course labs:
LAB02 preprocessing, LAB03 edit distance and regular expressions, LAB04 bigram
language model. It needs only Python 3.8+ and its standard library.

## Installation

### 1. Clone the Repository

```bash
git clone -b final-fixed https://github.com/M1bow/english-french-translator.git
cd english-french-translator
```

### 2. Create a Virtual Environment

```bash
python -m venv translator/.venv
```

Activate it on Windows (PowerShell):

```powershell
translator/.venv/Scripts/Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r translator/requirements.txt
```

### 4. Optional: Install Jupyter

To run the notebook demonstration:

```bash
python -m pip install notebook
```

---

## How to Run

### 1. Streamlit Web Interface

From the repository root:

```bash
python -m streamlit run translator/app.py
```

The application will open in your browser at:

`http://localhost:8501`

### 2. Command-Line Translator

**Run the evaluation:**

From the project folder (or any folder, using the right path):

```
python translator/evaluate.py      # results table: 3 versions + perplexity
python translator/translate.py     # a few sentences, every step shown
python translator/translate.py "I hate ducks"   # translate your own sentence
python translator/preprocess.py    # Group 1 self-checks on code and data
```

The demo is `translator/demo.ipynb`: open it in Jupyter or VS Code and choose
_Run All_. It is saved with its outputs, so it can also be read without running it.

## How it works

1. `clean()` lowercases, normalises Unicode, expands contractions and drops punctuation (LAB02).
2. `fix_spelling()` fixes clear typos only: 1 edit away from a dictionary word, and never a real
   English word (checked against `data/english_words.txt`), so "hate" is not turned into "have" (LAB03).
3. The dictionary gives every English word its French candidates, e.g. bank → banque, rive.
   Plurals are handled (ducks → canards), names stay as they are (Paris), and a word the
   dictionary does not know is shown as `[word?]` instead of being guessed.
4. Two English rules: "do not like" → "like not", and noun + noun compounds
   ("language processing" → "processing of the language").
5. The bigram LM (add-k, k = 0.1) scores the candidate sentences with beam search and keeps the most likely one (LAB04).
6. Nine regex rules fix the French: adjective after the noun, le/la/les, missing articles
   (je déteste les canards), plural verbs, adjective agreement (ma mère est heureuse),
   de le → du, ne ... pas, elision (le eau → l'eau), spaces (LAB03).
   Noun gender and number are learned from the corpus (the word before the noun: le, la, les, un, une ...).

## Results (`python translator/evaluate.py`)

| Version         | Word accuracy                      |
| --------------- | ---------------------------------- |
| 1. Word by word | 70.1 %                             |
| 2. + bigram LM  | 83.1 %                             |
| 3. + LM + rules | 100.0 % (25 of 25 sentences exact) |

On a **fresh test set** of 50 new sentences (`data/test_sentences_new.csv`), written after the rules and
never used to tune them: 58.4 % → 65.7 % → **90.8 %** (39 of 50 exact). This is the honest number.

LM perplexity on 261 held-out French lines (trained on the other 2,358): k = 1.0 → 144.69, k = 0.1 → 73.21.

## Files

| File                          | What it is                                                                                                                                       | Who                      |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------ |
| `preprocess.py`               | `clean()`, `fix_spelling()`, `min_edit_distance()`                                                                                               | Ahmed (Group 1)          |
| `preprocess.py`               | `load_dictionary()`, `load_corpus()`                                                                                                             | Omar (Group 1)           |
| `data/dictionary.csv`         | 1,087 English words, 1,539 rows (english,french,pos), every row POS-tagged                                                                       | Omar (Group 1), extended |
| `data/french_corpus.txt`      | 2,619 lowercase French sentences for the LM                                                                                                      | Omar (Group 1), extended |
| `data/english_words.txt`      | 10,000 common English words, so real words are not "corrected" ([source](https://github.com/first20hours/google-10000-english), educational use) |                          |
| `data/test_sentences.csv`     | 25 English/French test pairs, 4 of them noisy                                                                                                    | Ahmed (Group 1)          |
| `data/test_sentences_new.csv` | 50 fresh test pairs, never used to tune the rules                                                                                                | added                    |
| `lm.py`                       | `train_lm()`, `score()`, `perplexity()`                                                                                                          | Aya (Group 2)            |
| `translate.py`                | `translate()`, `translate_word_by_word()`, the rules                                                                                             | Mariam (Group 2)         |
| `evaluate.py`                 | Accuracy of the 3 versions and perplexity                                                                                                        | Aya (Group 2)            |
| `demo.ipynb`                  | The demo, top to bottom                                                                                                                          | Mariam (Group 2)         |
| `slides.pdf`                  | 8 slides                                                                                                                                         | All four                 |

## Honest limits

- Short, simple sentences in the present tense, about 1,100 English words. Other words show as `[word?]`.
- The rules were written after looking at the 25 test sentences, so 100 % is optimistic; 90.8 % on the fresh set is the fair score.
- Missing: "du pain" (partitive), "on Sunday" → _dimanche_, "-ing" forms ("is sleeping").
- No object pronouns ("I love you" → _j'aime vous_), no infinitives ("I want to eat"), no -ing or past tenses.
- A letter swap like "teh" costs 2 edits, so it is not fixed.
- Next step: a statistical or neural translation model trained on real parallel text.
