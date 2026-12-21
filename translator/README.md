# English to French translator (With Dataset - V3)

> **This is version 3**, on the `with-dataset-v3` branch (folder `english-french-translator-v3`).
> It uses a 50,000-row English–French dataset: its French trains the language model, a phrase table
> and two small rules were added, and 388 held-out pairs give an outside test: **91.4 %** (v2: 62.0 %).
> **Earlier versions are untouched**: version 1 on `final-fixed-v1`, version 2 on `bigger-dictionary-v2`.
> See [What changed in version 3](#what-changed-in-version-3) and [version 2](#what-changed-in-version-2).

A small translator for short English sentences, built only from the course labs:
LAB02 preprocessing, LAB03 edit distance and regular expressions, LAB04 bigram
language model. It needs only Python 3.8+ and its standard library.

```
python3 translator/translate.py "I hate ducks"
...
4. + rules:          Je déteste les canards
```

## Versions

| Version | Branch | Folder on the Mac | What it adds |
|---|---|---|---|
| **Final Fixed - V1** | [`final-fixed-v1`](https://github.com/M1bow/english-french-translator/tree/final-fixed-v1) | `english-french-translator-final` | The finished course project: 1,087-word dictionary, bigram LM, rules, tests, web apps |
| **Bigger Dictionary - V2** | [`bigger-dictionary-v2`](https://github.com/M1bow/english-french-translator/tree/bigger-dictionary-v2) | `english-french-translator-v2` | 1,308 more English words (2,395 in total) and 3,263 more corpus lines |
| **With Dataset - V3** | [`with-dataset-v3`](https://github.com/M1bow/english-french-translator/tree/with-dataset-v3) | `english-french-translator-v3` | The 50k English–French dataset, phrase table, infinitives, -ing forms, team footer |

You are reading **With Dataset - V3**.

## Run it on a Mac (step by step)

### 1. Check that Python 3 is there

Open **Terminal** (Cmd + Space, type *Terminal*, press Return) and type:

```bash
python3 --version
```

Any version from 3.8 up works (tested on 3.9.6, the one macOS ships, and on 3.13 and 3.14).
If macOS asks to install the *Command Line Developer Tools*, click **Install** and wait, then run
the command again. You can also install Python from <https://www.python.org/downloads/macos/>
or with Homebrew (`brew install python`).

On a Mac, always type `python3`, not `python`.

### 2. Go to the project folder

```bash
cd "/Users/ahmedtayel/Projects/NLP /english-french-translator-v3"
```

Keep the quotes: the folder name `NLP ` ends with a space. If the project is somewhere else,
`cd` to the folder that contains `translator/`. Tip: type `cd ` and drag the folder from
Finder into the Terminal window.

To get a fresh copy from GitHub instead:

```bash
git clone -b with-dataset-v3 https://github.com/M1bow/english-french-translator.git
```

```bash
cd english-french-translator
```

### 3. Nothing to install (except for two optional extras)

The code uses only Python's standard library (`re`, `csv`, `math`, `collections`, `unicodedata`).
There is no `pip install` step for the scripts. You need Streamlit only for the Streamlit
interface (`python3 -m pip install streamlit`) and Jupyter only for the notebook (step 5).

### 4. Run every part of the project

Run all commands from the project folder. Each one takes less than a second.

| Command | What it shows |
|---|---|
| `python3 translator/tests.py` | Runs every check in the project. Ends with `All tests passed.` |
| `python3 translator/preprocess.py` | Group 1: cleaning, spelling fix, dictionary, and checks on the data files |
| `python3 translator/lm.py` | Group 2: the bigram LM on a toy corpus |
| `python3 translator/translate.py` | Five example sentences, every step shown |
| `python3 translator/translate.py "your sentence"` | Translates your own sentence, every step shown |
| `python3 translator/evaluate.py` | The results table: 3 versions, both test sets, perplexity |
| `python3 translator/simple_app.py` | Simple web interface, nothing to install (see below) |
| `python3 -m streamlit run translator/app.py` | Streamlit web interface (needs `pip install streamlit`, see below) |

**Web interface 1: simple, nothing to install:**

```bash
python3 translator/simple_app.py
```

Terminal prints `Translator running at http://localhost:8000` and your browser opens the page.
Type a sentence (or click an example) and press **Translate**: you see the French sentence and
every step (clean + spelling, POS tags, word by word, the LM's choices, the rules).
**Show results** shows the same accuracy and perplexity table as `evaluate.py`.
Press **Ctrl + C** in Terminal to stop it. If the browser does not open, go to <http://localhost:8000> yourself.
It uses only the standard library (`http.server`), so there is still nothing to install.

**Web interface 2: Streamlit (Mariam's app, nicer design):**

```bash
python3 -m pip install streamlit
```

```bash
python3 -m streamlit run translator/app.py
```

`python3 translator/app.py` also works: it restarts itself through Streamlit.
It opens at <http://localhost:8501>. Type a sentence and press **Translate**; **Info** shows the
pipeline details. Press **Ctrl + C** in Terminal to stop it. (If Streamlit asks for an email the
first time, just press Return.)

**Start with the tests:**

```bash
python3 translator/tests.py
```

Expected output:

```
ok  test_preprocess
ok  test_lm
ok  test_translations
ok  test_evaluation
All tests passed.
```

**Translate a sentence** (put it in quotes):

```bash
python3 translator/translate.py "I don't like the mlk."
```

Expected output, one line per step of the pipeline:

```
I don't like the mlk.
1. Clean + spelling: ['i', 'do', 'not', 'like', 'the', 'milk']
   POS tags:         ['i/pron', 'do/verb', 'not/adv', 'like/verb', 'the/det', 'milk/noun']
2. Word by word:     je fais pas aime le lait
   LM, 'like': P(w|je)*P(pas|w) -> aime 0.000020, aimons 0.000001, aiment 0.000001 -> aime
   LM, 'the': P(w|pas)*P(lait|w) -> le 0.000554, la 0.000012, les 0.000000 -> le
3. + LM:             je aime pas le lait
4. + rules:          Je n'aime pas le lait
```

Step 1 fixed the typo *mlk → milk* and expanded *don't*. Step 2 is the word-by-word baseline.
The `LM` lines show why the language model picked each word. Step 4 is the final translation.

More sentences worth showing:

```bash
python3 translator/translate.py "I sit on the bank of the river" "I go to the bank."
```

```bash
python3 translator/translate.py "The children eat delicious bananas" "my mother is happy"
```

**Check the data:**

```bash
python3 translator/preprocess.py
```

ends with:

```
dictionary: 2397 English words, 3277 rows, every row has a POS tag (adj, adv, conj, det, noun, num, prep, pron, verb)
corpus: 5888 sentences, 4043 distinct words, 2906/2907 dictionary French words seen in it
test set: 25 pairs, every word covered by the dictionary
All preprocess checks passed.
```

**See the results:**

```bash
python3 translator/evaluate.py
```

prints every test sentence with its translation (`ok` = exact match), then:

```
Version            Word accuracy
1. Word by word      70.1 %
2. + bigram LM       83.2 %
3. + LM + rules     100.0 %

LM perplexity on 588 held-out French lines (trained on the other 5300):
  k = 1.0   227.55
  k = 0.1   113.13

Exact matches: 25 of 25

Fresh test set: 50 sentences written after the rules, never tuned on
1. Word by word      58.4 %
2. + bigram LM       66.0 %
3. + LM + rules      91.8 %
Exact matches: 40 of 50. Wrong ones:
...

New-words test set: 40 sentences using the added words, written before any run
1. Word by word      69.8 %
2. + bigram LM       82.0 %
3. + LM + rules      91.0 %
Exact matches: 33 of 40. Wrong ones:
...

Dataset test set: 388 held-out pairs of the 50k English-French dataset (never seen by the LM, never used to tune)
1. Word by word      43.4 %
2. + bigram LM       44.5 %
3. + LM + rules      91.4 %
Exact matches: 343 of 388
LM perplexity on their French (k = 0.1, the translator's LM): 33.08
...
```

### 5. The demo notebook

`translator/demo.ipynb` walks through the whole project top to bottom. It is saved with its
outputs, so you can read it on GitHub or in VS Code without running it.

To run it, use **one** of these:

- **VS Code**: install the *Python* and *Jupyter* extensions, open `translator/demo.ipynb`,
  pick a Python 3 kernel (top right), then click **Run All**.
- **Jupyter in the browser**:

  ```bash
  python3 -m pip install notebook
  ```

  ```bash
  python3 -m notebook translator/demo.ipynb
  ```

  A browser tab opens. Choose *Run > Run All Cells*. Stop the server with Ctrl + C in Terminal.
  (With Anaconda, `jupyter notebook translator/demo.ipynb` works too.)
- **No browser** (runs the notebook and saves the outputs into it):

  ```bash
  jupyter nbconvert --to notebook --execute --inplace translator/demo.ipynb
  ```

The notebook shows: 1. cleaning and the spelling fix, 2. word by word and what breaks,
3. the full pipeline step by step, 4. the LM choosing *banque* or *rive* for "bank",
5. a live cell where you type your own sentence, 5b. **Try it yourself**: run the cell, type an
English sentence in the box, press Enter and get the French (again and again; an empty line stops;
`SHOW_STEPS = True` shows every step), 6. new sentences, 7. the results table.

### 6. If something goes wrong

| Problem | Fix |
|---|---|
| `command not found: python` | Type `python3`. |
| `can't open file ... No such file or directory` | You are in the wrong folder. `cd` to the folder that holds `translator/` (step 2). |
| `cd: no such file or directory: /Users/.../NLP` | Put the path in quotes; the folder name ends with a space. |
| `ModuleNotFoundError: No module named 'preprocess'` in the notebook | Start Jupyter from the project folder and open the notebook inside `translator/`, or in VS Code open the project folder. |
| `zsh: event not found` when the sentence has `!` | Use single quotes: `python3 translator/translate.py 'Hello!'` |
| `can't open file '.../translator/translator/...'` | You are already inside `translator/`. Drop the `translator/` part (`python3 simple_app.py`), or `cd ..` first. |
| `No module named streamlit` | `python3 -m pip install streamlit`, or use `simple_app.py`. |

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
6. Regex rules fix the French: adjective after the noun, le/la/les, missing articles
   (je déteste les canards), plural verbs, the verb form for each pronoun (je bois, nous buvons),
   adjective agreement (ma mère est heureuse), de le → du (but de l'hôtel), ne ... pas,
   elision (le eau → l'eau), spaces (LAB03).
   Noun gender and number are learned from the corpus (the word before the noun: le, la, les, un, une ...).

## Plan: what to use and why

For a course project the best choice is the one already here: **plain Python, standard library only**.

- **Why no NLTK, spaCy or neural model?** The labs (LAB02 to LAB04) build tokenizing, edit
  distance, regex and bigram models by hand, and the project is graded on showing those. A library
  would hide exactly those parts, and a neural model needs large parallel data and a GPU.
  Standard library only also means nothing to install, so it runs on any Mac or lab PC.
- **One file per job**, matching the team split:
  `preprocess.py` (Group 1) → `lm.py` → `translate.py` → `evaluate.py` (Group 2), plus `tests.py`
  to check everything and `demo.ipynb` for the presentation.
- **Data in plain text files** (`csv` and `txt`), so anyone can open and extend them in a text editor or Excel.
- **Tools**: Terminal for the scripts, VS Code with the Jupyter extension (or Jupyter) for the notebook, Git and GitHub to share.
- **To present**: run `tests.py`, then `evaluate.py`, then live sentences with `translate.py` or the
  notebook's live cell, then the slides.
- **To go further** (optional, not needed for the course): a trigram LM, a few more
  rules (partitive *du pain*, "on Sunday" → *dimanche*, *près de*), or a statistical translation model
  trained on real parallel text.

## Results (`python3 translator/evaluate.py`)

| Version | Word accuracy |
|---|---|
| 1. Word by word | 70.1 % |
| 2. + bigram LM | 83.2 % |
| 3. + LM + rules | 100.0 % (25 of 25 sentences exact) |

On a **fresh test set** of 50 new sentences (`data/test_sentences_new.csv`), written after the rules and
never used to tune them: 58.4 % → 66.0 % → **91.8 %** (40 of 50 exact; 90.8 % in versions 1 and 2).

On the **50k dataset's held-out test** (`data/dataset_test.csv`, 388 pairs written by other people, never seen
by the LM and never used to tune): 43.4 % → 44.5 % → **91.4 %** (343 of 388 exact). Version 2 got 62.0 % on
the same sentences. This is the best outside number, with one caveat: the dataset is built from templates,
so these sentences look like the dev ones (different sentences, same patterns).

On the **new-words test set** of 40 sentences (`data/test_sentences_v2.csv`) that use the added words,
written before the translator was run on them: 69.8 % → 82.0 % → **91.0 %** (33 of 40 exact).

LM perplexity on 588 held-out French lines of our corpus (trained on the other 5,300): k = 1.0 → 227.55, k = 0.1 → 113.13.
On the dataset's held-out French the translator's LM (our corpus + dataset dev French) scores **33.08**.
It is higher than in version 1 (144.69 and 73.21) because the vocabulary more than doubled
(1,803 → 4,040 French words) and most new words appear only 2 or 3 times, so held-out lines
contain rarer words. The two numbers are not comparable; k = 0.1 is still clearly better than k = 1.

## Files

| File | What it is | Who |
|---|---|---|
| `preprocess.py` | `clean()`, `fix_spelling()`, `min_edit_distance()` | Ahmed (Group 1) |
| `preprocess.py` | `load_dictionary()`, `load_corpus()` | Omar (Group 1) |
| `data/dictionary.csv` | 2,395 English words, 3,272 rows (english,french,pos), every row POS-tagged | Omar (Group 1), extended |
| `data/french_corpus.txt` | 5,882 lowercase French sentences for the LM | Omar (Group 1), extended |
| `data/english_words.txt` | About 9,900 common English words, so real words are not "corrected" ([source](https://github.com/first20hours/google-10000-english), educational use) | |
| `data/test_sentences.csv` | 25 English/French test pairs, 4 of them noisy | Ahmed (Group 1) |
| `data/test_sentences_new.csv` | 50 fresh test pairs, never used to tune the rules | added |
| `data/test_sentences_v2.csv` | 40 test pairs that use the version-2 words, never used for tuning | added (v2) |
| `data/dataset_dev.csv` | 1,551 dataset pairs (english,reference) used to look at errors | added (v3) |
| `data/dataset_test.csv` | 388 held-out dataset pairs, never seen by the LM or used to tune | added (v3) |
| `data/dataset_french.txt` | The French side of the 1,551 dev pairs, added to the LM's training text | added (v3) |
| `data/phrases.csv` | 45 English word groups and their French (this is → c'est, at home → à la maison) | added (v3) |
| `data/infinitives.csv` | 47 irregular French infinitives (read → lire); regular ones are worked out from the dictionary | added (v3) |
| `prepare_dataset.py` | Makes the three dataset files above from the downloaded CSVs | added (v3) |
| `lm.py` | `train_lm()`, `score()`, `perplexity()` | Aya (Group 2) |
| `translate.py` | `translate()`, `translate_word_by_word()`, the rules | Mariam (Group 2) |
| `evaluate.py` | Accuracy of the 3 versions and perplexity | Aya (Group 2) |
| `tests.py` | One command that checks the whole project | added |
| `app.py` | Streamlit web interface | Mariam (Group 2) |
| `simple_app.py` | Web interface with no install: type a sentence, see every step, show the results | added |
| `requirements.txt` | `streamlit` (only for `app.py`); the rest needs nothing | |
| `demo.ipynb` | The demo, top to bottom | Mariam (Group 2) |
| `slides.pdf`, `slides.pptx` | 8 slides | All four |

## Bugs fixed in the final check

- **The verb did not agree with a pronoun**: "I drink the water" gave *je boivent l'eau*; now *je bois l'eau*
  (new rule: each subject pronoun takes its own verb form, e.g. nous mangeons, ils boivent).
- **Contraction before a vowel**: "to the airport" gave *au aéroport* and "of the hotel" *du hôtel*;
  now *à l'aéroport* and *de l'hôtel*, and "at school" gives *à l'école*.
- `translate(None)` crashed; it now returns an empty string.
- The notebook on the Mac was an old local copy (323-word dictionary); the latest version was restored and re-run.
- Added `tests.py`, which covers these fixes.
- The scores did not change: the fixed sentences are not in the test sets, except "We study chemistry
  at school", which now gets *à l'école* but still misses *la chimie*.

## What changed in version 3

**The dataset.** "English–French Translation Dataset (SFT / LoRA Ready)", 50,000 rows
(train / validation / test CSV files), license **CC BY 4.0**. We use only its `english` and `french` columns.

- **Cleaning** (`prepare_dataset.py`): the 50,000 rows hold only 2,275 different pairs, and 2,490 of the
  2,500 test rows are also in train, so its own split is not a fair test. We remove duplicates and the
  336 birthday-date sentences ("My birthday is on May 25"), make the French lowercase without punctuation,
  and split the 1,939 pairs 80 / 20 with a fixed seed: **1,551 dev pairs** and **388 held-out test pairs**.
  To rebuild them: `python3 translator/prepare_dataset.py "/path/to/archive (2)"`.
- **LM**: the bigram model now also trains on the 1,551 dev French sentences (7,439 sentences in all).
  The held-out French is never added.
- **Phrase table** (`data/phrases.csv`): English word groups that French says differently, matched before
  lookup: "this is" → *c'est*, "at home" → *à la maison*, "in the morning" → *le matin*, "I need" → *j'ai besoin de*,
  greetings. This is the simplest form of phrase-based translation.
- **Infinitives**: "it is easy to read" → *il est facile de lire*, "I want to learn" → *je veux apprendre*.
- **-ing forms**: "he is watching" → *il regarde*, "the baby is sleeping" → *le bébé dort*.
- **More contractions**: that's, what's, there's, haven't, couldn't ...
- 5 dictionary rows added (manager → *directeur*, too → *trop*, vegetarian, journey); nothing removed.
- Every change came from errors on the **dev** part. The held-out part was scored once, at the end.

| Test set | v2 | v3 |
|---|---|---|
| 25 test sentences | 100 % | 100 % |
| 50 fresh sentences | 90.8 % | **91.8 %** |
| 40 new-words sentences | 91.0 % | 91.0 % |
| 388 held-out dataset pairs | 62.0 % | **91.4 %** |

## What changed in version 2

- **1,308 new English words** in `data/dictionary.csv`: 1,733 new rows, each with english, french and pos.
  All 1,539 old rows are still there, unchanged (the new rows are added at the end).
  New English words by type: 734 nouns, 175 adjectives (masculine and feminine forms),
  312 verb forms (156 verbs: je/tu, nous and ils forms, plus the English "-s" form), 64 adverbs,
  and 23 numbers, prepositions, conjunctions and determiners.
- **3,263 new lines** in `data/french_corpus.txt`, so the LM has seen every new French word and learns
  each noun's gender (from *le/la/un/une*) and the verb forms after each pronoun. Nothing was removed.
- Every new word was checked before it went in: one clean English token, not already in the dictionary,
  a lowercase French word, and no clash with an existing French word of another type
  (e.g. *joue* is a verb, so "cheek" was left out).
- A third test set, `data/test_sentences_v2.csv` (40 sentences with the new words), and `evaluate.py`,
  `tests.py`, `simple_app.py` and the notebook show its results.
- Scores on the old test sets did not drop: 100 % and 90.8 % as before.
- Words left out on purpose: the missing words of the fresh test set ("over", "football", "sleeping"),
  so that its 90.8 % stays a fair score. (In version 3 the -ing rule, made for the dataset, also fixes
  "is sleeping", which is why the fresh set went to 91.8 %.)

## Honest limits

- Short, simple sentences in the present tense, about 2,400 English words. Other words show as `[word?]`.
- The rules were written after looking at the 25 test sentences, so 100 % is optimistic; 90.8 % on the fresh set is the fair score.
- Missing: "du pain" (partitive), "on Sunday" → *dimanche*, "-ing" forms ("is sleeping"), "near" → *près de*.
- No object pronouns ("I love you" → *j'aime vous*), no past tenses, no imperatives ("Call the police!").
- Idioms not in the phrase table are translated word by word ("time flies" → *le temps vole*).
- "open" is only a verb in the dictionary, so "the door is open" gives *est ouvrons*.
- A letter swap like "teh" costs 2 edits, so it is not fixed.
- "le homard": words with an *h aspiré* are elided like other h words (*l'homard*).
- An English word that is both a noun and a verb gets one meaning only ("she brushes" is read as the noun *brosses*).
- Next step: a statistical or neural translation model trained on real parallel text.
