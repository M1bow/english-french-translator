# English to French translator (NLP course project), version 3

This branch (`with-dataset`) adds a 50k English–French dataset (LM text, phrase table, held-out test) on top of
version 2's 2,395-word dictionary (`bigger-dictionary`). Version 1 is on `final-fixed`.

Dictionary + bigram language model + regex rules, built from LAB02 to LAB04, standard library only.

Everything is in [`translator/`](translator/). Full instructions, results and the file list:
[`translator/README.md`](translator/README.md).

Quick start (Python 3.8+, nothing to install):

```bash
python3 translator/tests.py          # check everything
python3 translator/evaluate.py       # results table
python3 translator/translate.py "I don't like the mlk."
python3 translator/simple_app.py     # web interface in your browser
```

Results: 70.1 → 83.2 → 100 % word accuracy on the 25-sentence test set,
58.4 → 66.0 → 91.8 % on a fresh 50-sentence set never used for tuning,
69.8 → 82.0 → 91.0 % on 40 sentences that use the new words,
43.4 → 44.5 → 91.4 % on 388 held-out pairs of the 50k dataset (v2: 62.0 %).
