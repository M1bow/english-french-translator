"""prepare_dataset.py - turn the downloaded 50k English-French dataset into our data files.

Usage (once):  python3 translator/prepare_dataset.py "/path/to/archive (2)"
The folder must hold train.csv, validation.csv and test.csv
("English-French Translation Dataset (SFT / LoRA Ready)", CC BY 4.0).

What it does (standard library only):
1. Reads the english and french columns of all three files (50,000 rows).
2. Removes duplicates: the 50,000 rows hold only 2,275 different sentence pairs,
   and almost every test sentence is also in train, so the original split is not a fair test.
3. Normalises the French like our corpus: lowercase, no punctuation, straight apostrophes.
4. Shuffles the pairs (seed 42) and splits them 80 / 20:
     data/dataset_dev.csv     english,reference   used to train the LM and to look at errors
     data/dataset_test.csv    english,reference   held out: never seen by the LM, never used to tune
     data/dataset_french.txt  the dev French sentences, one per line, added to the LM's training text
"""

import csv
import os
import random
import re
import sys
import unicodedata

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def normalise_french(text):
    """Lowercase, straight apostrophes, punctuation removed: "C’est un ami." -> "c'est un ami".  # LAB02"""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[\u2018\u2019\u02bc`\u00b4]", "'", text)
    text = re.sub(r"[^\w'\- ]", " ", text)
    return " ".join(text.split())


def read_pairs(folder):
    """All (english, french) pairs from the three CSV files, without duplicates, in file order.  # LAB02"""
    pairs = {}
    for name in ("train.csv", "validation.csv", "test.csv"):
        with open(os.path.join(folder, name), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                english, french = row["english"].strip(), row["french"].strip()
                if english and french:
                    pairs.setdefault(english, french)
    return list(pairs.items())


def main(folder):
    pairs = read_pairs(folder)
    pairs = [(en, normalise_french(fr)) for en, fr in pairs]
    pairs = [(en, fr) for en, fr in pairs if fr and not re.search(r"\d", fr)]
    random.Random(42).shuffle(pairs)
    cut = len(pairs) * 8 // 10
    dev, test = pairs[:cut], pairs[cut:]
    for name, rows in (("dataset_dev.csv", dev), ("dataset_test.csv", test)):
        with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["english", "reference"])
            writer.writerows(rows)
    with open(os.path.join(DATA_DIR, "dataset_french.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(fr for _en, fr in dev) + "\n")
    print(f"{len(pairs)} different pairs -> dev {len(dev)}, held-out test {len(test)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
