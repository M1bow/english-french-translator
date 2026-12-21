"""translate.py - Group 2 (Mariam): the translation engine.

Contract (team plan):
    translate(sentence, verbose=False) -> str     lookup -> LM picks candidate -> rules
    translate_word_by_word(sentence) -> str       baseline: first dictionary candidate

Pipeline: clean + fix_spelling (Group 1) -> dictionary lookup -> the bigram LM picks
the most natural French sentence among the candidates -> regex rules fix word order,
agreement, contractions, elision and negation.
Words the dictionary does not know are shown as [word?] instead of being guessed.
"""

import math
import re
from collections import Counter

import csv
import os

from preprocess import DATA_DIR, clean, fix_spelling, load_corpus, load_dictionary, load_english_words
from lm import END, START, score, train_lm

DICTIONARY = load_dictionary()
ENGLISH_WORDS = load_english_words()
# Our French corpus + the dev French sentences of the 50k dataset (see prepare_dataset.py).
# The held-out dataset test sentences are never added here.
DATASET_FRENCH = os.path.join(DATA_DIR, "dataset_french.txt")
CORPUS = load_corpus() + (load_corpus(DATASET_FRENCH) if os.path.exists(DATASET_FRENCH) else [])
LM = train_lm(CORPUS, k=0.1)          # k = 0.1 gives the lower perplexity (see evaluate.py)
BEAM_SIZE = 10                        # how many partial sentences the LM keeps


def load_phrases(path=os.path.join(DATA_DIR, "phrases.csv")):
    """Phrase table: English word groups that French says differently ("this is" -> "c'est").  # LAB03"""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {row["english"].strip().lower(): row["french"].strip() for row in csv.DictReader(f)}


PHRASES = load_phrases()                                   # {"at home": "à la maison", ...}
PHRASE_TOKENS = {en.replace(" ", "_"): fr for en, fr in PHRASES.items()}   # "at_home" -> "à la maison"


def load_infinitives(path=os.path.join(DATA_DIR, "infinitives.csv")):
    """French infinitive of every English verb: regular ones from their dictionary forms
    (mangeons -> manger, finissons -> finir), irregular ones from infinitives.csv (read -> lire).  # LAB02"""
    infinitives = {}
    for english, pairs in DICTIONARY.items():
        verbs = [fr for fr, pos in pairs if pos == "verb"]
        if len(verbs) != 3:
            continue
        je, nous, ils = verbs
        if nous.endswith("issons"):
            infinitives[english] = nous[:-6] + "ir"            # finissons -> finir
        elif je.endswith("e") and ils == je + "nt" and nous.endswith("ons"):
            stem = nous[:-3]                                  # mangeons -> mange, commençons -> commenç
            stem = stem[:-1] if stem.endswith("ge") else stem
            infinitives[english] = stem.replace("ç", "c") + "er"
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            infinitives.update({r["english"].strip(): r["french"].strip() for r in csv.DictReader(f)})
    return infinitives


# ---------- English side ----------

def singular(word):
    """'ducks' -> 'duck', 'boxes' -> 'box', 'stories' -> 'story' if the singular is known.  # LAB02"""
    for ending, replacement in (("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(ending) and word[: -len(ending)] + replacement in DICTIONARY:
            return word[: -len(ending)] + replacement
    return None


def names_in(sentence):
    """Capitalised words the dictionary lacks are names: Paris, Ahmed.  # LAB02"""
    words = re.findall(r"[A-Za-z]+", str(sentence or ""))
    return {w.lower(): w for i, w in enumerate(words)
            if w[0].isupper() and w.lower() not in DICTIONARY and not singular(w.lower())
            and (i > 0 or w.lower() not in ENGLISH_WORDS)}


def english_tokens(sentence):
    """clean() then fix_spelling() for clear typos only (1 edit, not a real word).  # LAB02 + LAB03"""
    names = names_in(sentence)
    tokens = []
    for tok in clean(sentence):
        if tok in names:
            tok = names[tok]                   # keep names as they are: Paris
        elif tok not in DICTIONARY and not singular(tok):
            tok = fix_spelling(tok, DICTIONARY, max_distance=1, known_words=ENGLISH_WORDS)
        tokens.append(tok)
    return tokens


def plural_fr(noun):
    """French plural: chat -> chats, gâteau -> gâteaux, journal -> journaux, mois -> mois.  # LAB02"""
    if noun.endswith(("s", "x", "z")):
        return noun
    if noun.endswith(("eau", "au", "eu")):
        return noun + "x"
    if noun.endswith("al"):
        return noun[:-2] + "aux"
    return noun + "s"


def candidates(word):
    """French candidates of an English word.  # LAB04"""
    if word in PHRASE_TOKENS:                  # a phrase: "at_home" -> "à la maison"
        return [PHRASE_TOKENS[word]]
    if word.startswith(("to:", "de:")):        # infinitive: "to:read" -> "lire", "de:read" -> "de lire"
        verb = INFINITIVES[word[3:]]
        return [verb if word.startswith("to:") else f"de {verb}"]
    if word in DICTIONARY:
        return [french for french, _pos in DICTIONARY[word]]
    base = singular(word)
    if base:                                   # ducks -> canards (nouns only get a plural)
        return [plural_fr(fr) if pos == "noun" else fr for fr, pos in DICTIONARY[base]]
    if word.isdigit() or word[:1].isupper():  # numbers and names stay as they are
        return [word]
    return [f"[{word}?]"]                      # unknown word: show it, don't guess


def is_only(word, pos):
    """True if every dictionary entry of the word (or of its singular) has this POS.  # LAB02"""
    entries = DICTIONARY.get(word) or DICTIONARY.get(singular(word) or "", [])
    return bool(entries) and all(p == pos for _fr, p in entries)


def pos_of(word):
    """POS tag(s) from the dictionary: 'ducks' -> 'noun', 'bank' -> 'noun', 'Paris' -> 'name'.  # LAB02"""
    if word in PHRASE_TOKENS:
        return "phrase"
    if word.startswith(("to:", "de:")):
        return "infinitive"
    entries = DICTIONARY.get(word) or DICTIONARY.get(singular(word) or "", [])
    if entries:
        return "/".join(sorted({pos for _fr, pos in entries}))
    if word.isdigit():
        return "num"
    return "name" if word[:1].isupper() else "not in dictionary"


def ing_base(word):
    """'watching' -> 'watch', 'writing' -> 'write', 'running' -> 'run' if it is a known verb.  # LAB02"""
    if not word.endswith("ing") or word in DICTIONARY:
        return None
    stem = word[:-3]
    for base in (stem, stem + "e", stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else None):
        if base and base in INFINITIVES and pos_of(base) != "not in dictionary":
            return base
    return None


def third_person(verb):
    """'watch' -> 'watches', 'study' -> 'studies', 'go' -> 'goes', if that form is in the dictionary.  # LAB02"""
    for form in (verb + "s", verb + "es", verb[:-1] + "ies"):
        if form in DICTIONARY:
            return form
    return verb


def english_rules(tokens):
    """English rules before lookup: phrases, negation and noun + noun compounds.  # LAB03"""
    # phrases first, longest first: "this is" -> one token "this_is" (translated as "c'est")
    text = " ".join(tokens)
    for english in sorted(PHRASES, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(english)}\b", english.replace(" ", "_"), text)
    tokens = text.split()
    # "is watching" -> "watches", "are playing" -> "play" (French has no -ing form)
    out = []
    for i, tok in enumerate(tokens):
        if tok in ("am", "is", "are") and i + 1 < len(tokens):
            negative = tokens[i + 1] == "not" and i + 2 < len(tokens)
            base = ing_base(tokens[i + 2] if negative else tokens[i + 1])
            if base:
                form = third_person(base) if tok == "is" else base
                if negative:                               # "is not sleeping" -> "sleeps not"
                    tokens[i + 1], tokens[i + 2] = form, "not"
                else:
                    tokens[i + 1] = form
                continue                                   # drop "is"
        out.append(tok)
    tokens = out
    # "to read" -> infinitive "lire"; after an adjective "de lire": "it is easy to read" -> "il est facile de lire"
    out = []
    for i, tok in enumerate(tokens):
        if tok == "to" and i + 1 < len(tokens) and tokens[i + 1] in INFINITIVES and i > 0:
            tokens[i + 1] = ("de:" if "adj" in pos_of(tokens[i - 1]) else "to:") + tokens[i + 1]
            continue
        out.append(tok)
    tokens = out
    # "do not like" -> "like not", so French gets "aime pas" (then rule 6 adds "ne")
    tokens = re.sub(r"\b(?:do|does|did) not (\w+)", r"\1 not", " ".join(tokens)).split()
    # "language processing" -> "processing of the language"; an adjective before it
    # stays with the first noun: "natural language processing" -> "processing of the language natural"
    out, i = [], 0
    while i < len(tokens):
        if i + 1 < len(tokens) and is_only(tokens[i], "noun") and is_only(tokens[i + 1], "noun"):
            adj = [out.pop()] if out and is_only(out[-1], "adj") else []
            out += [tokens[i + 1], "of", "the", tokens[i]] + adj
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def translate_word_by_word(sentence):
    """Baseline: take the first dictionary candidate for every word.  # LAB04"""
    return " ".join(candidates(tok)[0] for tok in english_tokens(sentence))


# ---------- the language model ----------

def lm_pick(tokens, verbose=False):
    """Pick the candidate sequence with the highest bigram probability (beam search).  # LAB04"""
    beams = [([], 0.0)]                                    # (French words so far, log P)
    for tok in tokens:
        grown = []
        for words, logp in beams:
            prev = words[-1].split()[-1] if words else START   # a phrase counts by its last word
            for cand in candidates(tok):
                grown.append((words + [cand], logp + math.log(score(cand.split()[0], prev, LM))))
        beams = sorted(grown, key=lambda b: b[1], reverse=True)[:BEAM_SIZE]
    if not tokens:
        return ""
    best = max(beams, key=lambda b: b[1] + math.log(score(END, b[0][-1].split()[-1], LM)))[0]
    if verbose:                                            # show why each choice won
        padded = [START] + best + [END]
        for i, tok in enumerate(tokens, start=1):
            if len(candidates(tok)) > 1:
                prev, nxt = padded[i - 1].split()[-1], padded[i + 1].split()[0]
                probs = ", ".join(f"{c} {score(c, prev, LM) * score(nxt, c, LM):.6f}"
                                  for c in candidates(tok))
                print(f"   LM, '{tok}': P(w|{prev})*P({nxt}|w) -> {probs} -> {best[i - 1]}")
    return " ".join(best)


def translate_with_lm(sentence):
    """Version 2: dictionary + LM, no rules.  # LAB04"""
    return lm_pick(english_tokens(sentence))


# ---------- data the rules use, all read from the dictionary and the corpus ----------

def _words_with_pos(pos):
    """All French words that the dictionary tags with this POS.  # LAB03"""
    return {fr for pairs in DICTIONARY.values() for fr, p in pairs if p == pos}


# Determiner families: masculine singular, feminine singular, plural.
DETERMINERS = [("le", "la", "les"), ("un", "une", "des"), ("mon", "ma", "mes"),
               ("ton", "ta", "tes"), ("son", "sa", "ses"), ("ce", "cette", "ces")]
DET_FAMILY = {det: family for family in DETERMINERS for det in family}
SINGULAR_NOUNS = _words_with_pos("noun")


def noun_forms(corpus):
    """Learn each noun's gender (0 = m, 1 = f) and number from the word before it.  # LAB04"""
    votes = {}
    for sent in corpus:
        for det, noun in zip(sent, sent[1:]):
            if det in DET_FAMILY and noun in SINGULAR_NOUNS:
                votes.setdefault(noun, Counter())[DET_FAMILY[det].index(det)] += 1
    gender, plural = {}, set()
    for noun, c in votes.items():
        if c[2] > c[0] + c[1]:
            plural.add(noun)
        if c[0] != c[1]:
            gender[noun] = 0 if c[0] > c[1] else 1
    for noun in list(SINGULAR_NOUNS - plural):             # chat -> chats: same gender, plural
        if plural_fr(noun) != noun:
            plural.add(plural_fr(noun))
            if noun in gender:
                gender[plural_fr(noun)] = gender[noun]
    return gender, plural


NOUN_GENDER, PLURAL_NOUNS = noun_forms(CORPUS)
INFINITIVES = load_infinitives()
NOUNS = SINGULAR_NOUNS | PLURAL_NOUNS
# These French adjectives stay BEFORE the noun (grand, petit, bon, beau, jeune, ...).
BEFORE_NOUN = {"grand", "grande", "petit", "petite", "bon", "bonne", "mauvais", "mauvaise",
               "nouveau", "nouvelle", "vieux", "vieille", "jeune", "beau", "belle",
               "joli", "jolie", "long", "longue", "gros", "grosse", "premier", "première",
               "dernier", "dernière", "prochain", "prochaine", "autre"}
ADJECTIVES = _words_with_pos("adj")
AFTER_NOUN = ADJECTIVES - BEFORE_NOUN

# Adjectives with two forms in the dictionary, listed masculine first: noir -> noire.
ADJ_FORMS = {}
for _pairs in DICTIONARY.values():
    _adjs = [fr for fr, pos in _pairs if pos == "adj"]
    for _adj in _adjs:
        ADJ_FORMS[_adj] = tuple(_adjs) if len(_adjs) == 2 else (_adj, _adj)


# Third person plural of each verb form: mange -> mangent, mangeons -> mangent, êtes -> sont.
VERB_PLURAL = {}
for _pairs in DICTIONARY.values():
    _verbs = [fr for fr, pos in _pairs if pos == "verb"]
    _ils = [v for v in _verbs if v.endswith("nt")]
    if len(_ils) == 1:
        for _v in _verbs:
            if _v != _ils[0]:
                VERB_PLURAL[_v] = _ils[0]


# The verb form each subject pronoun takes: je mange, nous mangeons, ils mangent.
# Most verbs have 3 forms in the dictionary (je/tu, nous, ils/elles); avoir and être are listed by hand.
VERB_PERSON = {}
for _pairs in DICTIONARY.values():
    _verbs = [fr for fr, pos in _pairs if pos == "verb"]
    if len(_verbs) == 3 and _verbs[1].endswith("ons") and _verbs[2].endswith("nt"):
        _sg, _nous, _ils = _verbs
        for _v in _verbs:
            VERB_PERSON[_v] = {"je": _sg, "tu": _sg, "nous": _nous, "ils": _ils, "elles": _ils}
for _forms in ({"je": "ai", "tu": "as", "nous": "avons", "ils": "ont", "elles": "ont"},
               {"tu": "es", "nous": "sommes", "vous": "êtes", "ils": "sont", "elles": "sont"}):
    for _v in _forms.values():
        VERB_PERSON[_v] = _forms


# Words after which a plural noun needs no "des": determiners, numbers, de/à ...
NO_ARTICLE_NEEDED = (set(DET_FAMILY) | _words_with_pos("num") | BEFORE_NOUN | ADJECTIVES
                     | {"de", "du", "à", "au", "aux", "en", "et", "ou", "pas", "d'", "l'"}
                     | {"suis", "es", "est", "sommes", "êtes", "sont"})   # nous sommes étudiants


def _alt(words):
    """Regex alternation of words, longest first.  # LAB03"""
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


def _det_for(family_member, noun):
    """le/la/les (un/une/des, ...) that matches the noun, or None if unknown.  # LAB03"""
    family = DET_FAMILY[family_member]
    if noun in PLURAL_NOUNS:
        return family[2]
    if noun in NOUN_GENDER:
        return family[NOUN_GENDER[noun]]
    return None


def _fix_determiner(m):
    """Choose le/la/les (un/une/des, ...) from the noun's gender and number.  # LAB03"""
    det, middle, noun = m.group(1), m.group(2), m.group(3)
    return f"{_det_for(det, noun) or det} {middle}{noun}"


def _fix_adjective(m):
    """Adjective agrees with the noun next to it: chien blanc, voitures rouges.  # LAB03"""
    noun, adj = m.group("noun"), m.group("adj")
    base = ADJ_FORMS[adj][NOUN_GENDER.get(noun, 0)] if (noun in NOUN_GENDER or noun in PLURAL_NOUNS) else adj
    if noun in PLURAL_NOUNS and not base.endswith(("s", "x")):
        base += "s"
    if m.start("adj") < m.start("noun"):
        return f"{base} {noun}"
    return f"{noun} {m.groupdict().get('verb') or ''}{base}"


def _add_article(m):
    """French says 'je déteste LES canards', 'je n'aime pas LE café'.  # LAB03"""
    det = _det_for("le", m.group(3))
    return f"{m.group(1)}{m.group(2)} {det} {m.group(3)}" if det else m.group(0)


# ---------- the French rules ----------

RULES = [
    # 1. Adjective after the noun: "rouge voiture" -> "voiture rouge"
    (rf"\b({_alt(AFTER_NOUN)}) ({_alt(NOUNS)})\b", r"\2 \1"),
    # 2. Determiner agrees with the noun: "le fille" -> "la fille", "le enfants" -> "les enfants"
    (rf"\b({_alt(DET_FAMILY)}) ((?:(?:{_alt(BEFORE_NOUN)}) )?)({_alt(NOUNS)})\b", _fix_determiner),
    # 3. Articles French needs but English leaves out:
    #    after aimer / détester / préférer: "déteste canards" -> "déteste les canards"
    (rf"\b((?:aim|détest|préf[èé]r|ador)\w*)((?: pas)?) ({_alt(NOUNS)})\b", _add_article),
    #    a noun that starts the sentence: "apprentissage ..." -> "le apprentissage ..."
    (rf"^({_alt(NOUNS)})\b", lambda m: f"{_det_for('le', m.group(1)) or 'le'} {m.group(1)}"),
    #    a plural noun with nothing before it: "mangent bananes" -> "mangent des bananes"
    (rf"\b(\S+) ({_alt(PLURAL_NOUNS)})\b",
     lambda m: m.group(0) if m.group(1) in NO_ARTICLE_NEEDED else f"{m.group(1)} des {m.group(2)}"),
    # 4. A plural noun takes the plural verb: "les enfants mangeons" -> "les enfants mangent"
    (rf"\b(les|des|mes|tes|ses|ces) ((?:\S+ )?)({_alt(PLURAL_NOUNS)}) ({_alt(VERB_PLURAL)})\b",
     lambda m: f"{m.group(1)} {m.group(2)}{m.group(3)} {VERB_PLURAL[m.group(4)]}"),
    #    A subject pronoun takes its own verb form: "je boivent" -> "je bois", "nous mange" -> "nous mangeons"
    (rf"\b(je|tu|nous|vous|ils|elles) ({_alt(VERB_PERSON)})\b",
     lambda m: f"{m.group(1)} {VERB_PERSON[m.group(2)].get(m.group(1), m.group(2))}"),
    # 5. Adjective agrees with its noun: "chien blanche" -> "chien blanc", "chats noir" -> "chats noirs"
    (rf"(?<!de la )(?<!de le )(?<!\bdu )\b(?P<noun>{_alt(NOUNS)}) (?P<verb>(?:(?:ne )?(?:est|sont) (?:pas )?)?)(?P<adj>{_alt(ADJ_FORMS)})\b", _fix_adjective),
    (rf"\b(?P<adj>{_alt(ADJ_FORMS)}) (?P<noun>{_alt(NOUNS)})\b", _fix_adjective),
    # 6. Contractions: "de le" -> "du", "à les" -> "aux", but not before a vowel or h:
    #    "à le école" stays for rule 8, which makes it "à l'école" (not "au école")
    (r"\bde le\b(?! [aeiouyhàâéèêîôû])", "du"), (r"\bde les\b", "des"),
    (r"\bà le\b(?! [aeiouyhàâéèêîôû])", "au"), (r"\bà les\b", "aux"),
    #    and when the LM picked "au" / "du" before a vowel: "au école" -> "à l'école"
    (r"\bau (?=[aeiouyhàâéèêîôû])", "à l'"), (r"\bdu (?=[aeiouyhàâéèêîôû])", "de l'"),
    # 7. Negation around the verb: "je aime pas" -> "je ne aime pas"
    (r"\b(\S+) pas\b", r"ne \1 pas"),
    # 8. Elision before a vowel or h: "le eau" -> "l'eau", "ne aime" -> "n'aime"
    (r"\b(le|la|je|ne|de|me|te|se) (?=[aeiouyhàâéèêîôû])", lambda m: m.group(1)[0] + "'"),
    # 9. Tidy spaces
    (r"\s+", " "),
]


def apply_reorder_rules(french):
    """Apply the regex rules above, in order.  # LAB03"""
    for pattern, replacement in RULES:
        french = re.sub(pattern, replacement, french)
    return french.strip()


def translate(sentence, verbose=False):
    """Full pipeline: clean -> English rules -> lookup -> LM picks candidates -> rules.  # LAB02-04"""
    sentence = str(sentence or "")
    tokens = english_rules(english_tokens(sentence))
    if verbose:
        print(f"1. Clean + spelling: {english_tokens(sentence)}")
        print(f"   POS tags:         {[f'{t}/{pos_of(t)}' for t in english_tokens(sentence)]}")
        print(f"2. Word by word:     {translate_word_by_word(sentence)}")
    with_lm = lm_pick(tokens, verbose=verbose)
    final = apply_reorder_rules(with_lm)
    if final and sentence.strip()[:1].isupper():          # "The cat" -> "Le chat"
        final = final[0].upper() + final[1:]
    if verbose:
        print(f"3. + LM:             {with_lm}")
        print(f"4. + rules:          {final}")
    return final


if __name__ == "__main__":
    import sys
    # python translate.py "I hate ducks"   (or no sentence for a few examples)
    examples = sys.argv[1:] or ["the red car", "i sit on the bank of the river", "I hate ducks",
                                "Natural Language Processing", "I don't like the mlk."]
    for s in examples:
        print(f"\n{s}")
        translate(s, verbose=True)
