"""tests.py - quick checks for the whole project. Standard library only.

Run from any folder:  python3 translator/tests.py
It runs the preprocess self-checks, the LM checks and some full translations,
and prints "All tests passed." at the end (or stops at the first failure).
"""

import io
from contextlib import redirect_stdout

import preprocess
from lm import perplexity, score, train_lm
from translate import translate, translate_with_lm, translate_word_by_word
from evaluate import evaluate_all

CASES = [
    # (English, expected French)
    ("the red car", "la voiture rouge"),                                  # adjective after noun
    ("I sit on the bank of the river", "Je m'assois sur la rive de la rivière"),   # LM picks "rive"
    ("I go to the bank.", "Je vais à la banque"),                         # LM picks "banque"
    ("I hate ducks", "Je déteste les canards"),                           # plural + article
    ("I don't like the mlk.", "Je n'aime pas le lait"),                   # contraction + typo + ne...pas
    ("my mother is happy", "ma mère est heureuse"),                       # adjective agreement
    ("The water is cold.", "L'eau est froide"),                           # elision
    ("I love Paris", "J'aime Paris"),                                     # names stay
    ("I drink the water of the river.", "Je bois l'eau de la rivière"),   # fixed: was "je boivent"
    ("We eat an apple.", "Nous mangeons une pomme"),                      # pronoun -> verb form
    ("They drink the milk.", "Ils boivent le lait"),
    ("She goes to the airport.", "Elle va à l'aéroport"),                 # fixed: was "au aéroport"
    ("The door of the hotel", "La porte de l'hôtel"),                     # fixed: was "du hôtel"
    ("We study chemistry at school.", "Nous étudions chimie à l'école"),  # fixed: was "au école"
    # words added in the bigger dictionary (version 2)
    ("The parrot is green.", "Le perroquet est vert"),
    ("The squirrel eats an almond.", "L'écureuil mange une amande"),
    ("She wears a black belt.", "Elle porte une ceinture noire"),
    ("The soup is tasty.", "La soupe est savoureuse"),
    ("They punish the thief.", "Ils punissent le voleur"),
    ("The plane lands at the airport.", "L'avion atterrit à l'aéroport"),
    # version 3: phrase table, infinitives, -ing forms, contractions
    ("This is a good idea.", "C'est une bonne idée"),
    ("The student studies at home.", "L'étudiant étudie à la maison"),
    ("It is easy to read.", "Il est facile de lire"),
    ("I want to learn French.", "Je veux apprendre français"),
    ("The baby is sleeping.", "Le bébé dort"),
    ("She is not sleeping.", "Elle ne dort pas"),
    ("I need a doctor.", "J'ai besoin d'un médecin"),
]


def test_preprocess():
    preprocess._self_test()
    with redirect_stdout(io.StringIO()):          # _check_data prints a summary
        preprocess._check_data()


def test_lm():
    toy = train_lm(["le chat noir", "la voiture rouge"], k=1.0)
    assert score("chat", "le", toy) > score("chat", "la", toy)
    assert perplexity(["le chat noir"], toy) < perplexity(["noir chat le"], toy)


def test_translations():
    for english, expected in CASES:
        got = translate(english)
        assert got == expected, f"{english!r}: got {got!r}, expected {expected!r}"
    assert translate("") == "" and translate(None) == "" and translate("!!!") == ""
    assert translate("I like xyzzy").endswith("[xyzzy?]")   # unknown words are shown, not guessed
    assert translate_word_by_word("the red car") == "le rouge voiture"
    assert translate_with_lm("the red car") == "les rouge voiture"


def test_evaluation():
    results = evaluate_all()
    assert round(results["accuracy"]["3. + LM + rules"], 1) == 100.0
    assert results["new_accuracy"]["3. + LM + rules"] >= 90.0
    assert results["v2_accuracy"]["3. + LM + rules"] >= 90.0
    assert results["ds_accuracy"]["3. + LM + rules"] >= 90.0
    assert results["perplexity"][0.1] < results["perplexity"][1.0]


if __name__ == "__main__":
    for test in (test_preprocess, test_lm, test_translations, test_evaluation):
        test()
        print(f"ok  {test.__name__}")
    print("All tests passed.")
