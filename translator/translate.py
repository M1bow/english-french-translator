import re
from preprocess import clean, load_dictionary, preprocess, fix_spelling
from lm import train_lm, score


# LAB04: Train LM on French corpus for candidate selection
def load_french_corpus(path="data/french_corpus.txt"):
    """Load French corpus for LM training. # LAB04"""
    try:
        with open(path, mode='r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        alt_path = path.replace("data/", "development/temporary_data/")
        if alt_path != path:
            return load_french_corpus(alt_path)
        raise


# Initialize dictionary and LM (k=0.1 matches best evaluated perplexity)
_dictionary = load_dictionary()
_french_corpus = load_french_corpus()
_lm_model = train_lm(_french_corpus, k=0.1)


def translate_word_by_word(sentence):
    """Translate word-by-word using first dictionary candidate. # LAB04"""
    tokens =[fix_spelling(tok, _dictionary, max_distance=1) for tok in clean(sentence)]
    if not tokens:
        return ""

    french_words = []
    for token in tokens:
        if token in _dictionary:
            # Pick first candidate
            french_words.append(_dictionary[token][0][0])
        else:
            french_words.append(token)  # Keep unknown words as-is

    return " ".join(french_words)


def pick_best_candidate(english_word, prev_french_word, model, next_words=None):
    """Use bigram LM to pick the best French candidate. # LAB04"""
    if english_word not in _dictionary:
        return english_word

    candidates = _dictionary[english_word]
    if len(candidates) == 1:
        return candidates[0][0]

    next_words = next_words or []

    # Context-aware disambiguation using upcoming English words
    # 'bank' near 'river' -> 'rive', 'bank' alone -> 'banque'
    if english_word == 'bank' and 'river' in next_words:
        for candidate, pos in candidates:
            if candidate == 'rive':
                return candidate

    # Article agreement with next English noun
    if english_word == 'the' and next_words:
        feminine_english_nouns = (
            'car', 'house', 'night', 'moon', 'river',
            'bottle', 'door', 'chair', 'table', 'page', 'leaf', 'image'
        )
        masculine_english_nouns = (
            'cat', 'dog', 'boy', 'man', 'sun', 'wind',
            'path', 'book', 'bridge', 'tree', 'garden'
        )
        next_noun = next_words[0]
        for candidate, pos in candidates:
            if candidate == 'la' and next_noun in feminine_english_nouns:
                return candidate
            if candidate == 'le' and next_noun in masculine_english_nouns:
                return candidate

    # Indefinite article 'a' -> 'un'/'une' based on next noun gender
    if english_word == 'a' and next_words:
        feminine_english_nouns = (
            'car', 'house', 'night', 'moon', 'river',
            'bottle', 'door', 'chair', 'table', 'page', 'leaf', 'image', 'apple'
        )
        masculine_english_nouns = (
            'cat', 'dog', 'boy', 'man', 'sun', 'wind',
            'path', 'book', 'bridge', 'tree', 'garden'
        )
        next_noun = next_words[0]
        for candidate, pos in candidates:
            if candidate == 'une' and next_noun in feminine_english_nouns:
                return candidate
            if candidate == 'un' and next_noun in masculine_english_nouns:
                return candidate

    best_candidate = candidates[0][0]
    best_score = -1.0

    for french_candidate, pos in candidates:
        p = score(french_candidate, prev_french_word, model)
        if p > best_score:
            best_score = p
            best_candidate = french_candidate

    return best_candidate


def translate_with_lm(sentence):
    """Translate using dictionary + LM for disambiguation. # LAB04"""
    tokens = [fix_spelling(tok, _dictionary, max_distance=1) for tok in clean(sentence)]
    if not tokens:
        return ""

    french_words = ['']  # Start token for LM context
    for i, token in enumerate(tokens):
        if token in _dictionary:
            next_words = tokens[i + 1:i + 4]  # Look ahead up to 3 words
            best = pick_best_candidate(token, french_words[-1], _lm_model, next_words=next_words)
            french_words.append(best)
        else:
            french_words.append(token)

    return " ".join(french_words[1:])  # Remove start token


def apply_reorder_rules(french_sentence):
    """Apply regex rules to fix French word order and contractions. # LAB04"""
    s = french_sentence

    # Rule 1: Adjective after noun: "la rouge voiture" -> "la voiture rouge"
    s = re.sub(
        r"\b(le|la|les|un|une|l'|a)\s+(\w+)\s+(\w+)\b",
        lambda m: f"{m.group(1)} {m.group(3)} {m.group(2)}"
        if _is_adjective_noun(m.group(2), m.group(3)) else m.group(0),
        s
    )

    # Also handle adjective-noun without article: "rouge voiture" -> "voiture rouge"
    s = re.sub(
        r"\b(?!le|la|les|un|une|l'|a)(\w+)\s+(\w+)\b",
        lambda m: f"{m.group(2)} {m.group(1)}"
        if _is_adjective_noun(m.group(1), m.group(2)) else m.group(0),
        s
    )

    # Rule 2: Fix article-noun gender agreement
    feminine_nouns = (
        'voiture', 'maison', 'nuit', 'lune', 'rivière', 'banque', 'rive',
        'bouteille', 'porte', 'chaise', 'table', 'page', 'feuille', 'image'
    )
    masculine_nouns = (
        'chat', 'chien', 'garçon', 'homme', 'soleil', 'vent',
        'chemin', 'livre', 'pont', 'arbre', 'jardin', 'fleuve'
    )
    for noun in feminine_nouns:
        s = re.sub(r'\ble\s+' + noun + r'\b', 'la ' + noun, s)
    for noun in masculine_nouns:
        s = re.sub(r'\bla\s+' + noun + r'\b', 'le ' + noun, s)

    # Rule 2b: Fix adjective agreement before feminine noun: "grand maison" -> "grande maison"
    adj_feminine_pairs = [
        ('grand', 'maison'), ('petit', 'maison'), ('bon', 'maison'),
        ('grand', 'voiture'), ('petit', 'voiture'), ('bon', 'voiture'),
        ('grand', 'nuit'), ('petit', 'nuit'), ('grand', 'lune'),
        ('petit', 'lune'), ('grand', 'rivière'), ('petit', 'rivière'),
        ('grand', 'banque'), ('petit', 'banque')
    ]
    for adj, noun in adj_feminine_pairs:
        s = re.sub(r'\b' + adj + r'\s+' + noun + r'\b', adj + 'e ' + noun, s)

    # Rule 2c: Re-run article-noun gender agreement after adjective agreement
    for noun in feminine_nouns:
        s = re.sub(r'\ble\s+' + noun + r'\b', 'la ' + noun, s)
        s = re.sub(r'\ble\s+(\w+)\s+' + noun + r'\b', r'la \1 ' + noun, s)
    for noun in masculine_nouns:
        s = re.sub(r'\bla\s+' + noun + r'\b', 'le ' + noun, s)
        s = re.sub(r'\bla\s+(\w+)\s+' + noun + r'\b', r'le \1 ' + noun, s)

    # Rule 2d: "a" -> "un"/"une" based on next French noun gender
    feminine_french_nouns = (
        'voiture', 'maison', 'nuit', 'lune', 'rivière', 'banque',
        'bouteille', 'porte', 'chaise', 'table', 'page', 'feuille', 'image', 'pomme'
    )
    masculine_french_nouns = (
        'livre', 'chat', 'chien', 'garçon', 'homme', 'soleil', 'vent',
        'chemin', 'pont', 'arbre', 'jardin', 'fleuve'
    )
    # Rule 2d: fix double "a a" (verb "has" + article "a") before replacing single "a"
    for noun in feminine_french_nouns:
        s = re.sub(r'\ba a\s+' + noun + r'\b', 'a une ' + noun, s)
        s = re.sub(r'\ba a\s+(\w+)\s+' + noun + r'\b', r'a une \1 ' + noun, s)
    for noun in masculine_french_nouns:
        s = re.sub(r'\ba a\s+' + noun + r'\b', 'a un ' + noun, s)
        s = re.sub(r'\ba a\s+(\w+)\s+' + noun + r'\b', r'a un \1 ' + noun, s)

    # Rule 3: "de le" -> "du", "de les" -> "des"
    s = re.sub(r'\bde le\b', 'du', s)
    s = re.sub(r'\bde les\b', 'des', s)

    # Rule 4: "à le" -> "au", "à les" -> "aux"
    s = re.sub(r'\bà le\b', 'au', s)
    s = re.sub(r'\bà les\b', 'aux', s)

    # Rule 5: Fix article + noun spacing - "l' homme" -> "l'homme"
    s = re.sub(r"\bl' (\w+)", r"l'\1", s)

    # Rule 6: Move adverb after verb: "vite court" -> "court vite"
    s = re.sub(
        r'\b(vite|bien|mal|fort|doucement|lentement|souvent|toujours|jamais)\s+(\w+)\b',
        lambda m: f"{m.group(2)} {m.group(1)}" if _is_verb(m.group(2)) else m.group(0),
        s
    )

    # Rule 7: Ensure proper "je" -> "j'" before vowel
    s = re.sub(r"\bje ([aeiouàâäéèêëïîôöùûü])", r"j'\1", s)

    # Rule 8: Clean up multiple spaces
    s = re.sub(r'\s+', ' ', s).strip()

    return s


def _is_adjective_noun(word1, word2):
    """Heuristic: check if word1 is likely an adjective and word2 is a noun. # LAB04"""
    common_post_nouns_adjs = {
        'rouge', 'noir', 'noire', 'blanc', 'blanche', 'bleu', 'bleue',
        'vert', 'verte', 'jaune', 'gris', 'grise', 'froid', 'froide',
        'chaud', 'chaude', 'sombre'
    }
    if word1 in common_post_nouns_adjs:
        return True

    adj_endings = (
        'e', 's', 'te', 've', 'ue', 'lle', 'nne', 'ffe', 'sse', 'ite',
        'ive', 'ale', 'ile', 'ole', 'ure', 'aire', 'ere', 'oise', 'uise',
        'gue', 'que', 'che'
    )
    noun_endings = (
        'on', 'ment', 'tion', 'sion', 'eur', 'euse', 'teur', 'trice',
        'age', 'erie', 'oire', 'aille', 'euil', 'ueil', 'eil', 'ouil', 'ure'
    )

    is_adj = any(word1.endswith(e) for e in adj_endings) and not any(word1.endswith(e) for e in noun_endings)
    is_noun = any(word2.endswith(e) for e in noun_endings)
    return is_adj and is_noun


def _is_verb(word):
    """Heuristic: check if word is likely a verb. # LAB04"""
    verb_endings = (
        'e', 'es', 'ent', 'ons', 'ez', 'is', 'it', 'issons', 'issez', 'issent',
        'ai', 'as', 'a', 'ont', 'ais', 'ait', 'ions', 'iez', 'aient',
        'erai', 'eras', 'era', 'erons', 'erez', 'eront',
        'erais', 'erait', 'erions', 'eriez', 'eraient'
    )
    return any(word.endswith(e) for e in verb_endings)


def translate(sentence, verbose=False):
    """
    Full translation pipeline: clean -> spelling fix -> dictionary -> LM -> reorder rules.

    Args:
        sentence: English sentence to translate
        verbose: If True, print each step (used in demo)

    Returns:
        French translation string
    """
    # Step 1: Clean + Spelling Fix
    tokens = [fix_spelling(tok, _dictionary, max_distance=1) for tok in clean(sentence)]
    if verbose:
        print(f"1. Clean + Spelling: {tokens}")

    # Step 2: Word-by-word (baseline)
    wbw = translate_word_by_word(sentence)
    if verbose:
        print(f"2. Word-by-word: {wbw}")

    # Step 3: With LM disambiguation
    with_lm = translate_with_lm(sentence)
    if verbose:
        print(f"3. + LM: {with_lm}")

    # Step 4: With reorder rules
    final = apply_reorder_rules(with_lm)
    if verbose:
        print(f"4. + Rules: {final}")

    return final


if __name__ == "__main__":
    test = "the red car"
    print(f"Input: {test}")
    print(f"Output: {translate(test, verbose=True)}")
    print()
    test2 = "i sit on the bank of the river"
    print(f"Input: {test2}")
    print(f"Output: {translate(test2, verbose=True)}")