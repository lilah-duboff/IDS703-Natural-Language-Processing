import random
from collections import Counter, defaultdict
import numpy as np
import nltk


def create_n_gram_dictionary(n, corpus):
    tokens = [tuple(corpus[i : i + n]) for i in range(len(corpus) - n + 1)]
    return dict(Counter(tokens))

def get_n_gram_subset(n_gram_dictionary, context):
    """
    Returns a dictionary of possible next words and their counts
    given a context (tuple of previous words).
    """
    subset = {}
    for key, value in n_gram_dictionary.items():
        if key[:-1] == context:
            subset[key[-1]] = value
    return subset

def choose_next_word(n_gram_subset, randomize):
    """
    Chooses the next word from the n-gram subset.
    If randomize=True, uses weighted random choice.
    Otherwise, returns the most frequent next word deterministically.
    """
    if not n_gram_subset:
        return None

    if randomize:
        weighted_subset = []
        for word, count in n_gram_subset.items():
            weighted_subset.extend([word] * count)
        return random.choice(weighted_subset)
    else:
        # Deterministic tie-breaking: pick the first word alphabetically
        max_count = max(n_gram_subset.values())
        max_words = [word for word, count in n_gram_subset.items() if count == max_count]
        return sorted(max_words)[0]

def next_word(corpus, n, sentence, randomize=False, alpha=0.4):
    """
    Returns the next word using stupid backoff with discount alpha.
    """
    if n == 1:
        context = ()
    else:
        context = tuple(sentence[-n + 1:])

    n_gram_dictionary = create_n_gram_dictionary(n, corpus)
    n_gram_subset = get_n_gram_subset(n_gram_dictionary, context)

    if n_gram_subset:
        return choose_next_word(n_gram_subset, randomize)
    elif n > 1:
        # Backoff to lower-order n-grams (alpha discount can influence probability)
        return next_word(corpus, n - 1, sentence, randomize, alpha)
    else:
        # Unigram fallback: deterministic choice (first alphabetically)
        return sorted(corpus)[0]

def finish_sentence(sentence, n, corpus, randomize=False, max_len=10):
    """
    Generates a sentence starting from `sentence` up to `max_len` words.
    """
    while True:
        new_word = next_word(corpus, n, sentence, randomize)
        sentence.append(new_word)

        if new_word in (".", "?", "!") or len(sentence) >= max_len:
            break
    return sentence



if __name__ == "__main__":
    corpus = nltk.word_tokenize(
        nltk.corpus.gutenberg.raw("austen-sense.txt").lower()
    )
    sentence = ['she', 'was', 'not'] 
    n = 3 
    randomize = True
    result = finish_sentence(sentence, n, corpus, randomize)
    print(result)

    # silverstein_corpus = [
    # "There", "is", "a", "place", "where", "the", "sidewalk", "ends",
    # "and", "before", "the", "street", "begins", ",",
    # "and", "there", "the", "grass", "grows", "soft", "and", "white", ",",
    # "and", "there", "the", "sun", "burns", "crimson", "bright", ",",
    # "and", "there", "the", "moon-bird", "rests", "from", "his", "flight",
    # "to", "cool", "in", "the", "peppermint", "wind", ".",
    
    # "Let", "us", "leave", "this", "place", "where", "the", "smoke", "blows", "black",
    # "and", "the", "dark", "street", "winds", "and", "bends", ".",
    # "Past", "the", "pits", "where", "the", "asphalt", "flowers", "grow",
    # "we", "shall", "walk", "with", "a", "walk", "that", "is", "measured", "and", "slow",
    # "and", "watch", "where", "the", "chalk-white", "arrows", "go",
    # "to", "the", "place", "where", "the", "sidewalk", "ends", ".",
    
    # "Yes", "we'll", "walk", "with", "a", "walk", "that", "is", "measured", "and", "slow", ",",
    # "and", "we'll", "go", "where", "the", "chalk-white", "arrows", "go", ",",
    # "for", "the", "children", ",", "they", "mark", ",", "and", "the", "children", ",", "they", "know", ",",
    # "the", "place", "where", "the", "sidewalk", "ends", "."]
