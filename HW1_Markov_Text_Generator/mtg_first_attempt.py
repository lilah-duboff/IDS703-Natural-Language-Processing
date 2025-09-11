# Provide some example applications of your function in both deterministic and stochastic modes, for a few sets of seed words and a few different n

import numpy as np
import random
import nltk
from collections import defaultdict

# nltk.download("gutenberg")
# nltk.download("punkt_tab")


# need to build in a way to back off from trigrams to bigrams etc
# otherwise won't pass the tests
# don't sum the probabilities, just back off to the lower ngram model
# if no ngram match, back off to unigram model


def finish_sentence(input, n, corpus, randomize=False, max_words=10):
    """
    Takes in:
    - input: list of starting words
    - n: maximum n-gram size to use
    - corpus: list of words from the training corpus
    - randomize: if True, selects words probabilistically; otherwise deterministic
    - max_words: maximum length of sentence to generate

    Returns:
    - full 10 token sentence
    """
    punctuation = [".", "?", "!"]
    sentence = input.copy()  # start with the given input words

    for _ in range(max_words - len(input)):
        context = sentence[-(n - 1) :] if n > 1 else []  # last n-1 words
        probs = next_word_probs(context, n, corpus)  # get probabilities for all words
        next_word = select_next_word(probs, randomize)  # choose next word
        sentence.append(next_word)

        # Stop if the last word is a sentence-ending punctuation
        if next_word in punctuation:
            break

    return sentence


# def ngram_counts(corpus, n):
#     counts = {}
#     for i in range(len(corpus) - n + 1):
#         ngram = tuple(corpus[i : i + n])
#         counts[ngram] = counts.get(ngram, 0) + 1
#         # print(counts)
#         # print(ngram)
#     return counts

_ngram_cache = {}


def ngram_counts(corpus, n):
    key = (tuple(corpus), n)
    if key in _ngram_cache:
        return _ngram_cache[key]
    counts = {}
    if n < 1:
        return counts
    for i in range(len(corpus) - n + 1):
        ngram = tuple(corpus[i : i + n])
        counts[ngram] = counts.get(ngram, 0) + 1
    _ngram_cache[key] = counts
    return counts


def stupid_backoff(word, context, corpus, n, alpha=0.4):
    # Stupid backoff (a=0.4) and no smoothing
    # takes care of the unigram case
    # sums the counts of all unigrams to get the total number of words in the corpus
    # then divides the count of the target word by the total number of words to get the probability
    if n <= 1:
        unigram_counts = ngram_counts(corpus, 1)
        total = sum(unigram_counts.values())
        return unigram_counts.get((word,), 0) / total if total > 0 else 0

    if n <= 0:
        return 0

    # now we call the ngram_counts function to get the n-gram and (n-1)-gram
    # which is just the word before the target word
    # so for example if n=3 and the full ngram is ["I", "love", "nlp"], the n-1-gram is ["I", "love"]
    ngram_dict = ngram_counts(corpus, n)
    n_minus1_dict = ngram_counts(corpus, n - 1)
    ngram = tuple(context[-(n - 1) :] + [word])
    n_minus1 = tuple(context[-(n - 1) :])

    # if the ngram exists then it finds the frequency of the ngram and divides it by the frequency of the n-1-gram
    # if it doesn't exist it backs off to the (n-1)-gram model and multiplies the result by alpha
    if (
        ngram in ngram_dict
        and n_minus1 in n_minus1_dict
        and n_minus1_dict[n_minus1] > 0
    ):
        return ngram_dict[ngram] / n_minus1_dict[n_minus1]
    else:
        # Only back off if n > 1
        return alpha * stupid_backoff(word, context, corpus, n - 1, alpha)



def next_word_probs(context, n, corpus, alpha=0.4):
    # returns probabilities for all candidate next words given context words
    vocabulary = set(corpus)
    probs = {}
    for word in vocabulary:
        probs[word] = stupid_backoff(word, context, corpus, n, alpha)
    return probs


def select_next_word(probs, randomize=True):
    # selects the next word based on the probabilities given, and whether or not to randomize
    if randomize:
        # two dictionaries, one for words and one for weights
        words = []
        weights = []
        # iterate through and append each to the respective lists
        for word, prob in probs.items():
            words.append(word)
            weights.append(prob)
        # Choose at each step the single most probable next token. When multiple tokens are equally probable, choose the one that is first alphabetically
        # If randomize = True, draw the next word randomly
        if sum(weights) == 0:
            return random.choice(words)
        return random.choices(words, weights=weights, k=1)[0]
    else:
        # If randomize = False, generator should be deterministic
        best_word = None
        best_prob = -1
        for word, prob in probs.items():
            if prob > best_prob:
                best_prob = prob
                best_word = word
            if best_word is None:
                # fallback if all probs are zero
                best_word = sorted(probs.keys())[0]
        return best_word
    
if __name__ == "__main__":
    corpus = nltk.word_tokenize(
        nltk.corpus.gutenberg.raw("austen-sense.txt").lower()
    )
    sentence = ['she', 'was', 'not'] 
    n = 3 
    randomize = True
    result = finish_sentence(sentence, n, corpus, randomize)
    print(result)


# test_cases = [
#     # some test cases for the assigment
#     (["she", "was", "not"], 3, austen_sense, False, "austen-sense"),
#     (["she", "was", "not"], 1, austen_sense, False, "austen-sense"),
#     (["robot"], 3, austen_sense, False, "austen-sense"),
#     (["robot"], 2, austen_sense, False, "austen-sense"),
#     # Other cases (the same as first, but using randomize = True)
#     (["she", "was", "not"], 3, austen_sense, True, "austen-sense"),
#     (["robot"], 2, austen_sense, True, "austen-sense"),
#     # Other cases with zen of python
#     (["C++", "Python"], 2, zen_of_python, False, "zen_of_python"),
#     (["easy"], 2, zen_of_python, True, "zen_of_python"),
#     (["never", "is"], 1, zen_of_python, True, "zen_of_python"),]
