"""Markov Text Generator.

Patrick Wang, 2024

Resources:
Jelinek 1985 "Markov Source Modeling of Text Generation"
"""

import csv
import nltk

from mtg import finish_sentence


def test_generator():
    """Test Markov text generator."""
    corpus = tuple(
        nltk.word_tokenize(nltk.corpus.gutenberg.raw("austen-sense.txt").lower())
    )

    with open("HW1_Markov_Text_Generator/test_examples.csv") as csvfile:
        csvreader = csv.DictReader(csvfile, delimiter=",")
        for row in csvreader:
            words = finish_sentence(
                row["input"].split(" "),
                int(row["n"]),
                corpus,
                randomize=False,
            )
            print(f"input: {row['input']} (n={row['n']})")
            print(f"output: {' '.join(words)}")
            assert words == row["output"].split(" ")

sentence = ['she', 'was', 'not'] 
n = 3 
corpus = nltk.word_tokenize( 
    nltk.corpus.gutenberg.raw('austen-sense.txt').lower() 
) 
randomize = False
#result should be: ['she', 'was', 'not', 'in', 'the', 'world', ',', 'and', 'the', 'two']

if __name__ == "__main__":
    test_generator()


