import re

import numpy as np
from dataset import load_tweeteval
from preprocessing import clean_tweet, normalize_text


def class_distribution(data: list[tuple[str, int]]) -> dict[int, int]:
    """returns the distribution of negative, neutral, and positive counts"""
    counts = {0: 0, 1: 0, 2: 0}

    for _, label in data:
        counts[label] += 1

    return counts


def sentence_lengths(data: list[tuple[str, int]]) -> list[int]:
    """returns the word count of each tweet"""
    return [len(x.split()) for x, _ in data]


def word_frequencies(data: list[tuple[str, int]]) -> dict[str, int]:
    """returns the words and their total frequencies """
    frequencies = {}

    for text, _ in data: 
        for word in text.split():
            frequencies[word] = frequencies.get(word, 0) + 1

    return frequencies 


def unicode_frequencies(data: list[tuple[str, int]]) -> dict[str, int]:
    """returns escaped unicode characters and their frequencies"""
    frequencies = {}

    for text, _ in data:
        for escape in re.findall(r"\\u[0-9a-fA-F]{4}", text):
            frequencies[escape] = frequencies.get(escape, 0) + 1
            
    return frequencies


if __name__ == "__main__":
    data = load_tweeteval("train")

    counts = class_distribution(data)

    total = len(data)
    print("--- Class Distribution ---")
    print(f"Negative: {counts[0] / total:.2%}")
    print(f"Neutral: {counts[1] / total:.2%}")
    print(f"Positive: {counts[2] / total:.2%}")

    lengths = sentence_lengths(data)

    print("\n---Sentence Length Data ---")
    print(f"Shortest tweet: {data[np.argmin(lengths)]}")
    print(f"Longest tweet: {data[np.argmax(lengths)]}")
    print(f"Mean length: {np.mean(lengths):.2f}")
    print(f"Median length: {np.median(lengths):.2f}")
    print(f"Standard deviation: {np.std(lengths):.2f}")
    print(f"95th percentile: {np.percentile(lengths, 95):.2f}")
    print(f"99th percentile: {np.percentile(lengths, 99):.2f}")

    frequencies = word_frequencies(data)

    print("\n---Word Frequency Data ---")
    print(f"Total tokens: {sum(frequencies.values())}")
    print(f"Vocab size: {len(frequencies)}")
    t20 = sorted(frequencies.items(), key = lambda x: x[1], reverse=True)[:20]
    print(f"Top 20 words: {', '.join(word for word, _ in t20)}")
    single_count = len([key for key, val in frequencies.items() if val == 1])
    print(f"Number of single-count words: {single_count}")
    print(f"Percentage of single-count words: {single_count / len(frequencies):.2%}")

    normalized_data = [(normalize_text(text), label) for text, label in data]
    normalized_freq = word_frequencies(normalized_data)

    normalized_vocab = len(normalized_freq)
    normalized_single = sum(1 for val in normalized_freq.values() if val == 1)

    print("\n--- Normalized Data ---")
    print(f"Total tokens: {sum(normalized_freq.values())}")
    print(f"Vocab size: {normalized_vocab}")
    print(f"Single-count words: {normalized_single}")
    print(f"Percentage of single-count words: {normalized_single / normalized_vocab:.2%}")
    print(f"Vocabulary reduction: {1 - normalized_vocab / len(frequencies):.2%}")
    print(f"Single-count reduction: {1 - normalized_single / single_count:.2%}")

    cleaned_data = [(clean_tweet(text), label) for text, label in normalized_data]
    cleaned_freq = word_frequencies(cleaned_data)

    cleaned_vocab = len(cleaned_freq)
    cleaned_single = sum(1 for val in cleaned_freq.values() if val == 1)
    empty_tweets = sum(not text for text, _ in cleaned_data)

    print("\n--- Twitter Preprocessing Data ---")
    print(f"Total tokens: {sum(cleaned_freq.values()):,}")
    print(f"Vocab size: {cleaned_vocab:,}")
    print(f"Single-count words: {cleaned_single:,}")
    print(f"Percentage of single-count words: {cleaned_single / cleaned_vocab:.2%}")
    print(f"Vocabulary reduction from original: {1 - cleaned_vocab / len(frequencies):.2%}")
    print(f"Vocabulary reduction from normalized: {1 - cleaned_vocab / normalized_vocab:.2%}")
    print(f"Empty tweets: {empty_tweets}")
    print(f"Remaining @user tokens: {cleaned_freq.get('@user', 0)}")