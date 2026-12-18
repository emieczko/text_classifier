import numpy as np
from dataset import load_tweeteval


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


if __name__ == "__main__":
    data = load_tweeteval("train")

    counts = class_distribution(data)

    total = len(data)

    print(f"Negative: {counts[0] / total:.2%}")
    print(f"Neutral: {counts[1] / total:.2%}")
    print(f"Positive: {counts[2] / total:.2%}")

    lengths = sentence_lengths(data)

    print(f"Shortest tweet: {data[np.argmin(lengths)]}")
    print(f"Longest tweet: {data[np.argmax(lengths)]}")
    print(f"Mean length: {np.mean(lengths):.2f}")
    print(f"Median length: {np.median(lengths):.2f}")
    print(f"Standard deviation: {np.std(lengths):.2f}")
    print(f"95th percentile: {np.percentile(lengths, 95):.2f}")
    print(f"99th percentile: {np.percentile(lengths, 99):.2f}")

    frequencies = word_frequencies(data)

    print(f"Total tokens: {sum(frequencies.values())}")
    print(f"Vocab size: {len(frequencies)}")
    t20 = sorted(frequencies.items(), key = lambda x: x[1], reverse=True)[:20]
    print(f"Top 20 words: {', '.join(word for word, _ in t20)}")
    single_count = len([key for key, val in frequencies.items() if val == 1])
    print(f"Number of single-count words: {single_count}")
    print(f"Percentage of single-count words: {single_count / len(frequencies):.2%}")