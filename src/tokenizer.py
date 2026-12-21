import re


def tokenize(text: str) -> list[str]:
    """tokenizes a string using word-level tokenization"""
    # temporarily using word-level for tf-idf
    # will switch this to sub-word when doing feed-forward
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text)


def generate_ngrams(tokens: list[str], n: int) -> list[str]:
    """allows for a sliding-window tokenization over a list of tokens"""
    if n < 1: raise ValueError("an n-gram must contain at least one token")

    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def extract_features(tokens: list[str], ngram_range: tuple[int, int] = (1, 1)) -> list[str]:
    """returns a feature list for an inclusive range of ngram sies"""
    min_n, max_n = ngram_range
    if min_n < 1 or max_n < min_n: raise ValueError("ngram range bounds invalid")

    features = []

    for n in range(min_n, max_n+1):
        features.extend(generate_ngrams(tokens, n))

    return features