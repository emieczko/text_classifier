import re


def tokenize(text: str) -> list[str]:
    """tokenizes a string using word-level tokenization"""
    # temporarily using word-level for tf-idf
    # will switch this to sub-word when doing feed-forward
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text)