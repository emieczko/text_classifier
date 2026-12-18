import numpy as np
from scipy.sparse import csr_matrix


def document_frequency(documents: list[list[str]]) -> dict[str, int]:
    """calculates the document frequency from a list of tokenized documents"""
    df = {}

    for document in documents:
        for word in set(document):
            df[word] = df.get(word, 0) + 1
            
    return df


def build_vocabulary(df: dict[str, int], min_df: int = 2) -> dict[str, int]:
    """builds a dictionary for a vocabulary meeting a minimum df"""
    vocab = {}

    for word, freq in sorted(df.items()):
        if freq >= min_df:
            vocab[word] = len(vocab)

    return vocab


def compute_idf(df: dict[str, int], vocab: dict[str, int], num_docs: int) -> np.ndarray:
    """finds the idf from a document frequency, vocab, and document count"""
    arr = np.zeros(len(vocab))

    for word, index in vocab.items():
        token_df = df[word]
        arr[index] = np.log(num_docs/token_df)

    return arr


def compute_tf(document: list[str], vocab: dict[str, int]) -> dict[int, int]:
    """finds the tf given a document and vocab"""
    tf = {}

    for token in document:
        index = vocab.get(token)
        if index is not None:
            tf[index] = tf.get(index, 0) + 1

    return tf


def compute_tfidf(tf: dict[int, int], idf: np.ndarray) -> dict[int, float]:
    """finds the tf-idf given both tf and idf"""
    tfidf = {}

    for index, freq in tf.items():
        weight = freq * idf[index]
        if weight != 0:
            tfidf[index] = weight

    return tfidf


def l2_normalize(vector: dict[int, float]) -> dict[int, float]:
    """returns an l2-normalized sparse vector"""
    magnitude = np.sqrt(sum(val**2 for val in vector.values()))

    if magnitude == 0:
        return {}
    
    return {index: weight / magnitude for index, weight in vector.items()}


def build_matrix(documents: list[list[str]], vocab: dict[str, int], idf: np.ndarray) -> csr_matrix:
    data, indices = [], []
    indptr = [0]

    for document in documents:
        normalized = l2_normalize(compute_tfidf(compute_tf(document, vocab), idf))

        for index, weight in sorted(normalized.items()):
            indices.append(index)
            data.append(weight)

        indptr.append(len(data))

    return csr_matrix((data, indices, indptr), shape=(len(documents), len(vocab)))


def fit(documents: list[list[str]], min_df: int = 2) -> tuple[dict[str, int], np.ndarray]:
    df = document_frequency(documents)
    vocab = build_vocabulary(df, min_df)
    idf = compute_idf(df, vocab, len(documents))
    return (vocab, idf)