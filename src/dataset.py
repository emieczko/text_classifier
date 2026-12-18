from pathlib import Path


def load_tweeteval(split: str) -> list[tuple[str, int]]:
    split = split.lower()
    if split not in ("test", "train", "val"):
        raise ValueError(f"invalid dataset split: {split}")

    project_dir = Path(__file__).resolve().parent.parent #/text_classifier
    data_dir = project_dir / "data" / "sentiment"

    text_file = data_dir / f"{split}_text.txt"
    labels_file = data_dir / f"{split}_labels.txt"

    with open(text_file, "r", encoding="utf-8") as f:
        texts = f.read().splitlines()

    with open(labels_file, "r", encoding="utf-8") as f:
        labels = f.read().splitlines()

    if len(texts) != len(labels):
        raise ValueError(f"texts and labels dont match: {len(texts)} vs {len(labels)}")

    labels = [int(x) for x in labels]

    return list(zip(texts, labels))

if __name__ == "__main__":
    data = load_tweeteval("train")

    print(len(data))
    print(data[:5])
    print(type(data[0][0]))
    print(type(data[0][1]))