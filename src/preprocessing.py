import re
import unicodedata


def decode_unicode(match: re.Match[str]) -> str:
    """decodes a 4-digit unicode escape sequence"""
    code_point = int(match.group(1), 16)

    if 0xD800 <= code_point <= 0xDFFF:
        return match.group()

    return chr(code_point)


def normalize_text(text: str) -> str:
    """returns a normalization version of a sentence"""
    text = re.sub(r"\\u([0-9a-fA-F]{4})", decode_unicode, text)
    text = text.lower()
    text = unicodedata.normalize("NFC", text)
    text = text.replace("‘", "'").replace("’", "'").replace("“", "\"").replace("”", "\"")
    return " ".join(text.split())


def clean_tweet(text: str) -> str:
    """takes a sentence as input and returns a twitter-specific normalized version (i.e. no @'s, #'s, etc.)"""
    text = re.sub(r"\@user\b", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    return " ".join(text.split())