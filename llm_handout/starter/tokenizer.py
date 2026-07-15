"""Lossless UTF-8 tokenizer with trained characters plus byte fallback.

Known corpus characters are encoded as one token, which helps the Hindi
sections use context more efficiently than raw UTF-8 bytes. Unknown characters
fall back to their UTF-8 bytes, so decode(encode(text)) is exact for arbitrary
text.
"""
import json
from pathlib import Path


TOKENIZER_FILE = Path(__file__).with_name("tokenizer.json")


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "byte"}, f)


class CharByteTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.byte_offset = len(self.chars)
        self.vocab_size = self.byte_offset + 256
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}

    def encode(self, text):
        ids = []
        for ch in text:
            token = self.stoi.get(ch)
            if token is None:
                ids.extend(self.byte_offset + b for b in ch.encode("utf-8"))
            else:
                ids.append(token)
        return ids

    def decode(self, ids):
        pieces = []
        pending = bytearray()
        for token in ids:
            if 0 <= token < self.byte_offset:
                if pending:
                    pieces.append(pending.decode("utf-8", errors="strict"))
                    pending.clear()
                pieces.append(self.chars[token])
            else:
                pending.append(token - self.byte_offset)
        if pending:
            pieces.append(pending.decode("utf-8", errors="strict"))
        return "".join(pieces)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "char_byte", "chars": self.chars}, f,
                      ensure_ascii=False)


def train_from_text(text):
    return CharByteTokenizer(sorted(set(text)))


def load(path=None):
    """Return the tokenizer used by train.py and evaluate.py."""
    path = Path(path) if path is not None else TOKENIZER_FILE
    if path.exists():
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        if obj.get("type") == "char_byte":
            return CharByteTokenizer(obj["chars"])
    return ByteTokenizer()
