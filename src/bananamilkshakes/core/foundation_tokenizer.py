"""M37 byte-BPE tokenizer used by the frozen foundation."""

import json
import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

BOS = 0
PAD = 1
UNK = 2


@dataclass(frozen=True)
class FoundationTokenizer:
    merges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if self.vocab_size != 467 or len(set(self.merges)) != len(self.merges):
            raise ValueError("Expected the 467-token M37 BPE vocabulary")
        for token, pair in enumerate(self.merges, start=259):
            if len(pair) != 2 or any(
                type(item) is not int or not 3 <= item < token for item in pair
            ):
                raise ValueError("Invalid M37 BPE merge")

    @classmethod
    def load(cls, path):
        bpe = json.loads(Path(path).read_text(encoding="utf-8"))["bpe"]
        if bpe["kind"] != "bpe":
            raise ValueError("Expected a byte-BPE tokenizer")
        return cls(tuple(tuple(pair) for pair in bpe["merges"]))

    @property
    def vocab_size(self):
        return 259 + len(self.merges)

    def encode(self, text):
        ranks = {pair: token for token, pair in enumerate(self.merges, start=259)}
        result = []
        for piece in re.findall(r"\w+|\s+|[^\w\s]", text):
            tokens = [byte + 3 for byte in piece.encode()]
            while candidates := [
                (ranks[pair], pair) for pair in pairwise(tokens) if pair in ranks
            ]:
                token, pair = min(candidates)
                merged = []
                index = 0
                while index < len(tokens):
                    if tuple(tokens[index : index + 2]) == pair:
                        merged.append(token)
                        index += 2
                    else:
                        merged.append(tokens[index])
                        index += 1
                tokens = merged
            result.extend(tokens)
        return result

    def decode(self, ids):
        payload = [b"", b"", "�".encode()] + [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            payload.append(payload[left] + payload[right])
        parts = []
        for token in ids:
            if not 0 <= token < self.vocab_size:
                raise ValueError(f"Token out of range: {token}")
            parts.append(payload[token])
        return b"".join(parts).decode()
