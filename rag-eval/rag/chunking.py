import os
from .text import sentences


def load_docs(folder: str) -> dict:
    return {os.path.splitext(f)[0]: open(os.path.join(folder, f), encoding="utf-8").read()
            for f in sorted(os.listdir(folder)) if f.endswith(".md")}


def chunk_docs(docs: dict, size: int = 3, overlap: int = 1) -> list:
    """Sliding window over sentences. Returns [{'doc','idx','text'}]."""
    assert 0 <= overlap < size
    chunks = []
    for doc, text in docs.items():
        sents, step, i, n = sentences(text), size - overlap, 0, 0
        while i < len(sents):
            chunks.append({"doc": doc, "idx": n, "text": " ".join(sents[i:i + size])})
            n += 1
            if i + size >= len(sents):
                break
            i += step
    return chunks
