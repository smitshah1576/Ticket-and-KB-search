import numpy as np
import ollama

from src.config import EMBED_MODEL


def embed(texts):
    vecs = []
    for i in range(0, len(texts), 32):  # send 32 texts per call
        r = ollama.embed(model=EMBED_MODEL, input=texts[i:i + 32])
        vecs.extend(r["embeddings"])
    vecs = np.array(vecs)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # now dot product = cosine


def embed_cached(texts, path):
    if path.exists():
        return np.load(path)  # cached: never embed twice
    vecs = embed(texts)
    np.save(path, vecs)
    return vecs
