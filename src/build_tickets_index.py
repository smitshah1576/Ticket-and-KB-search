# Embed the train tickets and store them in ChromaDB.
# Run from the project root: python -m src.build_tickets_index
import chromadb
import pandas as pd

from src.config import CHROMA_DIR, DATA_DIR, EMB_DIR
from src.embed import embed_cached

train = pd.read_parquet(DATA_DIR / "train.parquet")
vecs = embed_cached(train["full_text"].tolist(), EMB_DIR / "train_full.npy")

# Chroma metadata must be single values, so the tags become one string
tag_cols = [f"tag_{i}" for i in range(1, 10)]
train["tags"] = train[tag_cols].apply(lambda row: "|".join(row.dropna()), axis=1)
metadatas = train[["subject", "answer", "queue", "type", "priority", "tags"]].to_dict("records")

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
if "tickets" in [c.name for c in client.list_collections()]:
    client.delete_collection("tickets")  # rebuild from scratch
tickets = client.create_collection("tickets", configuration={"hnsw": {"space": "cosine"}})

tickets.add(
    ids=train["id"].astype(str).tolist(),
    embeddings=vecs,
    documents=train["full_text"].tolist(),
    metadatas=metadatas,
)
print("tickets:", tickets.count())
