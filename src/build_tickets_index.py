# Embed the train tickets and store them in ChromaDB.
# Run from the project root: python -m src.build_tickets_index
import chromadb
import pandas as pd

from src.config import CHROMA_DIR, DATA_DIR, EMB_DIR
from src.embed import embed_cached


train = pd.read_parquet(DATA_DIR / "train.parquet")
vecs = embed_cached(train["full_text"].tolist(), EMB_DIR / "train_full.npy")
vecs2 = embed_cached(train["title_text"].tolist(), EMB_DIR / "train_title.npy")

# Chroma metadata must be single values, so the tags (tag_1 ... tag_9) become one string
tag_cols = ["tag_" + str(i) for i in range(1, 10)]


def join_tags(row):
    return "|".join(row.dropna())


train["tags"] = train[tag_cols].apply(join_tags, axis=1)

metadatas = train[["subject", "answer", "queue", "type", "priority", "tags"]].to_dict("records")

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
existing = [collection.name for collection in client.list_collections()]
if "tickets" in existing:
    client.delete_collection("tickets")  # rebuild from scratch
tickets = client.create_collection("tickets", configuration={"hnsw": {"space": "cosine"}})

if "tickets2" in existing:
    client.delete_collection("tickets2")
tickets2 = client.create_collection("tickets2", configuration={"hnsw": {"space": "cosine"}})

tickets.add(
    ids=train["id"].astype(str).tolist(),
    embeddings=vecs,
    documents=train["full_text"].tolist(),
    metadatas=metadatas,
)
tickets2.add(
    ids=train["id"].astype(str).tolist(),
    embeddings=vecs2,
    documents=train["full_text"].tolist(),
    metadatas=metadatas,
)
print("tickets:", tickets.count())
print("tickets2:", tickets2.count())
