# Ticket similarity search.
# Run from the project root:
#   python -m src.search 817                                (a test ticket id: its subject + body is the query)
#   python -m src.search "printer won't connect to Wi-Fi"   (any text)
import sys

import chromadb
import pandas as pd

from src.config import CHROMA_DIR, DATA_DIR
from src.embed import embed

tickets = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection("tickets")


def search_tickets(query, k=5):
    res = tickets.query(query_embeddings=embed([query]), n_results=k)
    results = []
    for id, dist, meta in zip(res["ids"][0], res["distances"][0], res["metadatas"][0]):
        results.append({"id": id, "similarity": 1 - dist, **meta})
    return results


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg.isdigit():
        test = pd.read_parquet(DATA_DIR / "test.parquet").set_index("id")
        query = test.loc[int(arg), "full_text"]
    else:
        query = arg
    print("Query:", query[:100], "\n")

    for r in search_tickets(query):
        print(f"{r['similarity']:.3f}  {r['id']}  [{r['queue']}]  {r['subject']}")
