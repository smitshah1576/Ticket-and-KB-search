
import chromadb

from src.config import CHROMA_DIR
from src.embed import embed

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
COLLECTIONS = {"tickets": client.get_collection("tickets"), "kb": client.get_collection("kb_articles")}
SCOPES = {"all": ["tickets", "kb"], "tickets": ["tickets"], "kb": ["kb"]}


def query_collection(source, query_vec, k):
    res = COLLECTIONS[source].query(query_embeddings=query_vec, n_results=k)
    # Chroma returns one list per query; we send one query, so take index 0
    ids = res["ids"][0]
    distances = res["distances"][0]
    metadatas = res["metadatas"][0]
    documents = res["documents"][0]

    results = []
    for i in range(len(ids)):
        result = {
            "id": ids[i],
            "source": source,
            "similarity": 1 - distances[i],
            # subject + body for a ticket, the full article for a KB entry
            "document": documents[i],
        }
        result.update(metadatas[i])  # add subject/title, queue, tags, ...
        results.append(result)
    return results


def get_similarity(result):
    return result["similarity"]


def search(query, scope="all", k=5):
    """Search tickets, KB articles, or both.

    The scope is a pre-filter: it picks which collections are searched before any
    similarity is computed, so "kb" never returns a ticket and vice versa.
    With "all", both are searched and the top k are merged by similarity
    (same embedding model and cosine space, so the scores are comparable).
    """
    if scope not in SCOPES:
        raise ValueError("scope must be one of all, tickets, kb; got " + str(scope))
    query_vec = embed([query])

    results = []
    for source in SCOPES[scope]:
        results.extend(query_collection(source, query_vec, k))

    results.sort(key=get_similarity, reverse=True)  # most similar first
    return results[:k]


def search_tickets(query, k=5):
    return search(query, scope="tickets", k=k)


def search_kb(query, k=5):
    return search(query, scope="kb", k=k)
