# Embed the KB articles and store them in ChromaDB.
# Run from the project root: python -m src.build_kb_index
import json

import chromadb

from src.config import CHROMA_DIR, DATA_DIR, EMB_DIR
from src.embed import embed_cached

# Read the articles: one JSON object per line
with open(DATA_DIR / "kb_articles.jsonl", encoding="utf-8") as f:
    articles = [json.loads(line) for line in f if line.strip() != ""]


def problem_text(article):
    # What gets embedded: the problem side of the article (title, symptoms, cause),
    # because queries are ticket-like problem descriptions, not fixes
    lines = [article["title"]] + article["symptoms"] + [article["cause"]]
    return "\n".join(lines)


def full_text(article):
    # Stored as the document so a result can be shown in full
    text = article["title"] + "\n\nSymptoms:\n"
    for symptom in article["symptoms"]:
        text += "- " + symptom + "\n"
    text += "\nCause: " + article["cause"] + "\n\nSteps:\n"
    number = 1
    for step in article["steps"]:
        text += str(number) + ". " + step + "\n"
        number += 1
    text += "\nEscalate when: " + article["escalate_when"]
    return text


ids = []
problem_texts = []
documents = []
metadatas = []
for article in articles:
    ids.append(article["kb_id"])
    problem_texts.append(problem_text(article))
    documents.append(full_text(article))

    # Chroma metadata must be single values, so lists become one string
    ticket_ids = [str(ticket_id) for ticket_id in article["source_ticket_ids"]]
    metadatas.append({
        "title": article["title"],
        "queue": article["queue"],
        "tags": "|".join(article["tags"]),
        "source_ticket_ids": "|".join(ticket_ids),
    })

vecs2 = embed_cached(problem_texts, EMB_DIR / "kb_problem.npy")
vecs = embed_cached(documents, EMB_DIR / "kb_full.npy")

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
existing = [collection.name for collection in client.list_collections()]

if "kb_articles2" in existing:
    client.delete_collection("kb_articles2")  # rebuild from scratch
kb_problem = client.create_collection("kb_articles2", configuration={"hnsw": {"space": "cosine"}})

if "kb_articles" in existing:
    client.delete_collection("kb_articles")  # rebuild from scratch
kb_full = client.create_collection("kb_articles", configuration={"hnsw": {"space": "cosine"}})

kb_problem.add(ids=ids, embeddings=vecs2, documents=documents, metadatas=metadatas)
print("kb_problem:", kb_problem.count())
kb_full.add(ids=ids, embeddings=vecs, documents=documents, metadatas=metadatas)
print("kb_full:", kb_full.count())
