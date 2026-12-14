# Classify every test ticket and compare with its labels.
# Run from the project root: python -m src.eval_classify
import json

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.search import search

from src.classify import CATEGORIES, QUEUES, TYPE_MAP, classify
from src.config import DATA_DIR

TAG_COLUMNS = ["tag_1", "tag_2", "tag_3", "tag_4", "tag_5", "tag_6", "tag_7", "tag_8", "tag_9"]
OUT_FILE = DATA_DIR / "test_classified.jsonl"
RAG_OUT_FILE = DATA_DIR / "test_classified_rag.jsonl"


def category_is_correct(category, row):
    # The dataset has no category column, so a category counts as correct when it is one
    # of the ticket's tags. "Other" is correct when none of the ticket's tags is a category.
    tags = [row[column] for column in TAG_COLUMNS if isinstance(row[column], str)]
    if category == "Other":
        known = [tag for tag in tags if tag in CATEGORIES]
        return len(known) == 0
    return category in tags


def print_report(name, truth, predicted, labels):
    print("\n=== " + name + " ===")
    print("Accuracy: %.3f" % accuracy_score(truth, predicted))
    print(classification_report(truth, predicted, labels=labels, zero_division=0))


def print_confusion(truth, predicted, labels):
    matrix = confusion_matrix(truth, predicted, labels=labels)
    table = pd.DataFrame(matrix, index=labels, columns=labels)
    print("Rows = true queue, columns = predicted queue")
    print(table.to_string())

def retrieve_similar_tickets(query):
    return search(query, "tickets", 3)


if __name__ == "__main__":
    test = pd.read_parquet(DATA_DIR / "test.parquet")

    rows = []
    for number, (index, row) in enumerate(test.iterrows(), start=1):
        similar_tickets = retrieve_similar_tickets(row["full_text"])
        result = classify(row["full_text"], similar_tickets)
        record = result.model_dump()
        record["id"] = int(row["id"])
        record["true_type"] = TYPE_MAP[row["type"]]
        record["true_priority"] = row["priority"]
        record["true_queue"] = row["queue"]
        record["category_correct"] = category_is_correct(result.category, row)
        rows.append(record)
        if number % 10 == 0:
            print(number, "/", len(test), "classified")

    with open(RAG_OUT_FILE, "w", encoding="utf-8") as file:
        for record in rows:
            file.write(json.dumps(record) + "\n")
    print("Predictions saved to", RAG_OUT_FILE)

    results = pd.DataFrame(rows)
    print_report("Type", results["true_type"], results["ticket_type"], ["Incident", "Service Request"])
    print_report("Priority", results["true_priority"], results["priority"], ["high", "medium", "low"])
    print_report("Queue", results["true_queue"], results["queue"], QUEUES)
    print_confusion(results["true_queue"], results["queue"], QUEUES)

    print("\n=== Category ===")
    print("Correct (predicted category is one of the ticket's tags): %.3f" % results["category_correct"].mean())
    print(results["category"].value_counts().to_string())
