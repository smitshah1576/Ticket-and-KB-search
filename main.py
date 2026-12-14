# Interactive classification and search over tickets and KB articles.
import pandas as pd

from src.classify import classify
from src.config import DATA_DIR, LLM_MODEL
from src.resolve import resolve
from src.search import SCOPES, search


def ask_query():
    test = pd.read_parquet(DATA_DIR / "test.parquet").set_index("id")
    examples = [str(i) for i in test.index[:5]]
    print(len(test), "test tickets, for example ids: " + ", ".join(examples))
    while True:
        text = input("Query (any text, or a test ticket id): ").strip()
        if text == "":
            continue
        if not text.isdigit():
            return text
        if int(text) in test.index:
            return test.loc[int(text), "full_text"]
        print("No test ticket with id " + text + ".")


def ask_scope():
    while True:
        scope = input("Search in all/tickets/tickets2/kb/kb2 [all]: ").strip().lower()
        if scope == "":
            scope = "all"
        if scope in SCOPES:
            return scope
        print("Choose one of: all, tickets, tickets2, kb, kb2.")


def ask_k():
    while True:
        k = input("Number of results [5]: ").strip()
        if k == "":
            k = "5"
        if k.isdigit() and int(k) > 0:
            return int(k)
        print("Enter a whole number above 0.")


if __name__ == "__main__":
    query = ask_query()
    scope = ask_scope()
    k = ask_k()
    print("\nQuery:", query, "\n")

    print("Classification (" + LLM_MODEL + "):")
    print(classify(query, search(query, "tickets", 3)).model_dump_json(indent=2), "\n")

    results = search(query, scope=scope, k=k)
    for r in results:
        if r["source"] == "kb" or r["source"] == "kb2":
            title = r["title"]
        else:
            title = r["subject"]
        similarity = "%.3f" % r["similarity"]
        line = similarity + "  " + r["source"].ljust(7) + "  " + r["id"].ljust(6) + "  [" + r["queue"] + "]  " + title
        print(line)

    print("\nResolution (" + LLM_MODEL + "):\n")
    resolve(query, results)
