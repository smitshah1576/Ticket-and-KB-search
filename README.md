# Ticket and KB Search – Customer IT Support

Semantic search over IT helpdesk tickets and a knowledge base (KB) of articles that a local LLM writes from those tickets. The search results are then passed to the same LLM, which writes a final resolution for the issue.

**Project goals**
1. Use a public support-ticket dataset and generate 50–100 synthetic KB articles with a local LLM.
2. Build ticket similarity search and KB search, with a pre-filter for "Tickets only" or "KB only".
3. Compare embedding only the title with embedding the full text.
4. Classify each ticket as Incident or Service Request and assign a category, priority and team/queue, returned as JSON validated by Pydantic.

**Status:** goal 1 is done (50 articles). Goal 2 is done: ticket search, KB search, the pre-filter, and an LLM resolution built from the results. Goal 3 is in progress: both embedding variants are built and searchable (`tickets` / `tickets2`, `kb` / `kb2`), but no evaluation over the test set yet. Goal 4 is done: `src/classify.py`, with similar past tickets as examples in the prompt, evaluated on the test set (see [Classification](#classification-srcclassifypy)).

## Data
[Customer IT Support - Ticket Dataset](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) on Kaggle. This project uses `dataset-tickets-multi-lang3-4k.csv`, English tickets only.

Download the dataset and put the CSV files in `kaggle_it_helpdesk_dataset/`. The folder is git-ignored.

## Setup
Everything runs locally on CPU. No GPU or API key is needed.

1. Install [Ollama](https://ollama.com) and pull the two models:
   ```bash
   ollama pull mxbai-embed-large   # embeddings (1024 dimensions)
   ollama pull qwen2.5:7b          # writes the KB articles and the final resolution
   ```
2. Create a Python environment (built with Python 3.14):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install pandas numpy scikit-learn pyarrow ollama jupyter chromadb
   ```
3. Open `notebooks/01_kb.ipynb` and run all cells. The article-generation cell is commented out because it takes about an hour; uncomment it to regenerate.

## Search and resolution
| File | What it does |
|---|---|
| `src/build_tickets_index.py` | Embeds the train tickets twice (full text and title) and builds `tickets` and `tickets2` |
| `src/build_kb_index.py` | Embeds the KB articles twice (full article and problem text) and builds `kb_articles` and `kb_articles2` |
| `src/search.py` | Searches one or both collections |
| `src/resolve.py` | Sends the query and the search results to `qwen2.5:7b` and streams the resolution |
| `src/classify.py` | Classifies a ticket (type, category, priority, queue) with `qwen2.5:7b`, using 3 similar past tickets as examples; returns a Pydantic model |
| `src/eval_classify.py` | Classifies every test ticket, saves the predictions to `data/test_classified_rag.jsonl` and reports accuracy against the labels |
| `main.py` | Asks for the query and settings, prints the classification, the matches, then the resolution |

Run from the project root, after the notebook has created `data/train.parquet` and `data/test.parquet`:
```bash
python -m src.build_tickets_index    # builds tickets + tickets2 (cache: embeddings/train_full.npy, train_title.npy)
python -m src.build_kb_index         # builds kb_articles + kb_articles2 (cache: embeddings/kb_full.npy, kb_problem.npy)
python -m src.eval_classify          # classifier accuracy on the test set (about 25 min on CPU), writes data/test_classified_rag.jsonl
python main.py                       # interactive classification + search + resolution
```

### Search
Four ChromaDB collections (cosine distance, `mxbai-embed-large`, normalised). Each pair holds the same items with the same metadata and stored text; **only the embedded text differs**, so the pair can be compared on retrieval alone (goal 3).

| Scope | Collection | What is embedded | Stored document |
|---|---|---|---|
| `tickets` | `tickets` | `full_text`: subject + body | subject + body |
| `tickets2` | `tickets2` | `title_text`: subject only | subject + body |
| `kb` | `kb_articles` | the full article: title, symptoms, cause, steps, escalation | full article |
| `kb2` | `kb_articles2` | the problem side: title + symptoms + cause | full article |

- Tickets: 1,035 train tickets. Metadata: subject, answer, queue, type, priority, tags.
- KB: 50 articles. Metadata: title, queue, tags, source ticket ids.
- The stored document is the same in both collections of a pair, so the resolution model always gets the full text, whichever variant found it.
- The KB pair is problem text against full article, not title against full text. The two KB variants are very close (mean cosine 0.94 between an article's two vectors, against 0.84 for a ticket's title and full-text vectors), so expect smaller differences between `kb` and `kb2` than between `tickets` and `tickets2`.

**Pre-filter:** `scope` picks which collection is searched before any similarity is computed. `all` searches `tickets` and `kb` (both full text) and merges them by similarity; the other scopes search one collection only.

In Python: `from src.search import search; search(text, scope="all", k=5)` returns a list of dicts with `id`, `source` (the scope name of the collection it came from), `similarity`, `document` and the metadata. `search_tickets(text)` and `search_kb(text)` are shortcuts for `tickets` and `kb`.

**Cache note:** `embed_cached` reuses a `.npy` file whenever it exists, without checking what text it was made from. If you change what a collection embeds, delete its cache file first, or the old vectors are loaded.

### `main.py`
It shows how many test tickets there are, with a few example ids, then asks for three things:
1. **Query:** any text, or a test ticket id (its subject + body becomes the query).
2. **Scope:** `all`, `tickets`, `tickets2`, `kb` or `kb2` (Enter = `all`).
3. **Number of results:** Enter = 5.

Invalid answers are asked again. It prints the classification as JSON (made with the 3 most similar tickets from `tickets`, whatever scope was chosen), then the matches (similarity, source, id, queue, title) and then the resolution as the model writes it.

### Resolution (`src/resolve.py`)
`qwen2.5:7b` (temperature 0.3) gets the query and every match: the full article for a KB result, or the ticket text plus the agent's answer for a ticket. It is told to:
- give the likely cause, then numbered steps, then when to escalate;
- use only the given sources, and prefer KB articles when there are any;
- cite each step with a source id. The prompt lists the ids from this search (`[KB-002]`, `[Ticket 516]`…), so the model doesn't copy an example id that wasn't in the results.

**Known limitation:** every match is passed to the model, even a weak one. When nothing fits (for example test ticket 817, a phone problem, searched with `kb2`: best similarity ≈ 0.53), the model can still write a fix and cite unrelated articles. A similarity cutoff before the model would fix this, but it has not been added yet.

## Classification (`src/classify.py`)
`classify(text, similar_tickets)` returns a `TicketClassification` Pydantic model:

```json
{
  "ticket_type": "Incident",
  "category": "Network Issue",
  "priority": "medium",
  "queue": "Technical Support"
}
```

- Every field is a `Literal`, so Pydantic rejects any value outside the allowed lists.
- The model's JSON schema is passed to Ollama as `format`, so `qwen2.5:7b` can only write JSON in that shape. The answer is then validated with `model_validate_json`. If validation fails, the call is tried once more, and then the `ValidationError` is raised.
- Temperature 0, so the same ticket always gets the same labels.
- The system prompt gives a one-line definition for every type, category, priority and queue.
- **Retrieved examples:** before the ticket, the model gets the 3 most similar train tickets from the `tickets` collection (`search(text, "tickets", 3)`). For each one it sees the subject, queue, type (mapped to Incident / Service Request), priority and tags, with the instruction to use them as a guide but classify the new ticket on its own content. The collection holds only train tickets, so no test ticket is used as an example.

**How the labels map to the dataset**

| Field | Allowed values | Ground truth in the dataset |
|---|---|---|
| `ticket_type` | Incident, Service Request | `type` has 4 values, mapped by ITIL: Incident + Problem → Incident; Request + Change → Service Request |
| `category` | 12 topic tags + Other | No category column. The 12 most frequent topic tags (Software Bug, Network Issue, Billing Issue…); generic tags such as Technical Support or Urgent Issue are left out |
| `priority` | low, medium, high | `priority` |
| `queue` | the 10 queues | `queue` |

**Category scoring:** a predicted category counts as correct when it is one of the ticket's 9 tags, and "Other" counts as correct when none of the ticket's tags is in the list. Many tickets carry 2 or more of these tags, so this score is more lenient than the others.

### Results without examples (baseline, 183 test tickets)
From `data/test_classified.jsonl`, made by the first version of `classify` (commit `6e25dc1`), which had no retrieved examples. The current code always adds examples; to regenerate this file, check out `src/classify.py` and `src/eval_classify.py` from `6e25dc1` and run `python -m src.eval_classify`. "Always the most common label" is the score of a classifier that always answers the most frequent label in the test set.

| Field | Accuracy | Macro F1 | Always the most common label |
|---|---|---|---|
| `ticket_type` | 0.809 | 0.799 | 0.607 (Incident) |
| `priority` | 0.574 | 0.520 | 0.475 (high) |
| `queue` | 0.536 | 0.332 | 0.339 (Technical Support) |
| `category` | 0.732 (lenient, see above) | – | – |

**Type** works well: 94 of 111 incidents and 54 of 72 service requests are right, and the errors are about even in both directions.

**Priority** leans towards medium. Only 52 of 87 high tickets are called high (34 become medium), and only 8 of 35 low tickets are called low (27 become medium). When the model says high, it is right 81% of the time.

| True ↓ / predicted → | high | medium | low |
|---|---|---|---|
| high | 52 | 34 | 1 |
| medium | 12 | 45 | 4 |
| low | 0 | 27 | 8 |

**Queue** is the weakest field:
- The model leans towards Technical Support: 87% of Technical Support tickets are caught, but 45 tickets from other queues are also sent there.
- Customer Service (28 tickets) is never predicted. Those tickets go to Technical Support (14), Product Support (8) and IT Support (6).
- Technical Support, Product Support and IT Support overlap a lot in the dataset, so the model often swaps them.
- Billing and Payments is almost perfect (15 of 15, precision 0.88). Billing tickets use clear words.
- The 5 smallest queues have 2–9 tickets each, so their scores move a lot with one ticket.

| Queue | Tickets | Precision | Recall | F1 |
|---|---|---|---|---|
| Technical Support | 62 | 0.55 | 0.87 | 0.67 |
| Product Support | 31 | 0.44 | 0.48 | 0.46 |
| Customer Service | 28 | 0.00 | 0.00 | 0.00 |
| IT Support | 22 | 0.36 | 0.36 | 0.36 |
| Billing and Payments | 15 | 0.88 | 1.00 | 0.94 |
| Returns and Exchanges | 9 | 0.56 | 0.56 | 0.56 |
| Service Outages and Maintenance | 7 | 0.00 | 0.00 | 0.00 |
| Sales and Pre-Sales | 5 | 1.00 | 0.20 | 0.33 |
| General Inquiry | 2 | 0.00 | 0.00 | 0.00 |
| Human Resources | 2 | 0.00 | 0.00 | 0.00 |

**Category:** 73% of predicted categories are among the ticket's tags. Most used: Service Disruption (27), Network Issue (26), Hardware Failure (26), Software Bug (24). "Other" was used 8 times, but 28 test tickets have none of the category tags.

All 183 tickets got a valid answer. A ticket that failed validation twice would have stopped the run. Retries are not logged, so it is not known how many answers needed the second try.

### Results with retrieved examples
From `data/test_classified_rag.jsonl` (current code). Same 183 test tickets; "fixed" and "newly wrong" count tickets whose answer changed between the two runs.

| Field | Baseline accuracy | With examples | Macro F1 (baseline → examples) | Fixed / newly wrong |
|---|---|---|---|---|
| `ticket_type` | 0.809 | **0.842** | 0.799 → 0.834 | 11 / 5 |
| `priority` | 0.574 | 0.585 | 0.520 → 0.490 | 28 / 26 |
| `queue` | 0.536 | 0.530 | 0.332 → 0.378 | 13 / 14 |
| `category` | 0.732 | 0.743 | – | – |

Only **type** clearly improves. For priority and queue the examples fix about as many tickets as they break; with 183 tickets, one ticket is about 0.5 points, so those changes are noise. Customer Service is still almost never predicted (1 of 28).

**Why the examples help so little:** the 3 retrieved tickets often carry the right label, but they often disagree with each other. Measured on the test set, without the LLM:

| Field | Right label among the 3 examples | Majority vote of the 3 |
|---|---|---|
| `ticket_type` | 93% | 0.765 |
| `priority` | 81% | 0.503 |
| `queue` | 75% | 0.541 |

A majority vote of the neighbours is no better than the model on its own. Queue and priority are labelled inconsistently in this dataset: tickets that read almost the same often have different queues and priorities, so similar tickets give mixed signals. Type is the most consistent label, and it is the one field that gains.

## Pipeline (`notebooks/01_kb.ipynb`)

| Step | What it does | Rows |
|---|---|---|
| 1. Clean and split | Keep English tickets with a subject, body and answer; remove anonymisation placeholders (`<name>`, `<tel_num>`…); split 85/15 stratified by queue | 4,000 → 1,219 → train 1,035 / test 183 |
| 2. KB source pool | From **train only**: IT queues, not `Change`, answer ≥ 40 words, fix score ≥ 2 | 1,035 → 379 |
| 3. Embed | `full_text` (subject + body) with `mxbai-embed-large`, normalised | 379 × 1024 |
| 4. Topics | KMeans (k = 60), keep clusters of ≥ 3 tickets, skip near-duplicates (centre cosine > 0.95), rank by cohesion × fix score | 60 → 50 topics |
| 5. Articles | `qwen2.5:7b` gets the 3 most central tickets and the 3 best answers for each topic, and returns JSON | 50 articles |

The test set is split off **before** any KB work, so no test ticket is used to write an article. This keeps the later KB-search evaluation fair.

**Fix score:** +1 for each action word in the answer (restart, update, check…) and +2 if the answer contains a numbered or bulleted list.

## Outputs
| File | In git | Contents |
|---|---|---|
| `data/kb_articles.jsonl` | yes | The 50 KB articles, one JSON object per line |
| `data/kb_topics.json` | yes | The 50 topics: queue, tags, ticket ids, and the tickets and answers given to the LLM |
| `data/train.parquet`, `data/test.parquet` | no | Cleaned tickets after the split |
| `data/kb_pool.parquet` | no | The 379 tickets used to choose topics |
| `embeddings/pool_full.npy` | no | Pool vectors; row *i* belongs to row *i* of `kb_pool.parquet` |
| `embeddings/train_full.npy` | no | Train-ticket vectors; row *i* belongs to row *i* of `train.parquet` |
| `embeddings/train_title.npy` | no | Train-ticket title vectors; row *i* belongs to row *i* of `train.parquet` |
| `embeddings/kb_full.npy` | no | KB full-article vectors; row *i* belongs to line *i* of `kb_articles.jsonl` |
| `embeddings/kb_problem.npy` | no | KB problem-text vectors (title + symptoms + cause); row *i* belongs to line *i* of `kb_articles.jsonl` |
| `data/test_classified.jsonl` | yes | Baseline classifier predictions (no examples) and true labels for the 183 test tickets |
| `data/test_classified_rag.jsonl` | yes | Classifier predictions with 3 retrieved examples, and true labels for the 183 test tickets |
| `chroma/` | no | ChromaDB database with the `tickets`, `tickets2`, `kb_articles` and `kb_articles2` collections |

Example article:
```json
{
  "kb_id": "KB-002",
  "queue": "Product Support",
  "title": "Troubleshooting Intermittent Wi-Fi Connectivity Issues on Dell XPS 13 9310",
  "symptoms": ["Frequent Wi-Fi connection drops", "..."],
  "cause": "Driver issues, outdated firmware, or power management settings",
  "steps": ["Rollback the driver update to a previous version", "..."],
  "escalate_when": "If the issue persists after trying all the above steps, escalate the ticket...",
  "source_ticket_ids": [709, 364, 730, 516],
  "model": "qwen2.5:7b"
}
```

