# Ticket and KB Search – Customer IT Support

Semantic search over IT helpdesk tickets and a knowledge base (KB) of articles that a local LLM writes from those tickets.

**Project goals**
1. Use a public support-ticket dataset and generate 50–100 synthetic KB articles with a local LLM.
2. Build ticket similarity search and KB search, with a pre-filter for "Tickets only" or "KB only".
3. Compare embedding only the title with embedding the full text.

**Status:** goal 1 is done (50 articles). Goals 2 and 3 are not built yet.

## Data
[Customer IT Support - Ticket Dataset](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) on Kaggle. This project uses `dataset-tickets-multi-lang3-4k.csv`, English tickets only.

Download the dataset and put the CSV files in `kaggle_it_helpdesk_dataset/`. The folder is git-ignored.

## Setup
Everything runs locally on CPU. No GPU or API key is needed.

1. Install [Ollama](https://ollama.com) and pull the two models:
   ```bash
   ollama pull mxbai-embed-large   # embeddings (1024 dimensions)
   ollama pull qwen2.5:7b          # writes the KB articles
   ```
2. Create a Python environment (built with Python 3.14):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install pandas numpy scikit-learn pyarrow ollama jupyter
   ```
3. Open `notebooks/01_kb.ipynb` and run all cells. The article-generation cell is commented out because it takes about an hour; uncomment it to regenerate.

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

