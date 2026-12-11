from pathlib import Path

ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "data"
EMB_DIR = ROOT / "embeddings"
CHROMA_DIR = ROOT / "chroma"

EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "qwen2.5:7b"
