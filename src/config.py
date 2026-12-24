from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DOCUMENTS = PROCESSED / "documents"
EVALUATION = ROOT / "data" / "evaluation"
EMBEDDING_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
SEARCH_K = 20
FUSION_K = 15
RRF_CONSTANT = 60
CONTEXT_K = 5
