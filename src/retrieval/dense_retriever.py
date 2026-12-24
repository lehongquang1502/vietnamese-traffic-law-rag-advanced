from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from qdrant_client import QdrantClient, models
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import EMBEDDING_MODEL, PROCESSED, SEARCH_K


def model_path(name: str) -> str:
    local = PROCESSED / "models" / name.split("/")[-1]
    if any(
        (local / file).exists() for file in ("model.safetensors", "pytorch_model.bin")
    ):
        return str(local)
    return name


class DenseIndex:
    def __init__(self, texts: list[str], backend: str, encoder=None):
        self.backend = backend
        if backend == "bge":
            from sentence_transformers import SentenceTransformer

            self.encoder = encoder or SentenceTransformer(
                model_path(EMBEDDING_MODEL), device="cpu"
            )
            self.encoder.max_seq_length = 512
            vectors = self.cached_vectors(texts)
        elif backend == "local":
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
            )
            matrix = self.vectorizer.fit_transform(texts)
            dimensions = min(128, matrix.shape[0], matrix.shape[1])
            self.projection = TruncatedSVD(
                n_components=dimensions, random_state=42, n_iter=4
            )
            vectors = self.projection.fit_transform(matrix)
        else:
            raise ValueError(f"Unknown backend {backend}")
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "passages",
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            "passages",
            points=models.Batch(ids=list(range(len(texts))), vectors=vectors.tolist()),
        )

    def cached_vectors(self, texts: list[str]) -> np.ndarray:
        digest = sha256(
            (EMBEDDING_MODEL + "\0" + "\0".join(texts)).encode()
        ).hexdigest()
        path = PROCESSED / "vectors" / f"{digest}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        vectors = self.encoder.encode(
            texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            np.save(stream, vectors, allow_pickle=False)
        Path(stream.name).replace(path)
        return vectors

    def search(self, query: str) -> list[int]:
        if self.backend == "bge":
            vector = self.encoder.encode(query, normalize_embeddings=True)
        else:
            vector = self.projection.transform(self.vectorizer.transform([query]))[0]
        if not np.any(vector):
            return []
        results = self.client.query_points(
            "passages", query=vector.tolist(), limit=SEARCH_K
        )
        return [int(item.id) for item in results.points if item.score > 0]
