import numpy as np
import requests
from abc import ABC, abstractmethod
from qdrant_client import QdrantClient
from rag_demo import envs


class VectorDB(ABC):
    @abstractmethod
    def search(self, query: str) -> list[str]:
        pass


class QdrantDB(VectorDB):
    def __init__(
        self,
        collection_name: str,
        db_url: str = "http://localhost:6333",
        instruction: str | None = None,
        topk: int = 5,
    ):
        self._client = QdrantClient(db_url)
        self._instruction = instruction
        self._collection_name = collection_name
        self._topk = topk

    def _embed_query(self, query: str) -> list[float]:
        if self._instruction is not None:
            query = format_instruction(self._instruction, query)
        embeddings = call_embedding_api([query]).astype(float).tolist()[0]
        return embeddings

    def search(self, query: str):
        query_embedding = self._embed_query(query)
        result = self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            with_payload=True,
            limit=self._topk,
        ).points
        retrieved_context = [r.payload["text"] for r in result]
        return retrieved_context


def call_embedding_api(
    inputs: list[str], url: str = "http://127.0.0.1:8081/v1/embeddings"
):
    response = requests.post(
        url,
        headers={"Content-Type": "application/json", "Authorization": "Bearer no-key"},
        json={
            "input": inputs,
            "model": envs.EMBEDDING_MODEL_NAME,
            "encoding_format": "float",
        },
    )
    if response.status_code != 200:
        return None
    embeddings = response.json()["data"]
    sorted(embeddings, key=lambda x: x["index"])
    return np.array([emb["embedding"] for emb in embeddings]).astype(np.float32)


def format_instruction(instruction: str, query: str) -> str:
    return f"Instruct: {instruction}\nQuery:{query}"
