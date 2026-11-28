import numpy as np
import chromadb
from embedder import embed_texts, embed_query
from config import COLLECTION_NAME, CHROMA_PATH, TOP_K


# -------- V1 --------
def build_chroma(chunks: list[dict], embeddings: np.ndarray):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    try:
        collection.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    collection.add(
        id=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings.tolist(),
        metadata=[{"doc_id": c["id"]} for c in chunks]
    )
    return collection


def get_chroma():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def retrieve(query: str, top_k: int = TOP_K) -> dict:

    collection = get_chroma()
    q_emb = embed_query(query)
    return collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=top_k,)


# -------- V2 --------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def retrieve_scratch(query: str,
                     embeddings: np.ndarray,
                     chunks: list[dict],
                     top_k: int = TOP_K) -> list[tuple[dict, float]]:

    q = embed_query(query)
    scores = embeddings @ q
    idx = np.argsort(-scores)[:top_k]
    return [(chunks[i], float(scores[i])) for i in idx]
