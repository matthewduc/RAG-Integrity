
import os

import chromadb


CHROMA_PATH = os.getenv(
    "CHROMA_PATH",
    "/app/data/chroma"
)

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_or_create_collection(
    name="approved_policy_chunks",
    metadata={
        "hnsw:space": "cosine"
    }
)


def store_chunks(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict],
    embeddings: list[list[float]]
):
    """
    Store document chunks and their embeddings in ChromaDB.
    """

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    return {
        "stored_count": len(ids),
        "collection": collection.name
    }


def get_collection_count():
    return collection.count()

