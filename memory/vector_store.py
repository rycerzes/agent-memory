import os
import uuid
from typing import Dict, List, Optional

import chromadb


DEFAULT_COLLECTION_NAME = "memories"
DEFAULT_DISTANCE_METRIC = "cosine"
DEFAULT_PERSIST_DIRECTORY = "./chroma_db"
CHROMADB_URL = os.getenv("CHROMADB_URL")


class ChromaVectorStore:
    """ChromaDB vector store client for storing and retrieving embeddings."""

    def __init__(self, config=None):
        """Initialize the ChromaDB client.

        Args:
            config: Optional config object (deprecated, use environment variables instead)
        """
        self.collection_name = DEFAULT_COLLECTION_NAME
        self.distance_metric = DEFAULT_DISTANCE_METRIC
        self.url = CHROMADB_URL
        self.persist_directory = DEFAULT_PERSIST_DIRECTORY

        # Initialize ChromaDB client
        try:
            # Try to connect to ChromaDB server using URL from environment
            # Parse URL to extract host and port
            from urllib.parse import urlparse

            parsed_url = urlparse(self.url)
            host = parsed_url.hostname or "localhost"
            port = parsed_url.port or 8000

            self.client = chromadb.HttpClient(host=host, port=port)
            # Test connection
            self.client.heartbeat()
        except Exception:
            # Fall back to persistent local client
            self.client = chromadb.PersistentClient(path=self.persist_directory)

        self.collection = None

    def create_col(
        self, name: str = None, vector_size: int = None, distance: str = None
    ):
        """Create a new collection.

        Args:
            name: Collection name. Defaults to configured collection_name
            vector_size: Size of vectors (not used in ChromaDB, auto-detected)
            distance: Distance metric. Defaults to configured distance_metric
        """
        collection_name = name or self.collection_name
        distance_metric = distance or self.distance_metric

        # Map common distance metrics to ChromaDB format
        distance_mapping = {"cosine": "cosine", "euclidean": "l2", "dot": "ip"}

        metadata = {"hnsw:space": distance_mapping.get(distance_metric, "cosine")}

        try:
            self.collection = self.client.create_collection(
                name=collection_name, metadata=metadata
            )
        except Exception:
            # Collection might already exist
            self.collection = self.client.get_collection(name=collection_name)

        return self.collection

    def insert(
        self,
        vectors: List[List[float]],
        payloads: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ):
        """Insert vectors into the collection.

        Args:
            vectors: List of embedding vectors
            payloads: Optional list of metadata dictionaries
            ids: Optional list of unique IDs. Auto-generated if not provided
        """
        if not self.collection:
            self.create_col()

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in vectors]

        if payloads is None:
            payloads = [{} for _ in vectors]

        # ChromaDB expects documents, but we'll use empty strings since we're working with embeddings
        documents = ["" for _ in vectors]

        self.collection.add(
            embeddings=vectors, metadatas=payloads, documents=documents, ids=ids
        )

        return ids

    def search(
        self,
        query: str = None,
        vectors: List[List[float]] = None,
        limit: int = 5,
        filters: Optional[Dict] = None,
    ):
        """Search for similar vectors.

        Args:
            query: Text query (not used, vectors parameter is used instead)
            vectors: Query vectors for similarity search
            limit: Maximum number of results to return
            filters: Optional metadata filters

        Returns:
            Search results with IDs, distances, and metadata
        """
        if not self.collection:
            raise ValueError("No collection available. Create a collection first.")

        if vectors is None or len(vectors) == 0:
            raise ValueError("Query vectors are required for search")

        # Use the first vector for query (ChromaDB expects single vector)
        query_vector = vectors[0] if isinstance(vectors[0], list) else vectors

        where_filter = filters if filters else None

        results = self.collection.query(
            query_embeddings=[query_vector], n_results=limit, where=where_filter
        )

        # Format results to match expected structure
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append(
                {
                    "id": results["ids"][0][i],
                    "score": 1
                    - results["distances"][0][
                        i
                    ],  # Convert distance to similarity score
                    "metadata": results["metadatas"][0][i],
                    "document": results["documents"][0][i],
                }
            )

        return formatted_results

    def delete(self, vector_id: str):
        """Delete a vector by ID.

        Args:
            vector_id: ID of the vector to delete
        """
        if not self.collection:
            raise ValueError("No collection available.")

        self.collection.delete(ids=[vector_id])

    def update(
        self,
        vector_id: str,
        vector: Optional[List[float]] = None,
        payload: Optional[Dict] = None,
    ):
        """Update a vector and its payload.

        Args:
            vector_id: ID of the vector to update
            vector: New embedding vector
            payload: New metadata
        """
        if not self.collection:
            raise ValueError("No collection available.")

        update_kwargs = {"ids": [vector_id]}

        if vector is not None and len(vector) > 0:
            update_kwargs["embeddings"] = [vector]

        if payload is not None:
            update_kwargs["metadatas"] = [payload]

        # Include document (required by ChromaDB)
        update_kwargs["documents"] = [""]

        self.collection.update(**update_kwargs)

    def get(self, vector_id: str):
        """Retrieve a vector by ID.

        Args:
            vector_id: ID of the vector to retrieve

        Returns:
            Vector data including embedding, metadata, and document
        """
        if not self.collection:
            raise ValueError("No collection available.")

        results = self.collection.get(
            ids=[vector_id], include=["embeddings", "metadatas", "documents"]
        )

        if not results["ids"]:
            return None

        return {
            "id": results["ids"][0],
            "embedding": results["embeddings"][0] if results["embeddings"] is not None and len(results["embeddings"]) > 0 else None,
            "metadata": results["metadatas"][0] if results["metadatas"] is not None and len(results["metadatas"]) > 0 else {},
            "document": results["documents"][0] if results["documents"] is not None and len(results["documents"]) > 0 else "",
        }

    def list_cols(self):
        """List all collections.

        Returns:
            List of collection names
        """
        collections = self.client.list_collections()
        return [col.name for col in collections]

    def delete_col(self, name: str = None):
        """Delete a collection.

        Args:
            name: Collection name. Defaults to current collection
        """
        collection_name = name or self.collection_name
        self.client.delete_collection(name=collection_name)
        if self.collection and self.collection.name == collection_name:
            self.collection = None

    def col_info(self, name: str = None):
        """Get information about a collection.

        Args:
            name: Collection name. Defaults to current collection

        Returns:
            Collection information including count and metadata
        """
        collection_name = name or self.collection_name
        try:
            collection = self.client.get_collection(name=collection_name)
            return {
                "name": collection.name,
                "count": collection.count(),
                "metadata": collection.metadata,
            }
        except Exception:
            return None

    def list(self, filters: Optional[Dict] = None, limit: Optional[int] = None):
        """List all memories in the collection.

        Args:
            filters: Optional metadata filters
            limit: Optional limit on number of results

        Returns:
            List of all vectors with their metadata
        """
        if not self.collection:
            raise ValueError("No collection available.")

        results = self.collection.get(
            where=filters, limit=limit, include=["embeddings", "metadatas", "documents"]
        )

        memories = []
        for i in range(len(results["ids"])):
            memories.append(
                {
                    "id": results["ids"][i],
                    "embedding": results["embeddings"][i]
                    if results["embeddings"] is not None and len(results["embeddings"]) > i
                    else None,
                    "metadata": results["metadatas"][i] if results["metadatas"] is not None and len(results["metadatas"]) > i else {},
                    "document": results["documents"][i] if results["documents"] is not None and len(results["documents"]) > i else "",
                }
            )

        return memories

    def reset(self, name: str = None):
        """Reset by deleting the collection and recreating it.

        Args:
            name: Collection name. Defaults to current collection
        """
        collection_name = name or self.collection_name

        # Delete and recreate
        try:
            self.delete_col(collection_name)
        except Exception:
            pass  # Collection might not exist

        self.create_col(name=collection_name)
