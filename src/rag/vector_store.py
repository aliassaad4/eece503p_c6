"""
Vector Store Implementation
Uses ChromaDB for vector storage and retrieval
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from pathlib import Path
import openai
import os
from dotenv import load_dotenv
import hashlib


class VectorStore:
    """Vector store using ChromaDB"""

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: str = "data/chroma_db",
        embedding_model: str = "text-embedding-3-small"
    ):
        """
        Initialize vector store

        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist data
            embedding_model: OpenAI embedding model to use
        """
        load_dotenv()
        self.embedding_model = embedding_model
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Initialize ChromaDB
        persist_path = Path(persist_directory)
        persist_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(persist_path),
            settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"embedding_model": embedding_model}
        )

    def _get_embedding(self, text: str) -> List[float]:
        """
        Get embedding for text using OpenAI

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return []

    def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts"""
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Error getting batch embeddings: {e}")
            return []

    def _generate_id(self, text: str, metadata: Dict = None) -> str:
        """Generate unique ID for a chunk"""
        content = text + str(metadata)
        return hashlib.md5(content.encode()).hexdigest()

    def add_documents(
        self,
        chunks: List,
        batch_size: int = 100
    ) -> int:
        """
        Add document chunks to vector store

        Args:
            chunks: List of Chunk objects
            batch_size: Batch size for embedding API calls

        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0

        print(f"Adding {len(chunks)} chunks to vector store...")

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # Get embeddings
            texts = [chunk.text for chunk in batch]
            embeddings = self._get_embeddings_batch(texts)

            if not embeddings:
                continue

            # Prepare data
            ids = [self._generate_id(chunk.text, chunk.metadata) for chunk in batch]
            metadatas = [chunk.metadata for chunk in batch]

            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )

            print(f"  Added batch {i // batch_size + 1}/{(len(chunks) - 1) // batch_size + 1}")

        return len(chunks)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: Dict = None,
        where_document: Dict = None
    ) -> Dict:
        """
        Query vector store

        Args:
            query_text: Query text
            top_k: Number of results to return
            where: Metadata filter
            where_document: Document content filter

        Returns:
            Query results dictionary
        """
        # Get query embedding
        query_embedding = self._get_embedding(query_text)

        if not query_embedding:
            return {"documents": [], "metadatas": [], "distances": []}

        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            where_document=where_document
        )

        return {
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
            "ids": results["ids"][0] if results["ids"] else []
        }

    def delete_collection(self):
        """Delete the collection"""
        self.client.delete_collection(name=self.collection.name)

    def get_stats(self) -> Dict:
        """Get vector store statistics"""
        count = self.collection.count()

        return {
            "collection_name": self.collection.name,
            "num_documents": count,
            "embedding_model": self.embedding_model
        }

    def reset(self):
        """Reset the vector store (delete and recreate collection)"""
        collection_name = self.collection.name
        embedding_model = self.collection.metadata.get("embedding_model")

        self.client.delete_collection(name=collection_name)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"embedding_model": embedding_model}
        )


class MultiVectorStore:
    """
    Manages multiple vector stores with different embedding models
    For comparison experiments
    """

    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        embedding_models: List[str] = None
    ):
        """
        Initialize multi-vector store

        Args:
            persist_directory: Base directory for persistence
            embedding_models: List of embedding models to use
        """
        if embedding_models is None:
            embedding_models = ["text-embedding-3-small", "text-embedding-3-large"]

        self.stores = {}
        for model in embedding_models:
            collection_name = f"docs_{model.replace('-', '_')}"
            store = VectorStore(
                collection_name=collection_name,
                persist_directory=persist_directory,
                embedding_model=model
            )
            self.stores[model] = store

    def add_documents_to_all(self, chunks: List) -> Dict[str, int]:
        """Add documents to all vector stores"""
        results = {}
        for model, store in self.stores.items():
            print(f"\nAdding to store with {model}...")
            count = store.add_documents(chunks)
            results[model] = count
        return results

    def query_all(self, query_text: str, top_k: int = 5) -> Dict[str, Dict]:
        """Query all vector stores"""
        results = {}
        for model, store in self.stores.items():
            results[model] = store.query(query_text, top_k=top_k)
        return results

    def get_store(self, model: str) -> Optional[VectorStore]:
        """Get specific vector store"""
        return self.stores.get(model)


if __name__ == "__main__":
    import json
    from src.chunking import FixedSizeChunking

    # Example usage
    load_dotenv()

    # Create sample chunks
    chunker = FixedSizeChunking(chunk_size=256)
    sample_text = """
    Machine learning is a subset of artificial intelligence that focuses on
    training algorithms to learn patterns from data. Deep learning uses neural
    networks with multiple layers to extract features automatically.
    """

    chunks = chunker.chunk(sample_text, metadata={"doc_id": "sample_1"})

    # Test single store
    store = VectorStore(embedding_model="text-embedding-3-small")
    store.add_documents(chunks)

    # Query
    results = store.query("What is machine learning?", top_k=2)

    print("\nQuery Results:")
    for i, (doc, dist) in enumerate(zip(results["documents"], results["distances"])):
        print(f"{i+1}. Distance: {dist:.4f}")
        print(f"   Text: {doc[:100]}...")

    # Stats
    print("\nVector Store Statistics:")
    print(json.dumps(store.get_stats(), indent=2))
