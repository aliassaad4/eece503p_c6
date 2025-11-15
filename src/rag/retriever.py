"""
RAG Retriever
Handles document retrieval and context augmentation
"""
from typing import List, Dict, Optional
from .vector_store import VectorStore
import json


class Retriever:
    """Retriever for RAG pipeline"""

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ):
        """
        Initialize retriever

        Args:
            vector_store: Vector store instance
            top_k: Number of chunks to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Dict = None
    ) -> List[Dict]:
        """
        Retrieve relevant chunks for a query

        Args:
            query: Query text
            top_k: Override default top_k
            metadata_filter: Optional metadata filter

        Returns:
            List of retrieved chunks with metadata
        """
        k = top_k if top_k is not None else self.top_k

        # Query vector store
        results = self.vector_store.query(
            query_text=query,
            top_k=k,
            where=metadata_filter
        )

        # Format results
        chunks = []
        for doc, metadata, distance, chunk_id in zip(
            results["documents"],
            results["metadatas"],
            results["distances"],
            results["ids"]
        ):
            # Convert distance to similarity score (assuming cosine distance)
            similarity = 1 - distance

            # Apply threshold
            if similarity >= self.similarity_threshold:
                chunks.append({
                    "text": doc,
                    "metadata": metadata,
                    "similarity": similarity,
                    "distance": distance,
                    "id": chunk_id
                })

        return chunks

    def retrieve_with_reranking(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank_top_n: int = 3
    ) -> List[Dict]:
        """
        Retrieve and rerank results
        Simple reranking based on query term overlap
        In production, use a cross-encoder model
        """
        chunks = self.retrieve(query, top_k=top_k)

        if not chunks:
            return []

        # Simple term-based reranking
        query_terms = set(query.lower().split())

        for chunk in chunks:
            text_terms = set(chunk["text"].lower().split())
            overlap = len(query_terms.intersection(text_terms))
            chunk["rerank_score"] = overlap / len(query_terms) if query_terms else 0

        # Sort by rerank score
        chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

        return chunks[:rerank_top_n]

    def format_context(
        self,
        chunks: List[Dict],
        include_metadata: bool = True,
        max_context_length: int = 4000
    ) -> str:
        """
        Format retrieved chunks into context string

        Args:
            chunks: Retrieved chunks
            include_metadata: Whether to include metadata
            max_context_length: Maximum context length

        Returns:
            Formatted context string
        """
        if not chunks:
            return ""

        context_parts = []
        current_length = 0

        for i, chunk in enumerate(chunks):
            # Format chunk
            chunk_text = f"[Source {i+1}] {chunk['text']}"

            if include_metadata and chunk.get("metadata"):
                metadata = chunk["metadata"]
                if "title" in metadata:
                    chunk_text = f"[Source {i+1}: {metadata['title']}]\n{chunk['text']}"

            # Check length
            if current_length + len(chunk_text) > max_context_length:
                break

            context_parts.append(chunk_text)
            current_length += len(chunk_text)

        return "\n\n".join(context_parts)

    def get_retrieval_stats(self, chunks: List[Dict]) -> Dict:
        """Get statistics about retrieved chunks"""
        if not chunks:
            return {
                "num_chunks": 0,
                "avg_similarity": 0.0,
                "min_similarity": 0.0,
                "max_similarity": 0.0
            }

        similarities = [c["similarity"] for c in chunks]

        return {
            "num_chunks": len(chunks),
            "avg_similarity": sum(similarities) / len(similarities),
            "min_similarity": min(similarities),
            "max_similarity": max(similarities),
            "avg_length": sum(len(c["text"]) for c in chunks) / len(chunks)
        }


class HybridRetriever(Retriever):
    """
    Hybrid retriever combining dense and sparse retrieval
    For stretch goals / extra credit
    """

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = 5,
        similarity_threshold: float = 0.7,
        alpha: float = 0.5
    ):
        """
        Initialize hybrid retriever

        Args:
            alpha: Weight for dense retrieval (1-alpha for sparse)
        """
        super().__init__(vector_store, top_k, similarity_threshold)
        self.alpha = alpha

    def _sparse_retrieval(self, query: str, chunks: List[Dict]) -> List[Dict]:
        """
        Simple BM25-style sparse retrieval
        In production, use proper BM25 implementation
        """
        query_terms = query.lower().split()

        for chunk in chunks:
            text_terms = chunk["text"].lower().split()
            # Simple TF score
            tf_score = sum(text_terms.count(term) for term in query_terms)
            chunk["sparse_score"] = tf_score

        return chunks

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Dict = None
    ) -> List[Dict]:
        """Retrieve using hybrid approach"""
        # Dense retrieval
        dense_chunks = super().retrieve(query, top_k=top_k * 2, metadata_filter=metadata_filter)

        if not dense_chunks:
            return []

        # Sparse retrieval
        chunks_with_sparse = self._sparse_retrieval(query, dense_chunks)

        # Normalize scores
        max_dense = max(c["similarity"] for c in chunks_with_sparse)
        max_sparse = max(c["sparse_score"] for c in chunks_with_sparse)

        for chunk in chunks_with_sparse:
            dense_norm = chunk["similarity"] / max_dense if max_dense > 0 else 0
            sparse_norm = chunk["sparse_score"] / max_sparse if max_sparse > 0 else 0

            # Hybrid score
            chunk["hybrid_score"] = self.alpha * dense_norm + (1 - self.alpha) * sparse_norm

        # Sort by hybrid score
        chunks_with_sparse.sort(key=lambda x: x["hybrid_score"], reverse=True)

        k = top_k if top_k is not None else self.top_k
        return chunks_with_sparse[:k]


if __name__ == "__main__":
    from dotenv import load_dotenv
    from src.chunking import FixedSizeChunking

    load_dotenv()

    # Example usage
    chunker = FixedSizeChunking(chunk_size=256)
    sample_texts = [
        "Machine learning is a subset of AI focused on training algorithms from data.",
        "Deep learning uses neural networks with multiple layers for feature extraction.",
        "Natural language processing enables computers to understand human language.",
        "Computer vision allows machines to interpret and analyze visual information."
    ]

    chunks = []
    for i, text in enumerate(sample_texts):
        chunk_list = chunker.chunk(text, metadata={"doc_id": f"sample_{i}"})
        chunks.extend(chunk_list)

    # Create vector store and add chunks
    store = VectorStore(collection_name="test_retrieval")
    store.add_documents(chunks)

    # Create retriever
    retriever = Retriever(store, top_k=3)

    # Retrieve
    query = "How does deep learning work?"
    results = retriever.retrieve(query)

    print("Retrieved Chunks:")
    for i, chunk in enumerate(results):
        print(f"\n{i+1}. Similarity: {chunk['similarity']:.4f}")
        print(f"   Text: {chunk['text'][:100]}...")

    # Format context
    context = retriever.format_context(results)
    print("\nFormatted Context:")
    print(context[:200] + "...")

    # Get stats
    stats = retriever.get_retrieval_stats(results)
    print("\nRetrieval Statistics:")
    print(json.dumps(stats, indent=2))
