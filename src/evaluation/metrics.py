"""
Evaluation Metrics
Implements metrics for RAG and answer quality evaluation
"""
from typing import List, Dict, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import openai
import os
from dotenv import load_dotenv


class EvaluationMetrics:
    """
    Evaluation metrics for RAG system
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize metrics

        Args:
            embedding_model: Sentence transformer model for semantic similarity
        """
        load_dotenv()
        self.sentence_model = SentenceTransformer(embedding_model)
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def hit_rate_at_k(
        self,
        retrieved_chunks: List[Dict],
        gold_chunk_ids: List[str],
        k: int = 5
    ) -> float:
        """
        Calculate hit rate@k: did any gold chunk appear in top-k?

        Args:
            retrieved_chunks: Retrieved chunks
            gold_chunk_ids: IDs of gold/relevant chunks
            k: Top-k to consider

        Returns:
            1.0 if hit, 0.0 if miss
        """
        if not retrieved_chunks or not gold_chunk_ids:
            return 0.0

        top_k_ids = [chunk.get("id", "") for chunk in retrieved_chunks[:k]]

        for gold_id in gold_chunk_ids:
            if gold_id in top_k_ids:
                return 1.0

        return 0.0

    def mean_reciprocal_rank(
        self,
        retrieved_chunks: List[Dict],
        gold_chunk_ids: List[str]
    ) -> float:
        """
        Calculate MRR: 1 / rank of first relevant item

        Args:
            retrieved_chunks: Retrieved chunks
            gold_chunk_ids: IDs of gold/relevant chunks

        Returns:
            MRR score
        """
        if not retrieved_chunks or not gold_chunk_ids:
            return 0.0

        for rank, chunk in enumerate(retrieved_chunks, start=1):
            chunk_id = chunk.get("id", "")
            if chunk_id in gold_chunk_ids:
                return 1.0 / rank

        return 0.0

    def precision_at_k(
        self,
        retrieved_chunks: List[Dict],
        gold_chunk_ids: List[str],
        k: int = 5
    ) -> float:
        """
        Calculate precision@k: fraction of top-k that are relevant

        Args:
            retrieved_chunks: Retrieved chunks
            gold_chunk_ids: IDs of gold/relevant chunks
            k: Top-k to consider

        Returns:
            Precision score
        """
        if not retrieved_chunks:
            return 0.0

        top_k_chunks = retrieved_chunks[:k]
        relevant_count = sum(
            1 for chunk in top_k_chunks
            if chunk.get("id", "") in gold_chunk_ids
        )

        return relevant_count / min(k, len(top_k_chunks))

    def semantic_similarity(
        self,
        answer: str,
        reference: str,
        method: str = "sentence_transformer"
    ) -> float:
        """
        Calculate semantic similarity between answer and reference

        Args:
            answer: Generated answer
            reference: Reference answer
            method: "sentence_transformer" or "openai"

        Returns:
            Similarity score (0-1)
        """
        if not answer or not reference:
            return 0.0

        if method == "sentence_transformer":
            embeddings = self.sentence_model.encode([answer, reference])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)

        elif method == "openai":
            # Use OpenAI embeddings
            try:
                response = self.openai_client.embeddings.create(
                    model="text-embedding-3-small",
                    input=[answer, reference]
                )
                emb1 = np.array(response.data[0].embedding)
                emb2 = np.array(response.data[1].embedding)
                similarity = cosine_similarity([emb1], [emb2])[0][0]
                return float(similarity)
            except Exception as e:
                print(f"Error calculating similarity: {e}")
                return 0.0

        return 0.0

    def rouge_l(self, answer: str, reference: str) -> float:
        """
        Simple ROUGE-L implementation (longest common subsequence)

        Args:
            answer: Generated answer
            reference: Reference answer

        Returns:
            ROUGE-L F1 score
        """
        def lcs_length(s1: List[str], s2: List[str]) -> int:
            """Longest common subsequence"""
            m, n = len(s1), len(s2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]

            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if s1[i-1] == s2[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])

            return dp[m][n]

        answer_tokens = answer.lower().split()
        reference_tokens = reference.lower().split()

        if not answer_tokens or not reference_tokens:
            return 0.0

        lcs_len = lcs_length(answer_tokens, reference_tokens)

        precision = lcs_len / len(answer_tokens) if answer_tokens else 0
        recall = lcs_len / len(reference_tokens) if reference_tokens else 0

        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    def answer_quality_rubric(self, answer: str, question: str, reference: str = None) -> Dict:
        """
        Evaluate answer quality using a rubric

        Args:
            answer: Generated answer
            question: Original question
            reference: Optional reference answer

        Returns:
            Dictionary with rubric scores
        """
        scores = {
            "completeness": 0.0,
            "accuracy": 0.0,
            "relevance": 0.0,
            "clarity": 0.0
        }

        # Completeness: length-based heuristic
        if len(answer) > 50:
            scores["completeness"] = min(len(answer) / 200, 1.0)

        # Relevance: keyword overlap with question
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        overlap = len(question_words.intersection(answer_words))
        scores["relevance"] = min(overlap / max(len(question_words), 1), 1.0)

        # Clarity: sentence structure (simple heuristic)
        sentences = answer.count('.') + answer.count('!') + answer.count('?')
        if sentences > 0:
            avg_sentence_length = len(answer.split()) / sentences
            # Optimal range: 15-25 words per sentence
            if 15 <= avg_sentence_length <= 25:
                scores["clarity"] = 1.0
            else:
                scores["clarity"] = 0.7

        # Accuracy: semantic similarity to reference (if available)
        if reference:
            scores["accuracy"] = self.semantic_similarity(answer, reference)
        else:
            scores["accuracy"] = 0.5  # Unknown

        return scores

    def calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model: str = "gpt-4o"
    ) -> float:
        """
        Calculate API cost

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            model: Model name

        Returns:
            Cost in USD
        """
        # Pricing as of 2024 (approximate, update as needed)
        pricing = {
            "gpt-4o": {"input": 0.005 / 1000, "output": 0.015 / 1000},
            "gpt-4": {"input": 0.03 / 1000, "output": 0.06 / 1000},
            "gpt-3.5-turbo": {"input": 0.0015 / 1000, "output": 0.002 / 1000},
            "text-embedding-3-small": {"input": 0.00002 / 1000, "output": 0},
            "text-embedding-3-large": {"input": 0.00013 / 1000, "output": 0}
        }

        model_pricing = pricing.get(model, {"input": 0, "output": 0})
        cost = (input_tokens * model_pricing["input"] +
                output_tokens * model_pricing["output"])

        return cost


if __name__ == "__main__":
    # Example usage
    metrics = EvaluationMetrics()

    # Test retrieval metrics
    retrieved = [
        {"id": "chunk_1", "text": "Machine learning is..."},
        {"id": "chunk_2", "text": "Deep learning uses..."},
        {"id": "chunk_3", "text": "Neural networks are..."}
    ]
    gold_ids = ["chunk_2", "chunk_5"]

    hit_rate = metrics.hit_rate_at_k(retrieved, gold_ids, k=3)
    mrr = metrics.mean_reciprocal_rank(retrieved, gold_ids)
    precision = metrics.precision_at_k(retrieved, gold_ids, k=3)

    print(f"Hit Rate@3: {hit_rate}")
    print(f"MRR: {mrr:.4f}")
    print(f"Precision@3: {precision:.4f}")

    # Test answer quality
    answer = "Machine learning is a subset of AI that enables computers to learn from data without being explicitly programmed."
    reference = "Machine learning is a field of AI focused on algorithms that learn patterns from data."

    similarity = metrics.semantic_similarity(answer, reference)
    rouge = metrics.rouge_l(answer, reference)

    print(f"\nSemantic Similarity: {similarity:.4f}")
    print(f"ROUGE-L: {rouge:.4f}")

    # Test rubric
    rubric = metrics.answer_quality_rubric(answer, "What is machine learning?", reference)
    print(f"\nRubric Scores: {rubric}")

    # Test cost
    cost = metrics.calculate_cost(1000, 500, "gpt-4o")
    print(f"\nEstimated cost: ${cost:.4f}")
