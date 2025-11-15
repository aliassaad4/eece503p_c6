"""
Experiment Runner
Runs ablation studies and collects metrics
"""
import json
import time
from typing import List, Dict, Any
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.evaluation.metrics import EvaluationMetrics
from src.agent import MemoryAgent
from src.rag import VectorStore, Retriever
from src.chunking import get_chunking_strategy
import tiktoken


class ExperimentRunner:
    """
    Run experiments and collect metrics
    """

    def __init__(
        self,
        output_dir: str = "results",
        random_seed: int = 42
    ):
        """
        Initialize experiment runner

        Args:
            output_dir: Directory for results
            random_seed: Random seed for reproducibility
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_seed = random_seed
        self.metrics = EvaluationMetrics()
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def run_experiment(
        self,
        experiment_name: str,
        config: Dict,
        questions: List[Dict],
        documents: List[Dict]
    ) -> Dict:
        """
        Run a single experiment

        Args:
            experiment_name: Name of experiment
            config: Configuration dictionary
            questions: List of question dictionaries with 'question', 'reference', 'gold_chunks'
            documents: Processed documents

        Returns:
            Results dictionary
        """
        print(f"\n{'='*60}")
        print(f"Running Experiment: {experiment_name}")
        print(f"{'='*60}")
        print(f"Config: {json.dumps(config, indent=2)}")

        start_time = time.time()

        # 1. Ingest documents with specified chunking
        print("\n1. Ingesting documents...")
        chunker = get_chunking_strategy(
            config["chunking_strategy"],
            config["chunk_size"],
            config.get("chunk_overlap", 50)
        )

        all_chunks = []
        for doc in tqdm(documents, desc="Chunking documents"):
            chunks = chunker.chunk(
                doc["text"],
                metadata={
                    "doc_id": doc["id"],
                    "title": doc.get("title", ""),
                    "source": "arxiv"
                }
            )
            all_chunks.extend(chunks)

        print(f"Created {len(all_chunks)} chunks")

        # 2. Index with specified embedding model
        print(f"\n2. Indexing with {config['embedding_model']}...")
        vector_store = VectorStore(
            collection_name=f"exp_{experiment_name}_{int(time.time())}",
            embedding_model=config["embedding_model"]
        )
        vector_store.add_documents(all_chunks)

        # 3. Create retriever
        retriever = Retriever(
            vector_store=vector_store,
            top_k=config.get("top_k", 5),
            similarity_threshold=config.get("similarity_threshold", 0.7)
        )

        # 4. Create agent
        agent = MemoryAgent(
            stm_config=config.get("stm_config", {}),
            ltm_config=config.get("ltm_config", {}),
            retriever=retriever,
            llm_model=config.get("llm_model", "gpt-4o")
        )

        # 5. Run questions and collect metrics
        print(f"\n3. Running {len(questions)} questions...")
        results = []

        for q_data in tqdm(questions, desc="Answering questions"):
            question = q_data["question"]
            reference = q_data.get("reference", "")
            gold_chunk_ids = q_data.get("gold_chunks", [])

            # Answer question
            result = agent.answer(
                question,
                use_rag=config.get("use_rag", True),
                use_ltm=config.get("use_ltm", True),
                save_to_ltm=config.get("save_to_ltm", True)
            )

            # Calculate metrics
            metrics_dict = {
                "question": question,
                "answer": result["answer"],
                "reference": reference,
                "latency": result["metadata"]["latency"],
                "num_retrieved": len(result["retrieved_chunks"])
            }

            # Retrieval quality metrics
            if gold_chunk_ids:
                metrics_dict["hit_rate@5"] = self.metrics.hit_rate_at_k(
                    result["retrieved_chunks"], gold_chunk_ids, k=5
                )
                metrics_dict["mrr"] = self.metrics.mean_reciprocal_rank(
                    result["retrieved_chunks"], gold_chunk_ids
                )
                metrics_dict["precision@5"] = self.metrics.precision_at_k(
                    result["retrieved_chunks"], gold_chunk_ids, k=5
                )

            # Answer quality metrics
            if reference:
                metrics_dict["semantic_similarity"] = self.metrics.semantic_similarity(
                    result["answer"], reference
                )
                metrics_dict["rouge_l"] = self.metrics.rouge_l(
                    result["answer"], reference
                )

            # Rubric scores
            rubric = self.metrics.answer_quality_rubric(
                result["answer"], question, reference
            )
            metrics_dict.update({f"rubric_{k}": v for k, v in rubric.items()})

            # Token counts (approximate)
            input_tokens = sum(len(self.encoding.encode(chunk["text"]))
                             for chunk in result["retrieved_chunks"][:config.get("top_k", 5)])
            input_tokens += len(self.encoding.encode(question))
            output_tokens = len(self.encoding.encode(result["answer"]))

            metrics_dict["input_tokens"] = input_tokens
            metrics_dict["output_tokens"] = output_tokens
            metrics_dict["cost"] = self.metrics.calculate_cost(
                input_tokens, output_tokens, config.get("llm_model", "gpt-4o")
            )

            results.append(metrics_dict)

        # 6. Aggregate results
        print("\n4. Aggregating results...")
        aggregated = self._aggregate_results(results)

        end_time = time.time()
        total_time = end_time - start_time

        # 7. Save results
        experiment_results = {
            "experiment_name": experiment_name,
            "config": config,
            "timestamp": datetime.now().isoformat(),
            "total_time": total_time,
            "num_questions": len(questions),
            "aggregated_metrics": aggregated,
            "individual_results": results
        }

        self._save_results(experiment_name, experiment_results)

        print(f"\nExperiment completed in {total_time:.2f}s")
        print(f"Results saved to {self.output_dir / experiment_name}.json")

        # Cleanup
        vector_store.delete_collection()

        return experiment_results

    def _aggregate_results(self, results: List[Dict]) -> Dict:
        """Aggregate metrics across all questions"""
        if not results:
            return {}

        aggregated = {}
        numeric_keys = [
            "latency", "hit_rate@5", "mrr", "precision@5",
            "semantic_similarity", "rouge_l",
            "rubric_completeness", "rubric_accuracy", "rubric_relevance", "rubric_clarity",
            "input_tokens", "output_tokens", "cost"
        ]

        for key in numeric_keys:
            values = [r[key] for r in results if key in r]
            if values:
                aggregated[f"{key}_mean"] = sum(values) / len(values)
                aggregated[f"{key}_median"] = sorted(values)[len(values) // 2]
                aggregated[f"{key}_p50"] = sorted(values)[len(values) // 2]
                aggregated[f"{key}_p95"] = sorted(values)[int(len(values) * 0.95)]
                aggregated[f"{key}_min"] = min(values)
                aggregated[f"{key}_max"] = max(values)

        return aggregated

    def _save_results(self, experiment_name: str, results: Dict):
        """Save experiment results to JSON"""
        output_file = self.output_dir / f"{experiment_name}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    def compare_experiments(
        self,
        experiment_names: List[str],
        metrics_to_compare: List[str] = None
    ) -> pd.DataFrame:
        """
        Compare multiple experiments

        Args:
            experiment_names: List of experiment names
            metrics_to_compare: Metrics to compare

        Returns:
            DataFrame with comparison
        """
        if metrics_to_compare is None:
            metrics_to_compare = [
                "hit_rate@5_mean", "semantic_similarity_mean",
                "latency_p50", "latency_p95", "cost_mean"
            ]

        comparison_data = []

        for exp_name in experiment_names:
            exp_file = self.output_dir / f"{exp_name}.json"
            if not exp_file.exists():
                print(f"Warning: {exp_file} not found")
                continue

            with open(exp_file, 'r') as f:
                exp_data = json.load(f)

            row = {"experiment": exp_name}
            aggregated = exp_data.get("aggregated_metrics", {})

            for metric in metrics_to_compare:
                row[metric] = aggregated.get(metric, None)

            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)
        return df

    def plot_comparison(
        self,
        experiment_names: List[str],
        metric: str,
        title: str = None,
        save_path: str = None
    ):
        """
        Plot comparison of experiments

        Args:
            experiment_names: List of experiment names
            metric: Metric to plot
            title: Plot title
            save_path: Path to save plot
        """
        df = self.compare_experiments(experiment_names, [metric])

        if df.empty:
            print("No data to plot")
            return

        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="experiment", y=metric)
        plt.xticks(rotation=45, ha='right')
        plt.title(title or f"Comparison: {metric}")
        plt.ylabel(metric)
        plt.xlabel("Experiment")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.savefig(self.output_dir / f"comparison_{metric}.png", dpi=300, bbox_inches='tight')

        plt.close()

    def generate_report(self, experiment_names: List[str]) -> str:
        """
        Generate markdown report comparing experiments

        Args:
            experiment_names: List of experiment names

        Returns:
            Markdown report string
        """
        report = ["# Experiment Comparison Report\n"]
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # Comparison table
        df = self.compare_experiments(experiment_names)

        if not df.empty:
            report.append("\n## Overall Comparison\n")
            report.append(df.to_markdown(index=False))

        # Individual experiment details
        report.append("\n## Individual Experiment Details\n")

        for exp_name in experiment_names:
            exp_file = self.output_dir / f"{exp_name}.json"
            if not exp_file.exists():
                continue

            with open(exp_file, 'r') as f:
                exp_data = json.load(f)

            report.append(f"\n### {exp_name}\n")
            report.append(f"**Configuration:**\n")
            report.append(f"```json\n{json.dumps(exp_data['config'], indent=2)}\n```\n")

            report.append(f"\n**Key Metrics:**\n")
            agg = exp_data.get("aggregated_metrics", {})
            report.append(f"- Hit Rate@5: {agg.get('hit_rate@5_mean', 'N/A'):.4f}")
            report.append(f"- Semantic Similarity: {agg.get('semantic_similarity_mean', 'N/A'):.4f}")
            report.append(f"- Latency (p50): {agg.get('latency_p50', 'N/A'):.4f}s")
            report.append(f"- Cost: ${agg.get('cost_mean', 'N/A'):.6f}\n")

        # Save report
        report_path = self.output_dir / "comparison_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))

        print(f"\nReport saved to {report_path}")
        return '\n'.join(report)


if __name__ == "__main__":
    # Example usage
    runner = ExperimentRunner()

    # Sample questions
    questions = [
        {
            "question": "What is machine learning?",
            "reference": "Machine learning is a subset of AI focused on algorithms that learn from data.",
            "gold_chunks": []
        }
    ]

    # Sample documents
    documents = [
        {
            "id": "doc_1",
            "title": "Introduction to ML",
            "text": "Machine learning is a field of artificial intelligence..."
        }
    ]

    # Run experiment
    config = {
        "chunking_strategy": "fixed",
        "chunk_size": 512,
        "embedding_model": "text-embedding-3-small",
        "use_rag": True,
        "use_ltm": True
    }

    results = runner.run_experiment("test_experiment", config, questions, documents)
    print(f"\nResults: {json.dumps(results['aggregated_metrics'], indent=2)}")
