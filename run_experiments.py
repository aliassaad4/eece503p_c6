"""
Main script to run all ablation experiments
Implements experiments A, B, C, D from assignment requirements
"""
import json
import yaml
from pathlib import Path
from datetime import datetime

from src.corpus_manager import CorpusManager
from src.rag.document_processor import DocumentProcessor
from src.evaluation.experiment_runner import ExperimentRunner


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_questions(questions_path: str = "data/questions.json") -> list:
    """Load question set"""
    with open(questions_path, 'r') as f:
        return json.load(f)


def setup_corpus(config: dict, force_download: bool = False) -> list:
    """
    Setup corpus - download papers and process them

    Args:
        config: Configuration dictionary
        force_download: Force re-download even if corpus exists

    Returns:
        List of processed documents
    """
    corpus_path = config["corpus"]["corpus_path"] if "corpus_path" in config["corpus"] else "data/corpus"
    manager = CorpusManager(
        corpus_path=corpus_path,
        max_papers=config["corpus"]["max_papers"]
    )

    metadata_file = Path(corpus_path) / "metadata.json"

    # Check if corpus already exists
    if metadata_file.exists() and not force_download:
        print("Corpus already exists. Loading metadata...")
        metadata = manager.load_metadata()
    else:
        print("Downloading papers from arXiv...")
        metadata = manager.fetch_papers(config["corpus"]["topics"])

    # Process documents
    processor = DocumentProcessor(corpus_path)
    documents = processor.process_corpus(metadata)

    print(f"\nCorpus ready: {len(documents)} documents")
    stats = processor.get_document_stats(documents)
    print(f"Stats: {json.dumps(stats, indent=2)}")

    return documents


def run_all_experiments(config: dict, questions: list, documents: list):
    """
    Run all ablation experiments

    Experiments:
    A. Chunk size: 256 vs 1024 tokens
    B. Chunking strategy: fixed vs recursive
    C. Embeddings: small vs large model
    D. Memory policy: STM-only vs STM+LTM
    """
    runner = ExperimentRunner(
        output_dir=config["experiments"]["output_path"],
        random_seed=config["experiments"]["random_seed"]
    )

    results = {}

    # ================================================================
    # EXPERIMENT A: Chunk Size Comparison
    # ================================================================
    print("\n" + "="*70)
    print("EXPERIMENT A: Chunk Size Comparison (256 vs 1024)")
    print("="*70)

    # A1: Chunk size 256
    config_a1 = {
        "chunking_strategy": "fixed",
        "chunk_size": 256,
        "chunk_overlap": 50,
        "embedding_model": "text-embedding-3-small",
        "use_rag": True,
        "use_ltm": True,
        "save_to_ltm": True,
        "top_k": 5,
        "similarity_threshold": 0.7,
        "llm_model": "gpt-4o",
        "stm_config": {"max_tokens": 4000, "window_size": 10},
        "ltm_config": {"min_salience_score": 0.5}
    }
    results["A1_chunk_256"] = runner.run_experiment(
        "A1_chunk_256", config_a1, questions, documents
    )

    # A2: Chunk size 1024
    config_a2 = config_a1.copy()
    config_a2["chunk_size"] = 1024
    config_a2["chunk_overlap"] = 100
    results["A2_chunk_1024"] = runner.run_experiment(
        "A2_chunk_1024", config_a2, questions, documents
    )

    # ================================================================
    # EXPERIMENT B: Chunking Strategy Comparison
    # ================================================================
    print("\n" + "="*70)
    print("EXPERIMENT B: Chunking Strategy (Fixed vs Recursive)")
    print("="*70)

    # B1: Fixed chunking
    config_b1 = {
        "chunking_strategy": "fixed",
        "chunk_size": 512,
        "chunk_overlap": 50,
        "embedding_model": "text-embedding-3-small",
        "use_rag": True,
        "use_ltm": True,
        "save_to_ltm": True,
        "top_k": 5,
        "similarity_threshold": 0.7,
        "llm_model": "gpt-4o",
        "stm_config": {"max_tokens": 4000, "window_size": 10},
        "ltm_config": {"min_salience_score": 0.5}
    }
    results["B1_fixed"] = runner.run_experiment(
        "B1_fixed", config_b1, questions, documents
    )

    # B2: Recursive chunking
    config_b2 = config_b1.copy()
    config_b2["chunking_strategy"] = "recursive"
    results["B2_recursive"] = runner.run_experiment(
        "B2_recursive", config_b2, questions, documents
    )

    # ================================================================
    # EXPERIMENT C: Embedding Model Comparison
    # ================================================================
    print("\n" + "="*70)
    print("EXPERIMENT C: Embedding Model (Small vs Large)")
    print("="*70)

    # C1: Small embedding model
    config_c1 = {
        "chunking_strategy": "fixed",
        "chunk_size": 512,
        "chunk_overlap": 50,
        "embedding_model": "text-embedding-3-small",
        "use_rag": True,
        "use_ltm": True,
        "save_to_ltm": True,
        "top_k": 5,
        "similarity_threshold": 0.7,
        "llm_model": "gpt-4o",
        "stm_config": {"max_tokens": 4000, "window_size": 10},
        "ltm_config": {"min_salience_score": 0.5}
    }
    results["C1_embed_small"] = runner.run_experiment(
        "C1_embed_small", config_c1, questions, documents
    )

    # C2: Large embedding model
    config_c2 = config_c1.copy()
    config_c2["embedding_model"] = "text-embedding-3-large"
    results["C2_embed_large"] = runner.run_experiment(
        "C2_embed_large", config_c2, questions, documents
    )

    # ================================================================
    # EXPERIMENT D: Memory Policy Comparison
    # ================================================================
    print("\n" + "="*70)
    print("EXPERIMENT D: Memory Policy (STM-only vs STM+LTM)")
    print("="*70)

    # D1: STM only
    config_d1 = {
        "chunking_strategy": "fixed",
        "chunk_size": 512,
        "chunk_overlap": 50,
        "embedding_model": "text-embedding-3-small",
        "use_rag": True,
        "use_ltm": False,  # Disable LTM
        "save_to_ltm": False,
        "top_k": 5,
        "similarity_threshold": 0.7,
        "llm_model": "gpt-4o",
        "stm_config": {"max_tokens": 4000, "window_size": 10},
        "ltm_config": {"min_salience_score": 0.5}
    }
    results["D1_stm_only"] = runner.run_experiment(
        "D1_stm_only", config_d1, questions, documents
    )

    # D2: STM + LTM
    config_d2 = config_d1.copy()
    config_d2["use_ltm"] = True
    config_d2["save_to_ltm"] = True
    results["D2_stm_ltm"] = runner.run_experiment(
        "D2_stm_ltm", config_d2, questions, documents
    )

    return results, runner


def generate_comparison_plots(runner: ExperimentRunner, results: dict):
    """Generate comparison plots for all experiments"""
    print("\n" + "="*70)
    print("Generating Comparison Plots")
    print("="*70)

    # Experiment A: Chunk Size
    runner.plot_comparison(
        ["A1_chunk_256", "A2_chunk_1024"],
        "semantic_similarity_mean",
        title="Experiment A: Chunk Size - Semantic Similarity",
        save_path="results/plot_A_similarity.png"
    )
    runner.plot_comparison(
        ["A1_chunk_256", "A2_chunk_1024"],
        "latency_p50",
        title="Experiment A: Chunk Size - Latency (p50)",
        save_path="results/plot_A_latency.png"
    )

    # Experiment B: Chunking Strategy
    runner.plot_comparison(
        ["B1_fixed", "B2_recursive"],
        "semantic_similarity_mean",
        title="Experiment B: Chunking Strategy - Semantic Similarity",
        save_path="results/plot_B_similarity.png"
    )

    # Experiment C: Embedding Model
    runner.plot_comparison(
        ["C1_embed_small", "C2_embed_large"],
        "semantic_similarity_mean",
        title="Experiment C: Embedding Model - Semantic Similarity",
        save_path="results/plot_C_similarity.png"
    )
    runner.plot_comparison(
        ["C1_embed_small", "C2_embed_large"],
        "cost_mean",
        title="Experiment C: Embedding Model - Cost",
        save_path="results/plot_C_cost.png"
    )

    # Experiment D: Memory Policy
    runner.plot_comparison(
        ["D1_stm_only", "D2_stm_ltm"],
        "semantic_similarity_mean",
        title="Experiment D: Memory Policy - Semantic Similarity",
        save_path="results/plot_D_similarity.png"
    )

    print("\nAll plots generated successfully!")


def main():
    """Main execution function"""
    print("="*70)
    print("Agent Memory System - Ablation Experiments")
    print("="*70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Load configuration
    config = load_config()

    # Load questions
    questions = load_questions()
    print(f"Loaded {len(questions)} questions")

    # Setup corpus (download and process papers)
    documents = setup_corpus(config, force_download=False)

    # Run all experiments
    results, runner = run_all_experiments(config, questions, documents)

    # Generate comparison plots
    generate_comparison_plots(runner, results)

    # Generate comprehensive report
    all_experiments = [
        "A1_chunk_256", "A2_chunk_1024",
        "B1_fixed", "B2_recursive",
        "C1_embed_small", "C2_embed_large",
        "D1_stm_only", "D2_stm_ltm"
    ]
    report = runner.generate_report(all_experiments)

    print("\n" + "="*70)
    print("All Experiments Completed!")
    print("="*70)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {runner.output_dir}")
    print(f"Report: {runner.output_dir / 'comparison_report.md'}")

    # Print summary
    print("\n" + "="*70)
    print("Quick Summary")
    print("="*70)
    df = runner.compare_experiments(
        all_experiments,
        ["semantic_similarity_mean", "latency_p50", "cost_mean"]
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
