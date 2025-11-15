"""Quick test to verify installation"""
import sys

print("Testing imports...")

try:
    # Core imports
    from src.memory import ShortTermMemory, LongTermMemory, EntityMemory
    print("✓ Memory systems")

    from src.chunking import FixedSizeChunking, RecursiveChunking
    print("✓ Chunking strategies")

    from src.agent import MemoryAgent
    print("✓ Agent")

    # Check if dependencies are installed
    import openai
    print("✓ openai")

    import chromadb
    print("✓ chromadb")

    import tiktoken
    print("✓ tiktoken")

    from src.rag import VectorStore, Retriever
    print("✓ RAG pipeline")

    from src.evaluation import EvaluationMetrics, ExperimentRunner
    print("✓ Evaluation framework")

    print("\n✓ All tests passed! Ready to run.")
    sys.exit(0)

except ImportError as e:
    print(f"\n❌ Import error: {e}")
    print("\nPlease run: pip install -r requirements.txt")
    sys.exit(1)
except Exception as e:
    print(f"\n❌ Error: {e}")
    sys.exit(1)
