# Agent Memory System with RAG

A complete implementation of a stateful LLM agent with short-term memory (STM), long-term memory (LTM), entity memory, and RAG for answering questions about AI/ML research papers.

## Overview

This project implements a complete memory-augmented agent system that:
- Maintains **short-term memory** for conversational context
- Persists **long-term memory** across sessions
- Tracks **entities and relationships** in a knowledge graph
- Uses **RAG** to retrieve relevant information from a corpus of AI/ML papers
- Includes comprehensive **evaluation framework** with ablation studies

## Features

### Memory Systems

#### 1. Short-Term Memory (STM)
- Token-budgeted rolling buffer
- Configurable window size
- Summarization support
- Automatic context management

#### 2. Long-Term Memory (LTM)
- SQLite-based persistence
- Salience scoring for importance
- Session tracking
- Task outcome recording
- Fact retrieval with recency weighting

#### 3. Entity Memory
- Entity extraction and tracking
- Relationship management
- Knowledge graph construction
- Co-occurrence detection

### RAG Pipeline

#### Document Processing
- Automatic paper download from arXiv
- PDF text extraction
- Multiple chunking strategies:
  - Fixed-size chunking
  - Recursive chunking
  - Structure-aware chunking

#### Vector Store
- ChromaDB integration
- Multiple embedding model support
- Metadata filtering
- Similarity search

#### Retrieval
- Top-k retrieval
- Similarity thresholding
- Context formatting
- Optional reranking

### Evaluation Framework

#### Metrics
- **Retrieval Quality**: Hit-rate@k, MRR, Precision@k
- **Answer Quality**: Semantic similarity, ROUGE-L, rubric scoring
- **Performance**: Latency (p50/p95)
- **Cost**: Token counting and cost estimation

#### Ablation Studies
- **A. Chunk Size**: 256 vs 1024 tokens
- **B. Chunking Strategy**: Fixed vs Recursive
- **C. Embeddings**: text-embedding-3-small vs text-embedding-3-large
- **D. Memory Policy**: STM-only vs STM+LTM

## Project Structure

```
C6/
├── src/
│   ├── agent.py                    # Main agent orchestration
│   ├── corpus_manager.py           # arXiv paper downloading
│   ├── chunking.py                 # Chunking strategies
│   ├── memory/
│   │   ├── short_term_memory.py    # STM implementation
│   │   ├── long_term_memory.py     # LTM implementation
│   │   └── entity_memory.py        # Entity tracking
│   ├── rag/
│   │   ├── document_processor.py   # PDF processing
│   │   ├── vector_store.py         # ChromaDB interface
│   │   └── retriever.py            # Retrieval logic
│   └── evaluation/
│       ├── metrics.py              # Evaluation metrics
│       └── experiment_runner.py    # Experiment orchestration
├── data/
│   ├── questions.json              # Evaluation question set
│   ├── corpus/                     # Downloaded papers
│   ├── ltm.db                      # Long-term memory database
│   └── entities.db                 # Entity memory database
├── results/                        # Experiment results
├── config.yaml                     # Configuration file
├── requirements.txt                # Dependencies
├── run_experiments.py              # Run all ablation studies
└── README.md                       # This file
```

## Installation

### Prerequisites
- Python 3.8+
- OpenAI API key

### Setup

1. **Clone the repository**
```bash
cd "c:\AUB\fall 26\eece 503p\C6"
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
Create a `.env` file in the project root with your OpenAI API key:
```
OPENAI_API_KEY=sk-...
```

## Usage

### Running Experiments

To run all ablation studies (A, B, C, D):

```bash
python run_experiments.py
```

This will:
1. Download 20 AI/ML papers from arXiv
2. Run 8 experiments (2 configurations per ablation study)
3. Generate comparison plots
4. Create a comprehensive report

**Note**: This will make API calls to OpenAI and may take 30-60 minutes depending on corpus size.

### Running Individual Components

#### Download Corpus Only
```python
from src.corpus_manager import CorpusManager

manager = CorpusManager(max_papers=10)
papers = manager.fetch_papers([
    "machine learning",
    "deep learning"
])
```

#### Test RAG Pipeline
```python
from src.rag import VectorStore, Retriever
from src.chunking import FixedSizeChunking

# Create chunks
chunker = FixedSizeChunking(chunk_size=512)
chunks = chunker.chunk(text, metadata={"doc_id": "1"})

# Index
store = VectorStore(embedding_model="text-embedding-3-small")
store.add_documents(chunks)

# Retrieve
retriever = Retriever(store, top_k=5)
results = retriever.retrieve("What is machine learning?")
```

#### Test Agent
```python
from src.agent import MemoryAgent

agent = MemoryAgent(
    stm_config={"max_tokens": 2000},
    ltm_config={"min_salience_score": 0.5},
    retriever=retriever
)

result = agent.answer("Explain transformers")
print(result["answer"])
```

## Configuration

Edit `config.yaml` to customize:

```yaml
# LLM Settings
llm:
  model: "gpt-4o"
  temperature: 0.7

# Embeddings
embeddings:
  small:
    model: "text-embedding-3-small"
  large:
    model: "text-embedding-3-large"

# Memory
stm:
  max_tokens: 4000
  window_size: 10

ltm:
  min_salience_score: 0.5

# RAG
rag:
  top_k: 5
  similarity_threshold: 0.7

# Corpus
corpus:
  max_papers: 20
  topics:
    - "machine learning"
    - "deep learning"
    - "natural language processing"
```

## Experiments

### Experiment A: Chunk Size
**Question**: How does chunk size affect retrieval and answer quality?

**Configurations**:
- A1: 256 tokens
- A2: 1024 tokens

**Hypothesis**: Smaller chunks provide more precise retrieval but may lack context. Larger chunks capture more context but may introduce noise.

### Experiment B: Chunking Strategy
**Question**: Which chunking strategy works best?

**Configurations**:
- B1: Fixed-size chunking
- B2: Recursive chunking (structure-aware)

**Hypothesis**: Recursive chunking preserves semantic boundaries better than fixed-size.

### Experiment C: Embedding Model
**Question**: Is the larger embedding model worth the cost?

**Configurations**:
- C1: text-embedding-3-small (1536 dimensions)
- C2: text-embedding-3-large (3072 dimensions)

**Hypothesis**: Larger model provides better semantic understanding but at higher cost.

### Experiment D: Memory Policy
**Question**: Does long-term memory improve performance?

**Configurations**:
- D1: STM only
- D2: STM + LTM

**Hypothesis**: LTM enables the agent to remember facts across questions, improving coherence.

## Results

After running experiments, find results in:

- `results/` - Individual experiment JSON files
- `results/comparison_report.md` - Comprehensive comparison report
- `results/plot_*.png` - Comparison visualizations

### Key Metrics

- **Hit Rate@5**: Did relevant chunks appear in top-5?
- **Semantic Similarity**: How similar is the answer to reference?
- **Latency (p50/p95)**: Response time percentiles
- **Cost**: Estimated API cost per query

## Evaluation Question Set

20 questions covering:
- ML/DL fundamentals
- Neural network architectures
- NLP concepts
- Computer vision
- Reinforcement learning

See `data/questions.json` for the complete set.

## Design Decisions

### Why ChromaDB?
- Easy to use and well-documented
- Local persistence
- Good performance for medium-scale applications
- Active development and community

### Why SQLite for LTM?
- Simple, reliable, serverless
- No additional infrastructure needed
- Good for structured data (facts, sessions)
- Easy to query and analyze

### Why OpenAI Embeddings?
- High quality semantic representations
- Multiple model sizes for comparison
- Well-supported and documented
- Good balance of performance and cost

### Chunking Strategy Selection
- **Fixed**: Simple, predictable, good baseline
- **Recursive**: Preserves semantic boundaries
- **Structure-aware**: Best for academic papers but more complex

## Limitations & Future Work

### Current Limitations
- Entity extraction uses simple regex patterns (could use spaCy/NER models)
- Summarization in STM is simplified (could use LLM)
- No hybrid retrieval (dense + sparse)
- Limited error handling for API failures

### Future Enhancements
1. **Hybrid Retrieval**: Combine dense and sparse (BM25) retrieval
2. **Re-ranking**: Use cross-encoder models for better ranking
3. **Memory Decay**: Implement time-based forgetting in LTM
4. **Answer Grounding**: Add source citations in answers
5. **Knowledge Graph Joins**: Combine vector search with entity graph traversal
6. **Advanced NER**: Use transformer-based entity extraction
7. **Caching**: Cache embeddings to reduce API costs
8. **Async Processing**: Parallel document processing and embedding

## Troubleshooting

### API Key Issues
```
Error: Incorrect API key provided
```
**Solution**: Check `.env` file contains valid OpenAI API key

### Out of Memory
```
MemoryError during embedding
```
**Solution**: Reduce batch size in `vector_store.py` or chunk size

### Rate Limiting
```
RateLimitError: You exceeded your current quota
```
**Solution**: Add delays between API calls or upgrade OpenAI plan

### Import Errors
```
ModuleNotFoundError: No module named 'chromadb'
```
**Solution**: Ensure virtual environment is activated and requirements installed

## Performance Benchmarks

Approximate performance on a standard laptop:

- **Corpus Download**: ~5-10 min for 20 papers
- **Document Processing**: ~30 sec for 20 papers
- **Embedding**: ~2-3 min for 500 chunks
- **Single Query**: ~3-5 sec (with RAG)
- **Full Experiment (20 questions)**: ~5-7 min

## Cost Estimates

For 20 questions with RAG:

- **GPT-4o**: ~$0.10-0.15 per experiment
- **Embeddings (small)**: ~$0.001-0.002 per experiment
- **Embeddings (large)**: ~$0.008-0.01 per experiment

Total for all 8 experiments: ~$1-2

## Contributing

This is an academic assignment. For questions or issues:
1. Check this README
2. Review code comments
3. Check `results/comparison_report.md` for experiment insights

## License

Educational use only. AI/ML papers are subject to their respective licenses.

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer architecture
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

## Acknowledgments

Built for EECE 503P - Assignment 6
Fall 2026 - American University of Beirut

---

**Happy experimenting! 🚀**
