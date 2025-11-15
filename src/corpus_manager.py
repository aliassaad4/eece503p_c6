"""
Corpus Manager: Handles downloading and managing AI/ML papers from arXiv
"""
import os
import arxiv
import time
from pathlib import Path
from typing import List, Dict
import json
from tqdm import tqdm


class CorpusManager:
    """Manages the corpus of AI/ML papers"""

    def __init__(self, corpus_path: str = "data/corpus", max_papers: int = 20):
        self.corpus_path = Path(corpus_path)
        self.corpus_path.mkdir(parents=True, exist_ok=True)
        self.max_papers = max_papers
        self.metadata_file = self.corpus_path / "metadata.json"

    def fetch_papers(self, topics: List[str]) -> List[Dict]:
        """
        Fetch papers from arXiv based on topics

        Args:
            topics: List of search topics/queries

        Returns:
            List of paper metadata dictionaries
        """
        papers = []
        papers_per_topic = max(1, self.max_papers // len(topics))

        print(f"Fetching {self.max_papers} papers from arXiv...")

        for topic in topics:
            print(f"\nSearching for: {topic}")

            # Create search query
            search = arxiv.Search(
                query=topic,
                max_results=papers_per_topic,
                sort_by=arxiv.SortCriterion.Relevance,
                sort_order=arxiv.SortOrder.Descending
            )

            for result in tqdm(search.results(), total=papers_per_topic, desc=f"Downloading {topic}"):
                try:
                    paper_id = result.entry_id.split('/')[-1]
                    pdf_path = self.corpus_path / f"{paper_id}.pdf"

                    # Download PDF
                    result.download_pdf(dirpath=str(self.corpus_path), filename=f"{paper_id}.pdf")

                    # Store metadata
                    metadata = {
                        "id": paper_id,
                        "title": result.title,
                        "authors": [author.name for author in result.authors],
                        "abstract": result.summary,
                        "published": result.published.isoformat(),
                        "pdf_path": str(pdf_path),
                        "url": result.entry_id,
                        "categories": result.categories,
                        "topic": topic
                    }
                    papers.append(metadata)

                    # Be nice to arXiv servers
                    time.sleep(1)

                except Exception as e:
                    print(f"Error downloading paper: {e}")
                    continue

                if len(papers) >= self.max_papers:
                    break

            if len(papers) >= self.max_papers:
                break

        # Save metadata
        self._save_metadata(papers)
        print(f"\nSuccessfully downloaded {len(papers)} papers")
        return papers

    def _save_metadata(self, papers: List[Dict]):
        """Save paper metadata to JSON file"""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(papers, f, indent=2, ensure_ascii=False)

    def load_metadata(self) -> List[Dict]:
        """Load paper metadata from JSON file"""
        if not self.metadata_file.exists():
            return []

        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def get_corpus_stats(self) -> Dict:
        """Get statistics about the corpus"""
        metadata = self.load_metadata()

        if not metadata:
            return {"total_papers": 0}

        stats = {
            "total_papers": len(metadata),
            "topics": list(set(paper.get("topic", "unknown") for paper in metadata)),
            "date_range": {
                "earliest": min(paper["published"] for paper in metadata),
                "latest": max(paper["published"] for paper in metadata)
            },
            "categories": list(set(
                cat for paper in metadata
                for cat in paper.get("categories", [])
            ))
        }

        return stats


if __name__ == "__main__":
    # Example usage
    manager = CorpusManager(max_papers=20)

    topics = [
        "machine learning",
        "deep learning",
        "natural language processing",
        "computer vision",
        "reinforcement learning"
    ]

    papers = manager.fetch_papers(topics)
    stats = manager.get_corpus_stats()

    print("\n" + "="*50)
    print("Corpus Statistics:")
    print("="*50)
    print(json.dumps(stats, indent=2))
