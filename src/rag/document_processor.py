"""
Document Processor
Handles PDF parsing and text extraction
"""
from pathlib import Path
from typing import List, Dict
import pypdf
from tqdm import tqdm
import re


class DocumentProcessor:
    """Process documents (PDFs) for RAG pipeline"""

    def __init__(self, corpus_path: str = "data/corpus"):
        self.corpus_path = Path(corpus_path)

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF file

        Args:
            pdf_path: Path to PDF file

        Returns:
            Extracted text
        """
        try:
            with open(pdf_path, 'rb') as file:
                reader = pypdf.PdfReader(file)
                text_parts = []

                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)

                full_text = '\n\n'.join(text_parts)
                # Clean up text
                full_text = self._clean_text(full_text)
                return full_text

        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return ""

    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove page numbers and headers (simple heuristic)
        text = re.sub(r'\n\d+\n', '\n', text)
        # Fix hyphenation
        text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
        return text.strip()

    def process_corpus(self, metadata: List[Dict]) -> List[Dict]:
        """
        Process all documents in corpus

        Args:
            metadata: List of paper metadata

        Returns:
            List of processed documents with text
        """
        processed_docs = []

        print("Processing documents...")
        for paper in tqdm(metadata, desc="Extracting text from PDFs"):
            pdf_path = paper.get("pdf_path")

            if not pdf_path or not Path(pdf_path).exists():
                print(f"PDF not found: {pdf_path}")
                continue

            text = self.extract_text_from_pdf(pdf_path)

            if text:
                processed_docs.append({
                    **paper,
                    "text": text,
                    "text_length": len(text)
                })

        print(f"Processed {len(processed_docs)} documents")
        return processed_docs

    def get_document_stats(self, documents: List[Dict]) -> Dict:
        """Get statistics about processed documents"""
        if not documents:
            return {}

        total_chars = sum(doc.get("text_length", 0) for doc in documents)
        avg_length = total_chars / len(documents) if documents else 0

        return {
            "num_documents": len(documents),
            "total_characters": total_chars,
            "avg_length": avg_length,
            "min_length": min(doc.get("text_length", 0) for doc in documents),
            "max_length": max(doc.get("text_length", 0) for doc in documents)
        }


if __name__ == "__main__":
    import json

    # Example usage
    processor = DocumentProcessor()

    # Load metadata
    metadata_file = Path("data/corpus/metadata.json")
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        # Process documents
        docs = processor.process_corpus(metadata)

        # Get stats
        stats = processor.get_document_stats(docs)
        print("\nDocument Statistics:")
        print(json.dumps(stats, indent=2))
    else:
        print("No metadata found. Please run corpus_manager.py first.")
