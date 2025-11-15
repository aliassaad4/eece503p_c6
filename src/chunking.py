"""
Document Chunking Strategies
Implements multiple chunking approaches for RAG
"""
from typing import List, Dict
import re
from dataclasses import dataclass
import tiktoken


@dataclass
class Chunk:
    """Represents a text chunk"""
    text: str
    metadata: Dict
    chunk_id: str
    start_idx: int
    end_idx: int


class ChunkingStrategy:
    """Base class for chunking strategies"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))

    def chunk(self, text: str, metadata: Dict = None) -> List[Chunk]:
        """Override this method in subclasses"""
        raise NotImplementedError


class FixedSizeChunking(ChunkingStrategy):
    """Fixed-size chunking with overlap"""

    def chunk(self, text: str, metadata: Dict = None) -> List[Chunk]:
        """
        Split text into fixed-size chunks with overlap

        Args:
            text: Text to chunk
            metadata: Metadata to attach to chunks

        Returns:
            List of Chunk objects
        """
        if metadata is None:
            metadata = {}

        chunks = []
        tokens = self.encoding.encode(text)

        start_idx = 0
        chunk_counter = 0

        while start_idx < len(tokens):
            # Get chunk tokens
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]

            # Decode to text
            chunk_text = self.encoding.decode(chunk_tokens)

            # Create chunk
            chunk = Chunk(
                text=chunk_text,
                metadata={**metadata, "chunk_strategy": "fixed"},
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_{chunk_counter}",
                start_idx=start_idx,
                end_idx=end_idx
            )
            chunks.append(chunk)

            # Move to next chunk with overlap
            start_idx += self.chunk_size - self.chunk_overlap
            chunk_counter += 1

        return chunks


class RecursiveChunking(ChunkingStrategy):
    """Recursive chunking that tries to split on natural boundaries"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)
        # Separators in order of preference
        self.separators = [
            "\n\n",  # Paragraphs
            "\n",    # Lines
            ". ",    # Sentences
            " ",     # Words
            ""       # Characters
        ]

    def chunk(self, text: str, metadata: Dict = None) -> List[Chunk]:
        """
        Recursively split text on natural boundaries

        Args:
            text: Text to chunk
            metadata: Metadata to attach to chunks

        Returns:
            List of Chunk objects
        """
        if metadata is None:
            metadata = {}

        chunks = []
        chunk_counter = 0

        def _split_text(text: str, start_pos: int = 0) -> List[str]:
            """Recursively split text"""
            if self.count_tokens(text) <= self.chunk_size:
                return [text]

            # Try each separator
            for separator in self.separators:
                if separator in text:
                    splits = text.split(separator)

                    # Reconstruct chunks
                    current_chunk = []
                    current_tokens = 0
                    result_chunks = []

                    for split in splits:
                        split_tokens = self.count_tokens(split + separator)

                        if current_tokens + split_tokens <= self.chunk_size:
                            current_chunk.append(split)
                            current_tokens += split_tokens
                        else:
                            if current_chunk:
                                result_chunks.append(separator.join(current_chunk))

                            # Start new chunk
                            if split_tokens > self.chunk_size:
                                # Need to split this further
                                sub_chunks = _split_text(split, start_pos)
                                result_chunks.extend(sub_chunks)
                                current_chunk = []
                                current_tokens = 0
                            else:
                                current_chunk = [split]
                                current_tokens = split_tokens

                    if current_chunk:
                        result_chunks.append(separator.join(current_chunk))

                    return result_chunks

            # Fallback to character-level splitting
            mid = len(text) // 2
            return [text[:mid], text[mid:]]

        text_chunks = _split_text(text)

        # Create Chunk objects with overlap
        for i, chunk_text in enumerate(text_chunks):
            # Add overlap from previous chunk
            if i > 0 and self.chunk_overlap > 0:
                prev_text = text_chunks[i - 1]
                overlap_tokens = self.encoding.encode(prev_text)[-self.chunk_overlap:]
                overlap_text = self.encoding.decode(overlap_tokens)
                chunk_text = overlap_text + chunk_text

            chunk = Chunk(
                text=chunk_text,
                metadata={**metadata, "chunk_strategy": "recursive"},
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_{chunk_counter}",
                start_idx=i * self.chunk_size,
                end_idx=(i + 1) * self.chunk_size
            )
            chunks.append(chunk)
            chunk_counter += 1

        return chunks


class StructureAwareChunking(ChunkingStrategy):
    """Structure-aware chunking for academic papers (sections, paragraphs)"""

    def chunk(self, text: str, metadata: Dict = None) -> List[Chunk]:
        """
        Split text based on document structure (sections, paragraphs)

        Args:
            text: Text to chunk
            metadata: Metadata to attach to chunks

        Returns:
            List of Chunk objects
        """
        if metadata is None:
            metadata = {}

        chunks = []
        chunk_counter = 0

        # Find section headers (common patterns in academic papers)
        section_pattern = r'\n(?:Abstract|Introduction|Related Work|Methodology|Methods|Results|Discussion|Conclusion|References|Appendix|§\s*\d+)[:\n]'
        sections = re.split(section_pattern, text, flags=re.IGNORECASE)

        for section_idx, section_text in enumerate(sections):
            if not section_text.strip():
                continue

            # If section is too large, split into paragraphs
            if self.count_tokens(section_text) > self.chunk_size:
                paragraphs = section_text.split('\n\n')

                current_chunk_text = []
                current_tokens = 0

                for para in paragraphs:
                    para_tokens = self.count_tokens(para)

                    if current_tokens + para_tokens <= self.chunk_size:
                        current_chunk_text.append(para)
                        current_tokens += para_tokens
                    else:
                        if current_chunk_text:
                            chunk = Chunk(
                                text='\n\n'.join(current_chunk_text),
                                metadata={**metadata, "chunk_strategy": "structure_aware"},
                                chunk_id=f"{metadata.get('doc_id', 'unknown')}_{chunk_counter}",
                                start_idx=chunk_counter * self.chunk_size,
                                end_idx=(chunk_counter + 1) * self.chunk_size
                            )
                            chunks.append(chunk)
                            chunk_counter += 1

                        current_chunk_text = [para]
                        current_tokens = para_tokens

                if current_chunk_text:
                    chunk = Chunk(
                        text='\n\n'.join(current_chunk_text),
                        metadata={**metadata, "chunk_strategy": "structure_aware"},
                        chunk_id=f"{metadata.get('doc_id', 'unknown')}_{chunk_counter}",
                        start_idx=chunk_counter * self.chunk_size,
                        end_idx=(chunk_counter + 1) * self.chunk_size
                    )
                    chunks.append(chunk)
                    chunk_counter += 1
            else:
                chunk = Chunk(
                    text=section_text,
                    metadata={**metadata, "chunk_strategy": "structure_aware"},
                    chunk_id=f"{metadata.get('doc_id', 'unknown')}_{chunk_counter}",
                    start_idx=chunk_counter * self.chunk_size,
                    end_idx=(chunk_counter + 1) * self.chunk_size
                )
                chunks.append(chunk)
                chunk_counter += 1

        return chunks


def get_chunking_strategy(strategy_name: str, chunk_size: int, chunk_overlap: int) -> ChunkingStrategy:
    """Factory function to get chunking strategy"""
    strategies = {
        "fixed": FixedSizeChunking,
        "recursive": RecursiveChunking,
        "structure_aware": StructureAwareChunking
    }

    if strategy_name not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}")

    return strategies[strategy_name](chunk_size, chunk_overlap)
