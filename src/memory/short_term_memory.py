"""
Short-Term Memory (STM) Implementation
Maintains working memory within a session with token budgeting
"""
from typing import List, Dict, Optional
import tiktoken
from datetime import datetime
import json


class ShortTermMemory:
    """
    Short-term memory using rolling buffer with token budgeting
    """

    def __init__(
        self,
        max_tokens: int = 4000,
        window_size: int = 10,
        buffer_type: str = "rolling"
    ):
        """
        Initialize STM

        Args:
            max_tokens: Maximum tokens to keep in memory
            window_size: Number of recent messages to keep
            buffer_type: "rolling" or "summarization"
        """
        self.max_tokens = max_tokens
        self.window_size = window_size
        self.buffer_type = buffer_type
        self.messages: List[Dict] = []
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.summary: Optional[str] = None

    def add_message(self, role: str, content: str, metadata: Dict = None):
        """
        Add a message to STM

        Args:
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional metadata
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }

        self.messages.append(message)

        # Enforce token budget
        if self.buffer_type == "rolling":
            self._enforce_rolling_buffer()
        else:
            self._enforce_summarization_buffer()

    def _enforce_rolling_buffer(self):
        """Maintain rolling window of recent messages"""
        # Remove old messages if over window size
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]

        # Also check token count
        while self._count_tokens() > self.max_tokens and len(self.messages) > 1:
            self.messages.pop(0)

    def _enforce_summarization_buffer(self):
        """Use summarization to compress old messages"""
        # This is a simplified version - in production, use LLM for summarization
        while self._count_tokens() > self.max_tokens and len(self.messages) > 2:
            # Take first few messages and create a summary
            to_summarize = self.messages[:3]
            summary_text = self._create_summary(to_summarize)

            # Replace first messages with summary
            self.messages = self.messages[3:]
            if summary_text:
                self.summary = summary_text

    def _create_summary(self, messages: List[Dict]) -> str:
        """
        Create a summary of messages
        In a real implementation, this would use the LLM
        """
        summaries = []
        for msg in messages:
            role = msg['role']
            content = msg['content'][:100]  # Truncate for summary
            summaries.append(f"{role}: {content}...")

        return " | ".join(summaries)

    def _count_tokens(self) -> int:
        """Count total tokens in current messages"""
        total = 0
        for msg in self.messages:
            total += len(self.encoding.encode(msg['content']))
        if self.summary:
            total += len(self.encoding.encode(self.summary))
        return total

    def get_context(self, include_summary: bool = True) -> List[Dict]:
        """
        Get current context for LLM

        Args:
            include_summary: Whether to include summary in context

        Returns:
            List of message dictionaries
        """
        context = []

        # Add summary if exists
        if include_summary and self.summary:
            context.append({
                "role": "system",
                "content": f"Previous conversation summary: {self.summary}"
            })

        # Add recent messages
        for msg in self.messages:
            context.append({
                "role": msg["role"],
                "content": msg["content"]
            })

        return context

    def get_last_n_messages(self, n: int) -> List[Dict]:
        """Get last n messages"""
        return self.messages[-n:] if len(self.messages) >= n else self.messages

    def clear(self):
        """Clear all messages"""
        self.messages = []
        self.summary = None

    def get_stats(self) -> Dict:
        """Get memory statistics"""
        return {
            "num_messages": len(self.messages),
            "total_tokens": self._count_tokens(),
            "max_tokens": self.max_tokens,
            "utilization": self._count_tokens() / self.max_tokens,
            "buffer_type": self.buffer_type,
            "has_summary": self.summary is not None
        }

    def to_dict(self) -> Dict:
        """Serialize to dictionary"""
        return {
            "messages": self.messages,
            "summary": self.summary,
            "config": {
                "max_tokens": self.max_tokens,
                "window_size": self.window_size,
                "buffer_type": self.buffer_type
            }
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'ShortTermMemory':
        """Deserialize from dictionary"""
        config = data.get("config", {})
        stm = cls(
            max_tokens=config.get("max_tokens", 4000),
            window_size=config.get("window_size", 10),
            buffer_type=config.get("buffer_type", "rolling")
        )
        stm.messages = data.get("messages", [])
        stm.summary = data.get("summary")
        return stm

    def save_to_file(self, filepath: str):
        """Save STM to file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_file(cls, filepath: str) -> 'ShortTermMemory':
        """Load STM from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


if __name__ == "__main__":
    # Example usage
    stm = ShortTermMemory(max_tokens=1000, window_size=5)

    # Simulate conversation
    stm.add_message("user", "What is machine learning?")
    stm.add_message("assistant", "Machine learning is a subset of AI that focuses on training algorithms to learn from data...")
    stm.add_message("user", "Can you explain neural networks?")
    stm.add_message("assistant", "Neural networks are computing systems inspired by biological neural networks...")

    # Get context
    context = stm.get_context()
    print("Context for LLM:")
    for msg in context:
        print(f"{msg['role']}: {msg['content'][:50]}...")

    # Get stats
    print("\nMemory Statistics:")
    print(json.dumps(stm.get_stats(), indent=2))
