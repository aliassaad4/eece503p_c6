"""
Main Agent Implementation
Orchestrates STM, LTM, RAG, and Entity Memory
"""
import openai
import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from datetime import datetime
import uuid

from src.memory import ShortTermMemory, LongTermMemory, EntityMemory
from src.rag import VectorStore, Retriever


class MemoryAgent:
    """
    Agent with short-term, long-term, and entity memory + RAG
    """

    def __init__(
        self,
        stm_config: Dict = None,
        ltm_config: Dict = None,
        entity_config: Dict = None,
        retriever: Retriever = None,
        llm_model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: int = 1500
    ):
        """
        Initialize agent

        Args:
            stm_config: Short-term memory configuration
            ltm_config: Long-term memory configuration
            entity_config: Entity memory configuration
            retriever: RAG retriever instance
            llm_model: LLM model to use
            temperature: LLM temperature
            max_tokens: Max tokens for LLM response
        """
        load_dotenv()

        # Initialize LLM
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.llm_model = llm_model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Initialize memory systems
        stm_config = stm_config or {}
        self.stm = ShortTermMemory(**stm_config)

        ltm_config = ltm_config or {}
        self.ltm = LongTermMemory(**ltm_config)

        entity_config = entity_config or {}
        self.entity_memory = EntityMemory(**entity_config)

        # RAG retriever
        self.retriever = retriever

        # Session management
        self.session_id = str(uuid.uuid4())
        self.ltm.start_session(self.session_id)

    def _generate_response(self, messages: List[Dict]) -> str:
        """Generate response using LLM"""
        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {e}"

    def _calculate_salience(self, content: str, response: str) -> float:
        """
        Calculate salience score for content
        Simple heuristic - in production use more sophisticated methods
        """
        # Factors: length, presence of key terms, etc.
        score = 0.5  # Base score

        # Increase score for technical terms
        technical_terms = ["model", "learning", "neural", "training", "accuracy", "precision"]
        for term in technical_terms:
            if term.lower() in content.lower():
                score += 0.05

        # Cap at 1.0
        return min(score, 1.0)

    def answer(
        self,
        question: str,
        use_rag: bool = True,
        use_ltm: bool = True,
        use_entity_memory: bool = True,
        save_to_ltm: bool = True
    ) -> Dict:
        """
        Answer a question using all memory systems

        Args:
            question: User question
            use_rag: Whether to use RAG retrieval
            use_ltm: Whether to use long-term memory
            use_entity_memory: Whether to use entity memory
            save_to_ltm: Whether to save to LTM after answering

        Returns:
            Dictionary with answer and metadata
        """
        start_time = datetime.now()

        # Add question to STM
        self.stm.add_message("user", question)

        # Build context
        context_parts = []

        # 1. Retrieve from RAG
        retrieved_chunks = []
        if use_rag and self.retriever:
            retrieved_chunks = self.retriever.retrieve(question)
            if retrieved_chunks:
                rag_context = self.retriever.format_context(retrieved_chunks)
                context_parts.append(f"# Retrieved Context:\n{rag_context}")

        # 2. Retrieve from LTM
        ltm_facts = []
        if use_ltm:
            ltm_facts = self.ltm.retrieve_facts(query=question, limit=5)
            if ltm_facts:
                ltm_context = "\n".join([f"- {fact['content']}" for fact in ltm_facts])
                context_parts.append(f"# Relevant Facts from Memory:\n{ltm_context}")

        # 3. Get entity information
        entities_found = []
        if use_entity_memory:
            entities_found = self.entity_memory.process_text(question)
            if entities_found:
                entity_info = []
                for entity in entities_found[:5]:  # Top 5 entities
                    relations = self.entity_memory.get_relations(entity["name"])
                    if relations:
                        rel_desc = ", ".join([f"{r['relation_type']} {r['target_name']}" for r in relations[:3]])
                        entity_info.append(f"- {entity['name']} ({entity['entity_type']}): {rel_desc}")

                if entity_info:
                    context_parts.append(f"# Entity Knowledge:\n" + "\n".join(entity_info))

        # Build messages for LLM
        messages = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant with access to academic papers and memory about previous interactions. "
                          "Use the provided context to answer questions accurately. If you don't know something, say so."
            }
        ]

        # Add context if available
        if context_parts:
            messages.append({
                "role": "system",
                "content": "\n\n".join(context_parts)
            })

        # Add conversation history from STM
        messages.extend(self.stm.get_context(include_summary=True))

        # Generate response
        answer = self._generate_response(messages)

        # Add response to STM
        self.stm.add_message("assistant", answer)

        # Save to LTM if enabled
        if save_to_ltm:
            salience = self._calculate_salience(question + " " + answer, answer)
            self.ltm.save_fact(
                content=f"Q: {question}\nA: {answer[:200]}...",
                source="conversation",
                salience_score=salience,
                metadata={
                    "question": question,
                    "session_id": self.session_id,
                    "timestamp": datetime.now().isoformat()
                }
            )

            # Save task outcome
            self.ltm.save_task_outcome(
                task_description=f"Answer question: {question[:100]}",
                outcome=answer[:200],
                success=True,
                session_id=self.session_id
            )

        # Calculate metrics
        end_time = datetime.now()
        latency = (end_time - start_time).total_seconds()

        return {
            "question": question,
            "answer": answer,
            "metadata": {
                "latency": latency,
                "num_retrieved_chunks": len(retrieved_chunks),
                "num_ltm_facts": len(ltm_facts),
                "num_entities": len(entities_found),
                "session_id": self.session_id,
                "timestamp": end_time.isoformat()
            },
            "retrieved_chunks": retrieved_chunks,
            "ltm_facts": ltm_facts,
            "entities": entities_found
        }

    def get_conversation_summary(self) -> str:
        """Get summary of current conversation"""
        messages = self.stm.get_last_n_messages(5)
        summary_parts = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"][:100]
            summary_parts.append(f"{role}: {content}...")

        return "\n".join(summary_parts)

    def end_session(self):
        """End current session"""
        summary = self.get_conversation_summary()
        self.ltm.end_session(self.session_id, summary=summary)

    def get_stats(self) -> Dict:
        """Get statistics from all memory systems"""
        return {
            "stm": self.stm.get_stats(),
            "ltm": self.ltm.get_stats(),
            "entity_memory": self.entity_memory.get_stats(),
            "session_id": self.session_id
        }

    def reset_stm(self):
        """Reset short-term memory"""
        self.stm.clear()

    def new_session(self):
        """Start a new session"""
        self.end_session()
        self.session_id = str(uuid.uuid4())
        self.ltm.start_session(self.session_id)
        self.reset_stm()


if __name__ == "__main__":
    import json

    # Example usage
    load_dotenv()

    # Create a simple agent without RAG for testing
    agent = MemoryAgent(
        stm_config={"max_tokens": 2000, "window_size": 5},
        ltm_config={"min_salience_score": 0.4}
    )

    # Ask some questions
    questions = [
        "What is machine learning?",
        "How does deep learning differ from traditional machine learning?",
        "What are some applications of neural networks?"
    ]

    for question in questions:
        print(f"\nQ: {question}")
        result = agent.answer(question, use_rag=False)
        print(f"A: {result['answer'][:200]}...")
        print(f"Latency: {result['metadata']['latency']:.2f}s")

    # Get stats
    print("\n" + "="*50)
    print("Agent Statistics:")
    print("="*50)
    print(json.dumps(agent.get_stats(), indent=2))

    # End session
    agent.end_session()
