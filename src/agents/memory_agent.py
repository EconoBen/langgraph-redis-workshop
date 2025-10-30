"""
Memory-Enhanced Agent

An agent with full memory capabilities: semantic, episodic, and procedural memory.
This demonstrates how to build agents that remember facts, learn from interactions,
and adapt their behavior over time.

Features:
- Semantic memory for facts and preferences
- Episodic memory for conversation history
- Procedural memory for learned strategies
- Cross-thread memory persistence

Examples:
    >>> from langgraph.store.memory import InMemoryStore
    >>> store = InMemoryStore()
    >>> agent = MemoryAgent(llm, store, user_id="alice")
    >>> response = agent.chat("My favorite color is blue")
    >>> # Later, in a different thread...
    >>> response = agent.chat("What's my favorite color?", thread_id="thread_2")
"""

from typing import Optional, Dict, Any, List
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from src.memory import SemanticMemory, EpisodicMemory, ProceduralMemory


class MemoryAgent:
    """
    Agent with comprehensive memory capabilities.

    Integrates all three memory types to create an agent that:
    - Remembers facts across conversations (semantic)
    - Maintains conversation context (episodic)
    - Learns successful interaction patterns (procedural)

    Args:
        llm: Language model instance
        store: LangGraph store for long-term memory
        user_id: Unique identifier for the user
        checkpointer: Optional checkpointer (defaults to InMemorySaver)
        enable_semantic: Enable semantic memory (default: True)
        enable_procedural: Enable procedural memory (default: True)

    Examples:
        >>> store = InMemoryStore()
        >>> agent = MemoryAgent(llm, store, user_id="user_123")
        >>>
        >>> # Store a fact
        >>> agent.chat("I'm a Python developer", thread_id="thread_1")
        >>>
        >>> # Later, in different thread
        >>> agent.chat("What do I do for work?", thread_id="thread_2")
        >>> # Agent remembers: "You're a Python developer"
    """

    def __init__(
        self,
        llm: BaseChatModel,
        store: BaseStore,
        user_id: str,
        checkpointer: Optional[Any] = None,
        enable_semantic: bool = True,
        enable_procedural: bool = True
    ):
        self.llm = llm
        self.store = store
        self.user_id = user_id
        self.checkpointer = checkpointer or InMemorySaver()

        # Initialize memory systems
        self.semantic_memory = SemanticMemory(store, user_id) if enable_semantic else None
        self.episodic_memory = EpisodicMemory(checkpointer)
        self.procedural_memory = ProceduralMemory(store, agent_id=f"agent_{user_id}") if enable_procedural else None

        # Build graph
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        """Build the LangGraph with memory integration."""

        def memory_retrieval_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
            """Retrieve relevant memories before generating response."""
            if not self.semantic_memory:
                return state

            # Get last user message
            last_message = None
            for msg in reversed(state["messages"]):
                if isinstance(msg, HumanMessage):
                    last_message = msg.content
                    break

            if not last_message:
                return state

            # Search semantic memory
            relevant_memories = self.semantic_memory.search(last_message, limit=5)

            if relevant_memories:
                # Add memory context as system message
                memory_text = "What I remember about you:\n"
                for key, value, score in relevant_memories:
                    memory_text += f"- {key}: {value}\n"

                # Insert at beginning if not already there
                if not any(isinstance(msg, SystemMessage) and "remember" in msg.content for msg in state["messages"]):
                    return {
                        "messages": [SystemMessage(content=memory_text)] + state["messages"]
                    }

            return state

        def chatbot_node(state: MessagesState):
            """Generate response using LLM."""
            response = self.llm.invoke(state["messages"])
            return {"messages": [response]}

        def memory_storage_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
            """Extract and store important information after conversation."""
            if not self.semantic_memory:
                return state

            # Get last exchange
            last_user_msg = None
            last_ai_msg = None

            for msg in reversed(state["messages"]):
                if isinstance(msg, AIMessage) and not last_ai_msg:
                    last_ai_msg = msg.content
                elif isinstance(msg, HumanMessage) and not last_user_msg:
                    last_user_msg = msg.content

                if last_user_msg and last_ai_msg:
                    break

            # Simple heuristic: detect facts worth storing
            if last_user_msg:
                memorable_patterns = [
                    "my name is", "i am", "i work", "i love", "i like",
                    "i prefer", "my favorite", "i'm a", "i do"
                ]

                user_msg_lower = last_user_msg.lower()

                for pattern in memorable_patterns:
                    if pattern in user_msg_lower:
                        # Extract and store (simplified)
                        # In production, use LLM to extract structured facts
                        self.semantic_memory.store_fact(
                            key=f"fact_{len(self.semantic_memory.recall_all())}",
                            value=last_user_msg,
                            category="conversation_extract",
                            confidence=0.8
                        )
                        break

            return state

        # Build graph
        builder = StateGraph(MessagesState)
        builder.add_node("retrieve_memory", memory_retrieval_node)
        builder.add_node("chatbot", chatbot_node)
        builder.add_node("store_memory", memory_storage_node)

        builder.add_edge(START, "retrieve_memory")
        builder.add_edge("retrieve_memory", "chatbot")
        builder.add_edge("chatbot", "store_memory")
        builder.add_edge("store_memory", END)

        # Compile with checkpointer and store
        return builder.compile(checkpointer=self.checkpointer, store=self.store)

    def chat(
        self,
        message: str,
        thread_id: str = "default",
        record_strategy: bool = True
    ) -> str:
        """
        Send a message and get response with full memory integration.

        Args:
            message: User message
            thread_id: Thread identifier
            record_strategy: Whether to record this interaction for procedural memory

        Returns:
            Assistant's response

        Examples:
            >>> response = agent.chat("I love Italian food", thread_id="conv_1")
            >>> # Memory stored automatically
            >>>
            >>> # Later, different thread
            >>> response = agent.chat("What food do I like?", thread_id="conv_2")
            >>> print(response)  # "You love Italian food"
        """
        import time
        start_time = time.time()

        config = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": self.user_id
            }
        }

        # Invoke graph
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config
        )

        # Extract response
        last_message = result["messages"][-1]
        response = last_message.content

        # Record procedural memory (simplified)
        if record_strategy and self.procedural_memory:
            latency = time.time() - start_time
            # Simple success metric: response generated
            self.procedural_memory.record_success(
                task_type="conversation",
                approach={"style": "conversational"},
                response_time=latency
            )

        return response

    def store_fact(self, key: str, value: Any, category: str = "manual") -> None:
        """
        Manually store a fact in semantic memory.

        Args:
            key: Fact identifier
            value: Fact value
            category: Category for organization

        Examples:
            >>> agent.store_fact("occupation", "Software Engineer", category="profile")
            >>> agent.store_fact("location", "San Francisco", category="profile")
        """
        if self.semantic_memory:
            self.semantic_memory.store_fact(key, value, category=category)

    def recall_fact(self, key: str) -> Optional[Any]:
        """
        Recall a specific fact from semantic memory.

        Args:
            key: Fact identifier

        Returns:
            Fact value or None

        Examples:
            >>> occupation = agent.recall_fact("occupation")
            >>> print(occupation)  # "Software Engineer"
        """
        if self.semantic_memory:
            return self.semantic_memory.recall(key)
        return None

    def get_memory_summary(self) -> Dict[str, Any]:
        """
        Get summary of all memory systems.

        Returns:
            Dictionary with memory statistics

        Examples:
            >>> summary = agent.get_memory_summary()
            >>> print(f"Stored facts: {summary['semantic']['fact_count']}")
        """
        summary = {}

        # Semantic memory
        if self.semantic_memory:
            facts = self.semantic_memory.recall_all()
            summary["semantic"] = {
                "fact_count": len(facts),
                "categories": list(set(f.category for f in facts.values())),
                "sample_facts": [
                    {"key": k, "value": f.value, "category": f.category}
                    for k, f in list(facts.items())[:5]
                ]
            }

        # Episodic memory
        if self.episodic_memory:
            # Note: This would need thread_id to be meaningful
            summary["episodic"] = {
                "available": True,
                "description": "Thread-based conversation history"
            }

        # Procedural memory
        if self.procedural_memory:
            perf_summary = self.procedural_memory.get_performance_summary()
            summary["procedural"] = {
                "strategies_learned": perf_summary["total_strategies"],
                "total_attempts": perf_summary["total_attempts"],
                "success_rate": perf_summary["overall_success_rate"]
            }

        return summary

    def get_memory_context_string(self) -> str:
        """
        Get formatted memory context for display or logging.

        Returns:
            Formatted string with memory contents

        Examples:
            >>> context = agent.get_memory_context_string()
            >>> print(context)
        """
        if self.semantic_memory:
            return self.semantic_memory.get_context_string()
        return "No semantic memory available"

    def export_memories(self) -> Dict[str, Any]:
        """
        Export all memories for backup or analysis.

        Returns:
            Dictionary with all memory data

        Examples:
            >>> memories = agent.export_memories()
            >>> import json
            >>> with open("user_memories.json", "w") as f:
            ...     json.dump(memories, f, indent=2)
        """
        export = {
            "user_id": self.user_id,
            "exported_at": __import__("datetime").datetime.now().isoformat()
        }

        if self.semantic_memory:
            facts = self.semantic_memory.recall_all()
            export["semantic"] = {
                key: fact.to_dict()
                for key, fact in facts.items()
            }

        if self.procedural_memory:
            strategies = self.procedural_memory.get_all_strategies()
            export["procedural"] = [
                strategy.to_dict()
                for strategy in strategies
            ]

        return export


# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from src.utils.llm_provider import get_llm
    from langgraph.store.memory import InMemoryStore

    load_dotenv()

    print("Testing Memory Agent...\n")

    # Create components
    llm = get_llm()
    store = InMemoryStore()

    # Create memory agent
    agent = MemoryAgent(llm, store, user_id="alice")

    # Conversation 1: Share information
    print("=== Conversation 1 (Thread 1) ===")
    print("User: Hi! My name is Alice and I'm a Python developer.")

    response = agent.chat(
        "Hi! My name is Alice and I'm a Python developer.",
        thread_id="thread_1"
    )
    print(f"Assistant: {response}\n")

    # Manually store a preference
    agent.store_fact("favorite_language", "Python", category="preference")
    agent.store_fact("favorite_food", "Pizza", category="preference")

    # Conversation 2: Different thread, memory should persist
    print("=== Conversation 2 (Thread 2) ===")
    print("User: What do you know about me?")

    response = agent.chat(
        "What do you know about me?",
        thread_id="thread_2"
    )
    print(f"Assistant: {response}\n")

    # Show memory summary
    print("=== Memory Summary ===")
    summary = agent.get_memory_summary()

    if "semantic" in summary:
        print(f"\nSemantic Memory:")
        print(f"  Facts stored: {summary['semantic']['fact_count']}")
        print(f"  Categories: {', '.join(summary['semantic']['categories'])}")
        print(f"\n  Sample facts:")
        for fact in summary['semantic']['sample_facts']:
            print(f"    - {fact['key']}: {fact['value']}")

    if "procedural" in summary:
        print(f"\nProcedural Memory:")
        print(f"  Strategies learned: {summary['procedural']['strategies_learned']}")
        print(f"  Success rate: {summary['procedural']['success_rate']:.1%}")

    # Show memory context
    print("\n=== Memory Context String ===")
    context = agent.get_memory_context_string()
    print(context)
