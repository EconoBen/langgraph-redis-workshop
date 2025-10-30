"""
Basic Chatbot Agent

A simple conversational agent without persistent memory. This demonstrates
the baseline functionality before adding memory and caching optimizations.

Use this as:
- Starting point for understanding LangGraph basics
- Baseline for cost/performance comparisons
- Simple stateless chatbot applications

Examples:
    >>> from src.utils.llm_provider import get_llm
    >>> llm = get_llm()
    >>> chatbot = BasicChatbot(llm)
    >>> response = chatbot.chat("Hello! How are you?")
"""

from typing import List, Optional, Dict, Any
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.language_models import BaseChatModel


class BasicChatbot:
    """
    Basic chatbot without long-term memory.

    This agent maintains conversation history within a thread using
    InMemorySaver, but doesn't have semantic/episodic/procedural memory
    or caching. Perfect for understanding the baseline.

    Args:
        llm: Language model instance
        checkpointer: Optional checkpointer (defaults to InMemorySaver)

    Examples:
        >>> llm = get_llm(provider="anthropic")
        >>> chatbot = BasicChatbot(llm)
        >>>
        >>> # Start conversation
        >>> response = chatbot.chat("Hi, my name is Alice")
        >>> print(response)
        >>>
        >>> # Continue in same thread
        >>> response = chatbot.chat("What's my name?")
        >>> print(response)  # Will remember "Alice" within thread
    """

    def __init__(
        self,
        llm: BaseChatModel,
        checkpointer: Optional[Any] = None
    ):
        self.llm = llm
        self.checkpointer = checkpointer or InMemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        """Build the LangGraph state graph."""

        def chatbot_node(state: MessagesState):
            """Process messages and generate response."""
            response = self.llm.invoke(state["messages"])
            return {"messages": [response]}

        # Build graph
        builder = StateGraph(MessagesState)
        builder.add_node("chatbot", chatbot_node)
        builder.add_edge(START, "chatbot")
        builder.add_edge("chatbot", END)

        # Compile with checkpointer for thread-based history
        return builder.compile(checkpointer=self.checkpointer)

    def chat(
        self,
        message: str,
        thread_id: str = "default"
    ) -> str:
        """
        Send a message and get response.

        Args:
            message: User message
            thread_id: Thread identifier for conversation continuity

        Returns:
            Assistant's response text

        Examples:
            >>> response = chatbot.chat("What is Python?")
            >>> print(response)
        """
        config = {"configurable": {"thread_id": thread_id}}

        # Invoke graph
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config
        )

        # Extract response
        last_message = result["messages"][-1]
        return last_message.content

    def stream_chat(
        self,
        message: str,
        thread_id: str = "default"
    ):
        """
        Stream response tokens as they're generated.

        Args:
            message: User message
            thread_id: Thread identifier

        Yields:
            Response chunks

        Examples:
            >>> for chunk in chatbot.stream_chat("Tell me a story"):
            ...     print(chunk, end="", flush=True)
        """
        config = {"configurable": {"thread_id": thread_id}}

        for event in self.graph.stream(
            {"messages": [HumanMessage(content=message)]},
            config=config,
            stream_mode="values"
        ):
            if event["messages"]:
                last_message = event["messages"][-1]
                if isinstance(last_message, AIMessage):
                    yield last_message.content

    def get_conversation_history(self, thread_id: str = "default") -> List[BaseMessage]:
        """
        Get conversation history for a thread.

        Args:
            thread_id: Thread identifier

        Returns:
            List of messages in the conversation

        Examples:
            >>> history = chatbot.get_conversation_history("thread_1")
            >>> for msg in history:
            ...     print(f"{msg.type}: {msg.content}")
        """
        config = {"configurable": {"thread_id": thread_id}}

        try:
            state = self.graph.get_state(config)
            return state.values.get("messages", [])
        except Exception:
            return []

    def clear_history(self, thread_id: str = "default") -> None:
        """
        Clear conversation history for a thread.

        Note: This creates a new thread effectively. Old messages remain
        in checkpoint but won't be retrieved for new conversations.

        Args:
            thread_id: Thread identifier to clear
        """
        # InMemorySaver doesn't support deletion, so we'd need to track
        # cleared threads separately or use a different checkpointer
        # For the workshop, we'll document this limitation
        pass

    def get_state(self, thread_id: str = "default") -> Dict[str, Any]:
        """
        Get current conversation state.

        Args:
            thread_id: Thread identifier

        Returns:
            Dictionary with state information

        Examples:
            >>> state = chatbot.get_state("thread_1")
            >>> print(f"Messages: {len(state['messages'])}")
        """
        config = {"configurable": {"thread_id": thread_id}}

        try:
            state = self.graph.get_state(config)
            return {
                "messages": state.values.get("messages", []),
                "next_node": state.next,
                "checkpoint_id": getattr(state.config.get("configurable", {}), "checkpoint_id", None)
            }
        except Exception:
            return {"messages": [], "next_node": None, "checkpoint_id": None}


# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from src.utils.llm_provider import get_llm

    load_dotenv()

    print("Testing Basic Chatbot...\n")

    # Create chatbot
    llm = get_llm()
    chatbot = BasicChatbot(llm)

    # Conversation 1
    print("=== Conversation 1 (Thread: conversation_1) ===")

    response1 = chatbot.chat(
        "Hi! My name is Alice and I love pizza.",
        thread_id="conversation_1"
    )
    print(f"User: Hi! My name is Alice and I love pizza.")
    print(f"Assistant: {response1}\n")

    response2 = chatbot.chat(
        "What's my name?",
        thread_id="conversation_1"
    )
    print(f"User: What's my name?")
    print(f"Assistant: {response2}\n")

    # Show conversation history
    print("=== Conversation History ===")
    history = chatbot.get_conversation_history("conversation_1")
    print(f"Total messages: {len(history)}")
    for i, msg in enumerate(history, 1):
        role = "User" if msg.type == "human" else "Assistant"
        print(f"{i}. {role}: {msg.content[:80]}...")

    # New conversation in different thread
    print("\n=== Conversation 2 (Thread: conversation_2) ===")
    print("Note: This is a new thread, so the agent won't remember Alice")

    response3 = chatbot.chat(
        "What's my name?",
        thread_id="conversation_2"
    )
    print(f"User: What's my name?")
    print(f"Assistant: {response3}")
    print("\n(No memory of previous conversation - different thread!)")

    # Streaming example
    print("\n=== Streaming Example ===")
    print("User: Tell me a short joke")
    print("Assistant: ", end="", flush=True)

    for chunk in chatbot.stream_chat(
        "Tell me a short joke",
        thread_id="conversation_1"
    ):
        print(chunk, end="", flush=True)
    print("\n")

    # State information
    print("=== State Information ===")
    state = chatbot.get_state("conversation_1")
    print(f"Messages in conversation: {len(state['messages'])}")
    print(f"Next node to execute: {state['next_node']}")
