"""
Episodic Memory Implementation

Episodic memory stores conversation history and contextual information from
interactions. This is managed primarily through LangGraph's checkpointing system
and provides utilities for:
- Conversation summarization
- Context trimming
- History retrieval
- Cross-session continuity

Examples:
    >>> from langgraph.checkpoint.memory import InMemorySaver
    >>> checkpointer = InMemorySaver()
    >>> memory = EpisodicMemory(checkpointer)
    >>> history = memory.get_conversation_history(thread_id="conv_123")
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langchain_core.messages.utils import trim_messages


@dataclass
class ConversationSummary:
    """Summary of a conversation thread."""
    thread_id: str
    message_count: int
    first_message_time: Optional[str]
    last_message_time: Optional[str]
    summary: Optional[str] = None
    topics: Optional[List[str]] = None


class EpisodicMemory:
    """
    Episodic memory manager for conversation history.

    Manages short-term conversation memory using LangGraph checkpointers and
    provides utilities for history management and summarization.

    Args:
        checkpointer: LangGraph checkpoint saver instance
        max_history_length: Maximum number of messages to keep (default: 100)

    Examples:
        >>> checkpointer = InMemorySaver()
        >>> memory = EpisodicMemory(checkpointer)
        >>> history = memory.get_conversation_history("thread_1")
    """

    def __init__(
        self,
        checkpointer: BaseCheckpointSaver,
        max_history_length: int = 100
    ):
        self.checkpointer = checkpointer
        self.max_history_length = max_history_length

    def get_conversation_history(
        self,
        thread_id: str,
        limit: Optional[int] = None
    ) -> List[BaseMessage]:
        """
        Get conversation history for a thread.

        Args:
            thread_id: Thread identifier
            limit: Maximum number of recent messages to return

        Returns:
            List of messages in chronological order

        Examples:
            >>> history = memory.get_conversation_history("thread_1")
            >>> for msg in history:
            ...     print(f"{msg.type}: {msg.content}")
        """
        config = {"configurable": {"thread_id": thread_id}}

        try:
            # Get the checkpoint state
            state = self.checkpointer.get(config)
            if not state:
                return []

            # Extract messages from state
            messages = state.get("messages", [])

            # Apply limit if specified
            if limit:
                messages = messages[-limit:]

            return messages
        except Exception:
            return []

    def get_recent_context(
        self,
        thread_id: str,
        num_messages: int = 10
    ) -> List[BaseMessage]:
        """
        Get recent conversation context.

        Convenience method for getting the last N messages.

        Args:
            thread_id: Thread identifier
            num_messages: Number of recent messages to retrieve

        Returns:
            List of recent messages

        Examples:
            >>> recent = memory.get_recent_context("thread_1", num_messages=5)
        """
        return self.get_conversation_history(thread_id, limit=num_messages)

    def trim_history(
        self,
        messages: List[BaseMessage],
        strategy: str = "last",
        max_tokens: int = 4000
    ) -> List[BaseMessage]:
        """
        Trim message history to fit within token limits.

        Args:
            messages: List of messages to trim
            strategy: Trimming strategy ("last", "first", "recent")
            max_tokens: Maximum tokens to keep

        Returns:
            Trimmed list of messages

        Examples:
            >>> messages = memory.get_conversation_history("thread_1")
            >>> trimmed = memory.trim_history(messages, max_tokens=2000)
        """
        return trim_messages(
            messages,
            strategy=strategy,
            max_tokens=max_tokens,
            token_counter=len  # Simplified counter, use tiktoken for accuracy
        )

    def summarize_conversation(
        self,
        thread_id: str,
        llm = None
    ) -> ConversationSummary:
        """
        Create a summary of a conversation thread.

        Args:
            thread_id: Thread identifier
            llm: Optional LLM to use for generating summary text

        Returns:
            ConversationSummary object with metadata and optional summary text

        Examples:
            >>> summary = memory.summarize_conversation("thread_1", llm=llm)
            >>> print(f"Conversation had {summary.message_count} messages")
        """
        messages = self.get_conversation_history(thread_id)

        if not messages:
            return ConversationSummary(
                thread_id=thread_id,
                message_count=0,
                first_message_time=None,
                last_message_time=None
            )

        # Extract timestamps (simplified, actual timestamps depend on message metadata)
        first_time = datetime.now().isoformat()
        last_time = datetime.now().isoformat()

        # Extract topics (simplified heuristic)
        topics = self._extract_topics(messages)

        # Generate summary if LLM provided
        summary_text = None
        if llm:
            summary_text = self._generate_summary_with_llm(messages, llm)

        return ConversationSummary(
            thread_id=thread_id,
            message_count=len(messages),
            first_message_time=first_time,
            last_message_time=last_time,
            summary=summary_text,
            topics=topics
        )

    def _extract_topics(self, messages: List[BaseMessage]) -> List[str]:
        """
        Extract topics from conversation (simple heuristic).

        In production, use an LLM for better topic extraction.

        Args:
            messages: List of messages

        Returns:
            List of identified topics
        """
        # Simplified topic extraction - just get unique keywords
        # In practice, use NLP or LLM for better results
        topics = set()

        for message in messages:
            if isinstance(message, HumanMessage):
                # Extract words longer than 4 characters as potential topics
                words = message.content.split()
                topics.update(w.lower() for w in words if len(w) > 4)

        return sorted(list(topics))[:10]  # Return top 10

    def _generate_summary_with_llm(
        self,
        messages: List[BaseMessage],
        llm
    ) -> str:
        """
        Generate a conversation summary using an LLM.

        Args:
            messages: List of messages to summarize
            llm: LLM instance

        Returns:
            Summary text
        """
        # Format conversation
        conversation_text = "\n".join([
            f"{msg.type}: {msg.content}"
            for msg in messages
        ])

        # Create summary prompt
        prompt = f"""Please provide a concise summary of this conversation:

{conversation_text}

Summary (2-3 sentences):"""

        try:
            response = llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"Summary generation failed: {e}"

    def get_context_window(
        self,
        thread_id: str,
        around_index: int,
        window_size: int = 5
    ) -> List[BaseMessage]:
        """
        Get messages around a specific index (context window).

        Useful for showing context around a specific message.

        Args:
            thread_id: Thread identifier
            around_index: Index of message to center window on
            window_size: Number of messages before and after

        Returns:
            List of messages in the window

        Examples:
            >>> # Get 5 messages before and after message 10
            >>> context = memory.get_context_window("thread_1", 10, window_size=5)
        """
        messages = self.get_conversation_history(thread_id)

        if not messages or around_index >= len(messages):
            return []

        start_idx = max(0, around_index - window_size)
        end_idx = min(len(messages), around_index + window_size + 1)

        return messages[start_idx:end_idx]

    def delete_conversation(self, thread_id: str) -> bool:
        """
        Delete a conversation thread.

        Args:
            thread_id: Thread identifier to delete

        Returns:
            True if deleted, False if not found or error

        Examples:
            >>> memory.delete_conversation("old_thread")
        """
        config = {"configurable": {"thread_id": thread_id}}

        try:
            # Note: Not all checkpointers support deletion
            # This is a simplified implementation
            # For production, implement proper deletion based on checkpointer type
            self.checkpointer.delete(config)
            return True
        except (NotImplementedError, AttributeError):
            # Checkpointer doesn't support deletion
            return False
        except Exception:
            return False

    def get_thread_metadata(self, thread_id: str) -> Dict[str, Any]:
        """
        Get metadata about a conversation thread.

        Args:
            thread_id: Thread identifier

        Returns:
            Dictionary with thread metadata

        Examples:
            >>> metadata = memory.get_thread_metadata("thread_1")
            >>> print(f"Message count: {metadata['message_count']}")
        """
        messages = self.get_conversation_history(thread_id)

        if not messages:
            return {
                "thread_id": thread_id,
                "exists": False,
                "message_count": 0
            }

        # Count message types
        human_count = sum(1 for m in messages if isinstance(m, HumanMessage))
        ai_count = sum(1 for m in messages if isinstance(m, AIMessage))
        system_count = sum(1 for m in messages if isinstance(m, SystemMessage))

        return {
            "thread_id": thread_id,
            "exists": True,
            "message_count": len(messages),
            "human_messages": human_count,
            "ai_messages": ai_count,
            "system_messages": system_count,
            "avg_message_length": sum(len(m.content) for m in messages) / len(messages)
        }

    def export_conversation(
        self,
        thread_id: str,
        format: str = "text"
    ) -> str:
        """
        Export conversation in various formats.

        Args:
            thread_id: Thread identifier
            format: Export format ("text", "json", "markdown")

        Returns:
            Formatted conversation string

        Examples:
            >>> text = memory.export_conversation("thread_1", format="markdown")
            >>> with open("conversation.md", "w") as f:
            ...     f.write(text)
        """
        messages = self.get_conversation_history(thread_id)

        if not messages:
            return ""

        if format == "text":
            return "\n\n".join([
                f"{msg.type.upper()}: {msg.content}"
                for msg in messages
            ])

        elif format == "markdown":
            lines = [f"# Conversation: {thread_id}\n"]
            for i, msg in enumerate(messages, 1):
                if isinstance(msg, HumanMessage):
                    lines.append(f"## Message {i} (User)\n{msg.content}\n")
                elif isinstance(msg, AIMessage):
                    lines.append(f"## Message {i} (Assistant)\n{msg.content}\n")
                else:
                    lines.append(f"## Message {i} (System)\n{msg.content}\n")
            return "\n".join(lines)

        elif format == "json":
            import json
            return json.dumps([
                {
                    "type": msg.type,
                    "content": msg.content
                }
                for msg in messages
            ], indent=2)

        else:
            return str(messages)


# Example usage
if __name__ == "__main__":
    from langgraph.checkpoint.memory import InMemorySaver
    from langchain_core.messages import HumanMessage, AIMessage

    # Create checkpointer and memory
    checkpointer = InMemorySaver()
    memory = EpisodicMemory(checkpointer)

    print("Episodic memory example")
    print("Note: This example shows the API. In practice, messages are added")
    print("through LangGraph graph execution with the checkpointer configured.")

    # In actual usage, messages would be added via graph execution:
    # graph = builder.compile(checkpointer=checkpointer)
    # graph.invoke({"messages": [user_message]}, config={"configurable": {"thread_id": "1"}})

    # For demonstration, show metadata retrieval:
    metadata = memory.get_thread_metadata("thread_1")
    print(f"\nThread metadata: {metadata}")
