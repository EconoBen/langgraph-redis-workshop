"""
Complete Memory Agent Example

This is a complete, production-ready example of an agent with all three
memory types: semantic, episodic, and procedural.

This example demonstrates:
- Setting up the agent with all memory systems
- Storing and retrieving facts across conversations
- Memory persistence across different threads
- Exporting and viewing memory contents

Usage:
    python examples/complete_memory_agent.py
"""

import os
from dotenv import load_dotenv
from langgraph.store.memory import InMemoryStore

from src.utils.llm_provider import get_llm
from src.agents import MemoryAgent


def main():
    """Run complete memory agent example."""

    # Load environment
    load_dotenv()

    print("="*70)
    print("COMPLETE MEMORY AGENT EXAMPLE")
    print("="*70)
    print()

    # Initialize components
    print("🔧 Initializing components...")
    llm = get_llm()
    store = InMemoryStore()

    # Create memory agent
    agent = MemoryAgent(
        llm=llm,
        store=store,
        user_id="demo_user",
        enable_semantic=True,
        enable_procedural=True
    )
    print("✅ Agent initialized with all memory systems\n")

    # === Conversation 1: Initial interaction ===
    print("="*70)
    print("CONVERSATION 1: Learning About the User")
    print("="*70)
    print()

    messages_conv1 = [
        "Hi! My name is Alice and I'm a Python developer.",
        "I love building AI applications with LangGraph.",
        "My favorite food is pizza, especially with extra cheese."
    ]

    for msg in messages_conv1:
        print(f"👤 User: {msg}")
        response = agent.chat(msg, thread_id="conversation_1")
        print(f"🤖 Assistant: {response}")
        print()

    # Manually store some preferences
    print("📝 Storing additional preferences...")
    agent.store_fact("programming_language", "Python", category="skill")
    agent.store_fact("framework", "LangGraph", category="skill")
    agent.store_fact("favorite_food", "Pizza", category="preference")
    agent.store_fact("location", "San Francisco", category="profile")
    print("✅ Preferences stored\n")

    # === Conversation 2: Different thread, memory should persist ===
    print("="*70)
    print("CONVERSATION 2: Testing Cross-Thread Memory (Different Thread)")
    print("="*70)
    print()

    messages_conv2 = [
        "What do you remember about me?",
        "What's my favorite programming language?",
        "What kind of food do I like?"
    ]

    for msg in messages_conv2:
        print(f"👤 User: {msg}")
        response = agent.chat(msg, thread_id="conversation_2")  # Different thread!
        print(f"🤖 Assistant: {response}")
        print()

    # === Display memory contents ===
    print("="*70)
    print("MEMORY SYSTEM STATUS")
    print("="*70)
    print()

    # Get memory summary
    summary = agent.get_memory_summary()

    if "semantic" in summary:
        print("🧠 Semantic Memory:")
        print(f"   Total facts stored: {summary['semantic']['fact_count']}")
        print(f"   Categories: {', '.join(summary['semantic']['categories'])}")
        print()

        print("   Sample facts:")
        for fact in summary['semantic']['sample_facts']:
            print(f"     • {fact['key']}: {fact['value']} ({fact['category']})")
        print()

    if "procedural" in summary:
        print("🎯 Procedural Memory:")
        print(f"   Strategies learned: {summary['procedural']['strategies_learned']}")
        print(f"   Total interactions: {summary['procedural']['total_attempts']}")
        print(f"   Success rate: {summary['procedural']['success_rate']:.1%}")
        print()

    # Show formatted memory context
    print("="*70)
    print("MEMORY CONTEXT (Formatted for LLM)")
    print("="*70)
    print()
    context = agent.get_memory_context_string()
    print(context)
    print()

    # === Export memories ===
    print("="*70)
    print("EXPORTING MEMORIES")
    print("="*70)
    print()

    memories = agent.export_memories()

    print(f"📦 Exported memories for user: {memories['user_id']}")
    print(f"📅 Export timestamp: {memories['exported_at']}")

    if "semantic" in memories:
        print(f"📊 Semantic facts: {len(memories['semantic'])}")

    if "procedural" in memories:
        print(f"🎯 Procedural strategies: {len(memories['procedural'])}")

    # Optionally save to file
    save_to_file = input("\n💾 Save memories to file? (y/n): ")
    if save_to_file.lower() == 'y':
        import json
        filename = f"memories_{memories['user_id']}.json"
        with open(filename, 'w') as f:
            json.dump(memories, f, indent=2)
        print(f"✅ Memories saved to {filename}")

    print()

    # === Final demonstration: Recall specific facts ===
    print("="*70)
    print("DIRECT MEMORY RECALL")
    print("="*70)
    print()

    facts_to_recall = ["programming_language", "favorite_food", "location"]

    for fact_key in facts_to_recall:
        value = agent.recall_fact(fact_key)
        if value:
            print(f"✓ {fact_key}: {value}")
        else:
            print(f"✗ {fact_key}: Not found")

    print()
    print("="*70)
    print("EXAMPLE COMPLETE")
    print("="*70)
    print()
    print("Key Takeaways:")
    print("• Semantic memory persists across different conversation threads")
    print("• Facts can be stored automatically or manually")
    print("• Memories can be searched semantically")
    print("• All memory can be exported for backup or analysis")
    print()


if __name__ == "__main__":
    main()
