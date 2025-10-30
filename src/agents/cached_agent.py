"""
Cached Memory Agent

An agent that combines full memory capabilities with Redis semantic caching
for optimal performance and cost efficiency.

Features:
- All memory types (semantic, episodic, procedural)
- Redis semantic caching for LLM calls
- Cost tracking and metrics
- Performance monitoring

Examples:
    >>> from langgraph.store.memory import InMemoryStore
    >>> store = InMemoryStore()
    >>> agent = CachedAgent(
    ...     llm,
    ...     store,
    ...     user_id="alice",
    ...     redis_url="redis://localhost:6379"
    ... )
    >>> response = agent.chat("What is Python?")
    >>> stats = agent.get_cache_stats()
"""

from typing import Optional, Dict, Any
import time
from langgraph.store.base import BaseStore
from langchain_core.language_models import BaseChatModel

from src.agents.memory_agent import MemoryAgent
from src.cache import RedisSemanticCache, CachedLLMWrapper, CostTracker


class CachedAgent(MemoryAgent):
    """
    Memory agent with Redis caching for cost optimization.

    Extends MemoryAgent to add semantic caching, reducing LLM API costs
    and improving response latency for similar queries.

    Args:
        llm: Language model instance
        store: LangGraph store for long-term memory
        user_id: Unique identifier for the user
        redis_url: Redis connection URL
        redis_password: Redis password (optional)
        cache_ttl: Cache time-to-live in seconds (default: 3600)
        similarity_threshold: Cache similarity threshold (default: 0.95)
        checkpointer: Optional checkpointer
        enable_semantic: Enable semantic memory
        enable_procedural: Enable procedural memory
        track_costs: Enable cost tracking (default: True)

    Examples:
        >>> agent = CachedAgent(
        ...     llm,
        ...     store,
        ...     user_id="user_123",
        ...     redis_url=os.getenv("UPSTASH_REDIS_REST_URL"),
        ...     redis_password=os.getenv("UPSTASH_REDIS_REST_TOKEN")
        ... )
        >>>
        >>> # First call - cache miss
        >>> response = agent.chat("What is Python?")
        >>>
        >>> # Similar call - cache hit
        >>> response = agent.chat("Tell me about Python")
        >>>
        >>> # Check performance
        >>> stats = agent.get_optimization_summary()
        >>> print(f"Cost savings: {stats['cost_savings']:.2%}")
    """

    def __init__(
        self,
        llm: BaseChatModel,
        store: BaseStore,
        user_id: str,
        redis_url: str,
        redis_password: Optional[str] = None,
        cache_ttl: int = 3600,
        similarity_threshold: float = 0.95,
        checkpointer: Optional[Any] = None,
        enable_semantic: bool = True,
        enable_procedural: bool = True,
        track_costs: bool = True
    ):
        # Initialize cache
        self.cache = RedisSemanticCache(
            redis_url=redis_url,
            redis_password=redis_password,
            ttl=cache_ttl,
            similarity_threshold=similarity_threshold,
            namespace=f"cache_{user_id}"
        )

        # Wrap LLM with caching
        self.cached_llm = CachedLLMWrapper(llm, self.cache)
        self._base_llm = llm  # Keep reference to base LLM

        # Initialize parent with cached LLM
        super().__init__(
            llm=self.cached_llm,
            store=store,
            user_id=user_id,
            checkpointer=checkpointer,
            enable_semantic=enable_semantic,
            enable_procedural=enable_procedural
        )

        # Cost tracking
        self.track_costs = track_costs
        if track_costs:
            # Determine provider from LLM
            provider = "anthropic" if "anthropic" in str(type(llm)).lower() else "openai"
            self.cost_tracker = CostTracker(provider=provider)
        else:
            self.cost_tracker = None

    def chat(
        self,
        message: str,
        thread_id: str = "default",
        record_strategy: bool = True
    ) -> str:
        """
        Send message with caching and cost tracking.

        Args:
            message: User message
            thread_id: Thread identifier
            record_strategy: Whether to record for procedural memory

        Returns:
            Assistant's response

        Examples:
            >>> # First call - miss cache, call LLM
            >>> response = agent.chat("What is Python?")
            >>>
            >>> # Similar query - hit cache, no LLM call
            >>> response = agent.chat("Tell me about Python")
            >>>
            >>> stats = agent.get_cache_stats()
            >>> print(f"Cache hit rate: {stats['hit_rate']:.1%}")
        """
        start_time = time.time()

        # Check if this will be a cache hit (before making the call)
        # This is approximate since we'd need to implement a pre-check
        was_cached = False

        # Make the call
        response = super().chat(message, thread_id, record_strategy)

        latency = time.time() - start_time

        # Track costs if enabled
        if self.cost_tracker:
            # Estimate tokens (simplified - in production, use tiktoken)
            estimated_input_tokens = len(message.split()) * 1.3
            estimated_output_tokens = len(response.split()) * 1.3

            # Check if cached (from cache stats)
            cache_stats = self.cache.get_stats()
            prev_hits = getattr(self, '_last_cache_hits', 0)
            current_hits = cache_stats['hits']
            was_cached = current_hits > prev_hits
            self._last_cache_hits = current_hits

            self.cost_tracker.record_call(
                input_tokens=int(estimated_input_tokens),
                output_tokens=int(estimated_output_tokens),
                cached=was_cached,
                latency=latency
            )

        return response

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache performance statistics.

        Returns:
            Dictionary with cache metrics

        Examples:
            >>> stats = agent.get_cache_stats()
            >>> print(f"Hit rate: {stats['hit_rate']:.1%}")
            >>> print(f"Cache entries: {stats['cache_entries']}")
        """
        return self.cache.get_stats()

    def get_cost_summary(self) -> Dict[str, Any]:
        """
        Get cost tracking summary.

        Returns:
            Dictionary with cost metrics

        Examples:
            >>> summary = agent.get_cost_summary()
            >>> print(f"Total cost: ${summary['actual_cost']:.4f}")
            >>> print(f"Savings: ${summary['cost_savings']:.4f}")
        """
        if self.cost_tracker:
            return self.cost_tracker.get_summary()
        return {}

    def get_optimization_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive optimization metrics.

        Combines cache performance and cost savings.

        Returns:
            Dictionary with all optimization metrics

        Examples:
            >>> summary = agent.get_optimization_summary()
            >>> print(f"Cache hit rate: {summary['cache_hit_rate']:.1%}")
            >>> print(f"Cost reduction: {summary['savings_percentage']:.1f}%")
            >>> print(f"Latency improvement: {summary['latency_improvement']:.1%}")
        """
        cache_stats = self.get_cache_stats()
        cost_summary = self.get_cost_summary() if self.cost_tracker else {}

        summary = {
            # Cache metrics
            "cache_hit_rate": cache_stats.get("hit_rate", 0.0),
            "cache_entries": cache_stats.get("cache_entries", 0),
            "total_requests": cache_stats.get("total_requests", 0),

            # Cost metrics
            "actual_cost": cost_summary.get("actual_cost", 0.0),
            "cost_without_cache": cost_summary.get("cost_without_cache", 0.0),
            "cost_savings": cost_summary.get("cost_savings", 0.0),
            "savings_percentage": cost_summary.get("savings_percentage", 0.0),

            # Performance metrics
            "avg_latency": cost_summary.get("avg_latency", 0.0),
            "avg_cached_latency": cost_summary.get("avg_cached_latency", 0.0),
            "avg_uncached_latency": cost_summary.get("avg_uncached_latency", 0.0),
        }

        # Calculate latency improvement
        if summary["avg_uncached_latency"] > 0:
            latency_improvement = (
                (summary["avg_uncached_latency"] - summary["avg_cached_latency"])
                / summary["avg_uncached_latency"]
            )
            summary["latency_improvement"] = latency_improvement
        else:
            summary["latency_improvement"] = 0.0

        return summary

    def print_optimization_report(self) -> None:
        """
        Print a formatted optimization report.

        Examples:
            >>> agent.print_optimization_report()
            # Displays formatted report with cache and cost metrics
        """
        summary = self.get_optimization_summary()

        print("\n" + "="*70)
        print("AGENT OPTIMIZATION REPORT")
        print("="*70)

        print(f"\n💾 Cache Performance:")
        print(f"   Hit rate: {summary['cache_hit_rate']:.1%}")
        print(f"   Total requests: {summary['total_requests']}")
        print(f"   Cache entries: {summary['cache_entries']}")

        if self.cost_tracker:
            print(f"\n💰 Cost Optimization:")
            print(f"   Actual cost: ${summary['actual_cost']:.4f}")
            print(f"   Cost without cache: ${summary['cost_without_cache']:.4f}")
            print(f"   Savings: ${summary['cost_savings']:.4f} ({summary['savings_percentage']:.1f}%)")

            print(f"\n⚡ Performance:")
            print(f"   Avg latency (all): {summary['avg_latency']:.2f}s")
            print(f"   Avg latency (cached): {summary['avg_cached_latency']:.2f}s")
            print(f"   Avg latency (uncached): {summary['avg_uncached_latency']:.2f}s")
            print(f"   Latency improvement: {summary['latency_improvement']:.1%}")

        # Memory summary
        memory_summary = self.get_memory_summary()
        if "semantic" in memory_summary:
            print(f"\n🧠 Memory:")
            print(f"   Stored facts: {memory_summary['semantic']['fact_count']}")

        print("\n" + "="*70 + "\n")

    def clear_cache(self) -> None:
        """
        Clear all cache entries.

        Examples:
            >>> agent.clear_cache()
            >>> print("Cache cleared")
        """
        self.cache.clear()
        self.cache.reset_stats()

    def reset_metrics(self) -> None:
        """
        Reset all tracking metrics (cache stats and cost tracking).

        Examples:
            >>> agent.reset_metrics()
            >>> print("All metrics reset")
        """
        self.cache.reset_stats()
        if self.cost_tracker:
            self.cost_tracker.reset()


# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from src.utils.llm_provider import get_llm
    from langgraph.store.memory import InMemoryStore

    load_dotenv()

    print("Testing Cached Agent...\n")

    # Get Redis credentials
    redis_url = os.getenv("UPSTASH_REDIS_REST_URL")
    redis_password = os.getenv("UPSTASH_REDIS_REST_TOKEN")

    if not redis_url:
        print("⚠️  UPSTASH_REDIS_REST_URL not set. Using mock test.")
        print("Set Redis credentials in .env to test with real caching.\n")
    else:
        # Create components
        llm = get_llm()
        store = InMemoryStore()

        # Create cached agent
        agent = CachedAgent(
            llm=llm,
            store=store,
            user_id="alice",
            redis_url=redis_url,
            redis_password=redis_password,
            cache_ttl=300,  # 5 minutes
            similarity_threshold=0.9,
            track_costs=True
        )

        # Test 1: First query (cache miss)
        print("=== Test 1: First Query (Cache Miss) ===")
        print("User: What is Python?")

        response = agent.chat("What is Python?", thread_id="test_1")
        print(f"Assistant: {response[:100]}...\n")

        # Test 2: Exact repeat (cache hit)
        print("=== Test 2: Exact Repeat (Cache Hit) ===")
        print("User: What is Python?")

        response = agent.chat("What is Python?", thread_id="test_1")
        print(f"Assistant: {response[:100]}...\n")

        # Test 3: Similar query (semantic cache hit)
        print("=== Test 3: Similar Query (Semantic Match) ===")
        print("User: Tell me about Python programming")

        response = agent.chat("Tell me about Python programming", thread_id="test_1")
        print(f"Assistant: {response[:100]}...\n")

        # Test 4: Different query (cache miss)
        print("=== Test 4: Different Query (Cache Miss) ===")
        print("User: What is JavaScript?")

        response = agent.chat("What is JavaScript?", thread_id="test_1")
        print(f"Assistant: {response[:100]}...\n")

        # Show optimization report
        agent.print_optimization_report()

        # Show specific metrics
        print("=== Detailed Cache Stats ===")
        cache_stats = agent.get_cache_stats()
        for key, value in cache_stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
