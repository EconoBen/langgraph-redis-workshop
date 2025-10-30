"""
Cache Metrics and Cost Tracking

Provides utilities for tracking LLM costs, cache performance, and
optimization metrics for the workshop.

Features:
- Token counting
- Cost calculation
- Cache performance tracking
- Cost savings measurement
- Performance visualization

Examples:
    >>> tracker = CostTracker()
    >>> tracker.record_call(input_tokens=1000, output_tokens=500, cached=False)
    >>> tracker.record_call(input_tokens=1000, output_tokens=500, cached=True)
    >>> summary = tracker.get_summary()
"""

import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class LLMCall:
    """Record of a single LLM call."""
    timestamp: float
    input_tokens: int
    output_tokens: int
    cached: bool
    latency: Optional[float] = None
    cost: Optional[float] = None
    provider: str = "unknown"
    model: str = "unknown"

    def total_tokens(self) -> int:
        """Get total tokens for this call."""
        return self.input_tokens + self.output_tokens


class CacheMetrics:
    """
    Track cache performance metrics.

    Monitors cache hits, misses, and performance improvements.

    Examples:
        >>> metrics = CacheMetrics()
        >>> metrics.record_hit()
        >>> metrics.record_miss()
        >>> print(f"Hit rate: {metrics.hit_rate():.1%}")
    """

    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.hit_latencies: List[float] = []
        self.miss_latencies: List[float] = []

    def record_hit(self, latency: Optional[float] = None) -> None:
        """
        Record a cache hit.

        Args:
            latency: Time taken for cached response in seconds
        """
        self.hits += 1
        if latency is not None:
            self.hit_latencies.append(latency)

    def record_miss(self, latency: Optional[float] = None) -> None:
        """
        Record a cache miss.

        Args:
            latency: Time taken for fresh LLM call in seconds
        """
        self.misses += 1
        if latency is not None:
            self.miss_latencies.append(latency)

    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def miss_rate(self) -> float:
        """Calculate cache miss rate."""
        return 1.0 - self.hit_rate()

    def avg_hit_latency(self) -> float:
        """Average latency for cache hits."""
        if not self.hit_latencies:
            return 0.0
        return sum(self.hit_latencies) / len(self.hit_latencies)

    def avg_miss_latency(self) -> float:
        """Average latency for cache misses."""
        if not self.miss_latencies:
            return 0.0
        return sum(self.miss_latencies) / len(self.miss_latencies)

    def latency_improvement(self) -> float:
        """
        Calculate latency improvement percentage from caching.

        Returns:
            Percentage improvement (e.g., 0.75 = 75% faster)
        """
        avg_hit = self.avg_hit_latency()
        avg_miss = self.avg_miss_latency()

        if avg_miss == 0:
            return 0.0

        return (avg_miss - avg_hit) / avg_miss

    def get_stats(self) -> Dict[str, Any]:
        """Get all cache statistics."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": self.hits + self.misses,
            "hit_rate": self.hit_rate(),
            "miss_rate": self.miss_rate(),
            "avg_hit_latency": self.avg_hit_latency(),
            "avg_miss_latency": self.avg_miss_latency(),
            "latency_improvement": self.latency_improvement()
        }

    def reset(self) -> None:
        """Reset all metrics."""
        self.hits = 0
        self.misses = 0
        self.hit_latencies = []
        self.miss_latencies = []


class CostTracker:
    """
    Track LLM costs and optimization savings.

    Monitors token usage, costs, and savings from caching.

    Args:
        provider: LLM provider ("anthropic" or "openai")
        model: Specific model name

    Examples:
        >>> tracker = CostTracker(provider="anthropic")
        >>> tracker.record_call(input_tokens=1000, output_tokens=500, cached=False)
        >>> summary = tracker.get_summary()
        >>> print(f"Total cost: ${summary['total_cost']:.4f}")
    """

    def __init__(self, provider: str = "anthropic", model: Optional[str] = None):
        self.provider = provider
        self.model = model
        self.calls: List[LLMCall] = []
        self._pricing = self._get_pricing(provider, model)

    def _get_pricing(self, provider: str, model: Optional[str] = None) -> Dict[str, float]:
        """
        Get pricing information for provider/model.

        Returns:
            Dict with "input" and "output" prices per million tokens
        """
        if provider == "anthropic":
            # Claude 3.5 Sonnet
            return {
                "input": 3.0,
                "output": 15.0
            }
        elif provider == "openai":
            if model and "gpt-4" in model.lower():
                return {
                    "input": 10.0,
                    "output": 30.0
                }
            else:  # gpt-3.5-turbo
                return {
                    "input": 0.5,
                    "output": 1.5
                }
        else:
            # Default pricing
            return {
                "input": 5.0,
                "output": 15.0
            }

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for a call."""
        input_cost = (input_tokens / 1_000_000) * self._pricing["input"]
        output_cost = (output_tokens / 1_000_000) * self._pricing["output"]
        return input_cost + output_cost

    def record_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cached: bool,
        latency: Optional[float] = None
    ) -> None:
        """
        Record an LLM call.

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            cached: Whether this was a cache hit
            latency: Time taken in seconds (optional)
        """
        cost = 0.0 if cached else self._calculate_cost(input_tokens, output_tokens)

        call = LLMCall(
            timestamp=time.time(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=cached,
            latency=latency,
            cost=cost,
            provider=self.provider,
            model=self.model or "default"
        )

        self.calls.append(call)

    def get_summary(self) -> Dict[str, Any]:
        """
        Get cost and usage summary.

        Returns:
            Dict with comprehensive metrics
        """
        if not self.calls:
            return {
                "total_calls": 0,
                "total_cost": 0.0,
                "total_tokens": 0,
                "cache_hit_rate": 0.0,
                "cost_savings": 0.0,
                "cost_without_cache": 0.0
            }

        total_calls = len(self.calls)
        cached_calls = sum(1 for call in self.calls if call.cached)
        uncached_calls = total_calls - cached_calls

        # Token counts
        total_input_tokens = sum(call.input_tokens for call in self.calls)
        total_output_tokens = sum(call.output_tokens for call in self.calls)
        total_tokens = total_input_tokens + total_output_tokens

        # Costs
        actual_cost = sum(call.cost or 0.0 for call in self.calls)

        # Calculate what cost would have been without caching
        cost_without_cache = sum(
            self._calculate_cost(call.input_tokens, call.output_tokens)
            for call in self.calls
        )

        cost_savings = cost_without_cache - actual_cost
        savings_percentage = (cost_savings / cost_without_cache * 100) if cost_without_cache > 0 else 0.0

        # Latency stats
        latencies = [call.latency for call in self.calls if call.latency is not None]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        cached_latencies = [
            call.latency for call in self.calls
            if call.cached and call.latency is not None
        ]
        avg_cached_latency = sum(cached_latencies) / len(cached_latencies) if cached_latencies else 0.0

        uncached_latencies = [
            call.latency for call in self.calls
            if not call.cached and call.latency is not None
        ]
        avg_uncached_latency = sum(uncached_latencies) / len(uncached_latencies) if uncached_latencies else 0.0

        return {
            "total_calls": total_calls,
            "cached_calls": cached_calls,
            "uncached_calls": uncached_calls,
            "cache_hit_rate": cached_calls / total_calls,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
            "actual_cost": actual_cost,
            "cost_without_cache": cost_without_cache,
            "cost_savings": cost_savings,
            "savings_percentage": savings_percentage,
            "avg_latency": avg_latency,
            "avg_cached_latency": avg_cached_latency,
            "avg_uncached_latency": avg_uncached_latency,
            "provider": self.provider,
            "model": self.model
        }

    def print_summary(self) -> None:
        """Print a formatted summary of costs and performance."""
        summary = self.get_summary()

        print("\n" + "="*60)
        print("COST & PERFORMANCE SUMMARY")
        print("="*60)

        print(f"\n📊 Usage:")
        print(f"   Total calls: {summary['total_calls']}")
        print(f"   Cached calls: {summary['cached_calls']}")
        print(f"   Uncached calls: {summary['uncached_calls']}")
        print(f"   Cache hit rate: {summary['cache_hit_rate']:.1%}")

        print(f"\n🔢 Tokens:")
        print(f"   Input tokens: {summary['total_input_tokens']:,}")
        print(f"   Output tokens: {summary['total_output_tokens']:,}")
        print(f"   Total tokens: {summary['total_tokens']:,}")

        print(f"\n💰 Costs:")
        print(f"   Actual cost: ${summary['actual_cost']:.4f}")
        print(f"   Cost without cache: ${summary['cost_without_cache']:.4f}")
        print(f"   Savings: ${summary['cost_savings']:.4f} ({summary['savings_percentage']:.1f}%)")

        print(f"\n⚡ Performance:")
        print(f"   Avg latency (all): {summary['avg_latency']:.2f}s")
        print(f"   Avg latency (cached): {summary['avg_cached_latency']:.2f}s")
        print(f"   Avg latency (uncached): {summary['avg_uncached_latency']:.2f}s")

        print(f"\n🔧 Configuration:")
        print(f"   Provider: {summary['provider']}")
        print(f"   Model: {summary['model']}")

        print("\n" + "="*60 + "\n")

    def get_call_history(self, limit: int = 10) -> List[LLMCall]:
        """
        Get recent call history.

        Args:
            limit: Number of recent calls to return

        Returns:
            List of LLMCall objects
        """
        return self.calls[-limit:]

    def export_to_dict(self) -> List[Dict[str, Any]]:
        """Export all calls as list of dictionaries."""
        return [
            {
                "timestamp": call.timestamp,
                "datetime": datetime.fromtimestamp(call.timestamp).isoformat(),
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
                "total_tokens": call.total_tokens(),
                "cached": call.cached,
                "latency": call.latency,
                "cost": call.cost,
                "provider": call.provider,
                "model": call.model
            }
            for call in self.calls
        ]

    def reset(self) -> None:
        """Reset all tracked calls."""
        self.calls = []


# Example usage
if __name__ == "__main__":
    print("Testing Cost Tracker...\n")

    tracker = CostTracker(provider="anthropic", model="claude-3-5-sonnet")

    # Simulate some calls
    print("Simulating LLM calls...")

    # First call - cache miss
    tracker.record_call(input_tokens=1000, output_tokens=500, cached=False, latency=2.5)

    # Second call - cache hit (same query)
    tracker.record_call(input_tokens=1000, output_tokens=500, cached=True, latency=0.1)

    # Third call - cache miss (different query)
    tracker.record_call(input_tokens=1500, output_tokens=750, cached=False, latency=3.0)

    # Fourth call - cache hit
    tracker.record_call(input_tokens=1500, output_tokens=750, cached=True, latency=0.15)

    # Print summary
    tracker.print_summary()

    # Show call history
    print("Recent calls:")
    for i, call in enumerate(tracker.get_call_history(), 1):
        cache_status = "✅ CACHED" if call.cached else "❌ FRESH"
        print(f"{i}. {cache_status} - {call.total_tokens()} tokens - ${call.cost:.4f}")
