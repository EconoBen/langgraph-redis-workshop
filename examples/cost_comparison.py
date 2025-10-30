"""
Cost Comparison: Cached vs Uncached Agents

This script demonstrates the cost and performance differences between
agents with and without Redis caching.

Runs the same queries through both agents and compares:
- Total costs
- Average latency
- Token usage
- Cost savings percentage

Prerequisites:
- Redis instance configured in .env
- LLM API key configured

Usage:
    python examples/cost_comparison.py
"""

import os
import time
from typing import List, Tuple
from dotenv import load_dotenv
from langgraph.store.memory import InMemoryStore

from src.utils.llm_provider import get_llm
from src.agents import BasicChatbot, CachedAgent


# Test queries - mix of similar and unique queries
TEST_QUERIES = [
    # Python questions (similar cluster)
    "What is Python?",
    "Tell me about Python programming",
    "Explain Python to a beginner",

    # Web development (similar cluster)
    "What is HTML?",
    "What is HTML used for?",
    "Explain HTML basics",

    # Data science (similar cluster)
    "What is machine learning?",
    "Explain machine learning",
    "Tell me about ML",

    # Unique queries
    "What is the capital of France?",
    "How does photosynthesis work?",
]


def run_uncached_test(llm, queries: List[str]) -> Tuple[List[float], float]:
    """
    Run test with uncached basic agent.

    Returns:
        Tuple of (latencies, total_time)
    """
    print("🔵 Running UNCACHED agent test...")

    agent = BasicChatbot(llm)
    latencies = []

    start_total = time.time()

    for i, query in enumerate(queries, 1):
        start = time.time()
        response = agent.chat(query, thread_id=f"uncached_test")
        latency = time.time() - start

        latencies.append(latency)
        print(f"  {i}/{len(queries)}: {latency:.2f}s - {query[:50]}...")

    total_time = time.time() - start_total

    return latencies, total_time


def run_cached_test(llm, store, queries: List[str], redis_url: str, redis_password: str) -> Tuple[List[float], float, dict]:
    """
    Run test with cached agent.

    Returns:
        Tuple of (latencies, total_time, metrics)
    """
    print("🟢 Running CACHED agent test...")

    agent = CachedAgent(
        llm=llm,
        store=store,
        user_id="comparison_test",
        redis_url=redis_url,
        redis_password=redis_password,
        cache_ttl=600,
        similarity_threshold=0.9,
        track_costs=True
    )

    latencies = []

    start_total = time.time()

    for i, query in enumerate(queries, 1):
        start = time.time()
        response = agent.chat(query, thread_id=f"cached_test")
        latency = time.time() - start

        latencies.append(latency)

        # Check if it was a cache hit
        stats = agent.get_cache_stats()
        is_hit = stats['hits'] > len([l for l in latencies[:-1] if l < 0.5])  # Approximation
        status = "💾 HIT " if is_hit else "🔄 MISS"

        print(f"  {i}/{len(queries)}: {status} {latency:.2f}s - {query[:50]}...")

    total_time = time.time() - start_total

    # Get final metrics
    metrics = agent.get_optimization_summary()

    return latencies, total_time, metrics


def print_comparison(uncached_latencies, uncached_total, cached_latencies, cached_total, metrics):
    """Print detailed comparison report."""

    print("\n" + "="*70)
    print("COST & PERFORMANCE COMPARISON")
    print("="*70)
    print()

    # === Latency Comparison ===
    print("⚡ LATENCY ANALYSIS")
    print("-" * 70)

    avg_uncached = sum(uncached_latencies) / len(uncached_latencies)
    avg_cached = sum(cached_latencies) / len(cached_latencies)
    latency_improvement = (avg_uncached - avg_cached) / avg_uncached * 100

    print(f"\nAverage Response Time:")
    print(f"  Uncached: {avg_uncached:.2f}s")
    print(f"  Cached:   {avg_cached:.2f}s")
    print(f"  Improvement: {latency_improvement:.1f}% faster")

    print(f"\nTotal Execution Time:")
    print(f"  Uncached: {uncached_total:.2f}s")
    print(f"  Cached:   {cached_total:.2f}s")
    print(f"  Improvement: {(uncached_total - cached_total) / uncached_total * 100:.1f}% faster")

    # === Cache Performance ===
    print("\n" + "-" * 70)
    print("💾 CACHE PERFORMANCE")
    print("-" * 70)

    print(f"\nCache Statistics:")
    print(f"  Hit rate: {metrics['cache_hit_rate']:.1%}")
    print(f"  Total requests: {metrics['total_requests']}")
    print(f"  Cache entries: {metrics['cache_entries']}")

    # === Cost Analysis ===
    print("\n" + "-" * 70)
    print("💰 COST ANALYSIS")
    print("-" * 70)

    print(f"\nActual Costs:")
    print(f"  Uncached (estimated): ${metrics['cost_without_cache']:.6f}")
    print(f"  Cached (actual):      ${metrics['actual_cost']:.6f}")
    print(f"  Savings:              ${metrics['cost_savings']:.6f} ({metrics['savings_percentage']:.1f}%)")

    # === Projections ===
    print("\n" + "-" * 70)
    print("📊 COST PROJECTIONS")
    print("-" * 70)

    request_counts = [100, 1000, 10000, 100000]

    cost_per_request_uncached = metrics['cost_without_cache'] / metrics['total_requests']
    cost_per_request_cached = metrics['actual_cost'] / metrics['total_requests']

    print(f"\nProjected costs at scale:")
    print(f"{'Requests':<12} {'Uncached':<15} {'Cached':<15} {'Savings':<15}")
    print("-" * 60)

    for count in request_counts:
        uncached_cost = cost_per_request_uncached * count
        cached_cost = cost_per_request_cached * count
        savings = uncached_cost - cached_cost

        print(f"{count:>10,}  ${uncached_cost:>10.2f}     ${cached_cost:>10.2f}     ${savings:>10.2f} ({savings/uncached_cost*100:.1f}%)")

    # === Summary ===
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print()

    print("✅ Key Findings:")
    print(f"   • Caching reduces costs by {metrics['savings_percentage']:.0f}%")
    print(f"   • Caching improves latency by {latency_improvement:.0f}%")
    print(f"   • Cache hit rate of {metrics['cache_hit_rate']:.0%}")
    print(f"   • At 10K requests: Save ${cost_per_request_uncached * 10000 - cost_per_request_cached * 10000:.2f}")
    print()

    print("💡 Recommendations:")

    if metrics['cache_hit_rate'] > 0.5:
        print("   ✓ High hit rate - caching is effective")
    else:
        print("   ⚠ Low hit rate - consider adjusting similarity threshold")

    if metrics['savings_percentage'] > 40:
        print("   ✓ Significant cost savings - deploy to production")
    elif metrics['savings_percentage'] > 20:
        print("   ✓ Moderate savings - worthwhile for high-traffic applications")
    else:
        print("   ⚠ Low savings - evaluate if caching overhead is worth it")

    print()


def main():
    """Run cost comparison."""

    # Load environment
    load_dotenv()

    print("="*70)
    print("COST COMPARISON: CACHED VS UNCACHED AGENTS")
    print("="*70)
    print()

    # Check configuration
    redis_url = os.getenv("UPSTASH_REDIS_REST_URL")
    redis_password = os.getenv("UPSTASH_REDIS_REST_TOKEN")

    if not redis_url:
        print("❌ Error: Redis not configured")
        print("Set UPSTASH_REDIS_REST_URL in .env to run this comparison")
        return

    # Initialize
    llm = get_llm()
    store = InMemoryStore()

    print(f"📋 Test Configuration:")
    print(f"   • Total queries: {len(TEST_QUERIES)}")
    print(f"   • Similar query clusters: 3 (Python, HTML, ML)")
    print(f"   • Unique queries: {len([q for q in TEST_QUERIES if any(x in q.lower() for x in ['capital', 'photosynthesis'])])} ")
    print()

    # Run tests
    print("="*70)
    print("RUNNING TESTS")
    print("="*70)
    print()

    # Test 1: Uncached
    uncached_latencies, uncached_total = run_uncached_test(llm, TEST_QUERIES)
    print(f"✅ Uncached test complete: {uncached_total:.2f}s total\n")

    time.sleep(1)  # Brief pause between tests

    # Test 2: Cached
    cached_latencies, cached_total, metrics = run_cached_test(
        llm, store, TEST_QUERIES, redis_url, redis_password
    )
    print(f"✅ Cached test complete: {cached_total:.2f}s total\n")

    # Print comparison
    print_comparison(
        uncached_latencies,
        uncached_total,
        cached_latencies,
        cached_total,
        metrics
    )


if __name__ == "__main__":
    main()
