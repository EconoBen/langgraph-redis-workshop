"""
Complete Cached Agent Example

This is a complete example demonstrating an agent with full memory capabilities
and Redis semantic caching for cost optimization.

This example demonstrates:
- Setting up Redis caching with memory
- Cache hit/miss behavior
- Cost savings from caching
- Performance improvements
- Optimization metrics

Prerequisites:
- Redis instance (Upstash or local Redis)
- UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN in .env

Usage:
    python examples/complete_cached_agent.py
"""

import os
import time
from dotenv import load_dotenv
from langgraph.store.memory import InMemoryStore

from src.utils.llm_provider import get_llm
from src.agents import CachedAgent


def main():
    """Run complete cached agent example."""

    # Load environment
    load_dotenv()

    print("="*70)
    print("COMPLETE CACHED AGENT EXAMPLE")
    print("="*70)
    print()

    # Check Redis configuration
    redis_url = os.getenv("UPSTASH_REDIS_REST_URL")
    redis_password = os.getenv("UPSTASH_REDIS_REST_TOKEN")

    if not redis_url:
        print("❌ Error: UPSTASH_REDIS_REST_URL not set in environment")
        print()
        print("To run this example:")
        print("1. Create free Redis database at https://upstash.com")
        print("2. Add credentials to .env file:")
        print("   UPSTASH_REDIS_REST_URL=https://your-db.upstash.io")
        print("   UPSTASH_REDIS_REST_TOKEN=your-token")
        print()
        return

    # Initialize components
    print("🔧 Initializing components...")
    llm = get_llm()
    store = InMemoryStore()

    # Create cached agent
    agent = CachedAgent(
        llm=llm,
        store=store,
        user_id="demo_user",
        redis_url=redis_url,
        redis_password=redis_password,
        cache_ttl=300,  # 5 minutes
        similarity_threshold=0.9,
        track_costs=True
    )
    print("✅ Cached agent initialized with Redis caching\n")

    # === Test 1: First query (Cache Miss) ===
    print("="*70)
    print("TEST 1: First Query (Expected: Cache Miss)")
    print("="*70)
    print()

    query1 = "What is Python and why is it popular?"
    print(f"👤 User: {query1}")
    print("⏳ Calling LLM...")

    start = time.time()
    response1 = agent.chat(query1, thread_id="demo_thread")
    latency1 = time.time() - start

    print(f"🤖 Assistant: {response1[:150]}...")
    print(f"⚡ Latency: {latency1:.2f}s")
    print()

    stats = agent.get_cache_stats()
    print(f"📊 Cache: Hits={stats['hits']}, Misses={stats['misses']}, Hit Rate={stats['hit_rate']:.1%}")
    print()

    # === Test 2: Exact repeat (Cache Hit) ===
    print("="*70)
    print("TEST 2: Exact Repeat (Expected: Cache Hit)")
    print("="*70)
    print()

    print(f"👤 User: {query1}")
    print("⏳ Checking cache...")

    start = time.time()
    response2 = agent.chat(query1, thread_id="demo_thread")
    latency2 = time.time() - start

    print(f"🤖 Assistant: {response2[:150]}...")
    print(f"⚡ Latency: {latency2:.2f}s")
    print(f"🚀 Speedup: {latency1/latency2:.1f}x faster")
    print()

    stats = agent.get_cache_stats()
    print(f"📊 Cache: Hits={stats['hits']}, Misses={stats['misses']}, Hit Rate={stats['hit_rate']:.1%}")
    print()

    # === Test 3: Similar query (Semantic Cache Hit) ===
    print("="*70)
    print("TEST 3: Similar Query (Expected: Semantic Cache Hit)")
    print("="*70)
    print()

    query3 = "Tell me about Python programming language"
    print(f"👤 User: {query3}")
    print("⏳ Checking semantic similarity...")

    start = time.time()
    response3 = agent.chat(query3, thread_id="demo_thread")
    latency3 = time.time() - start

    print(f"🤖 Assistant: {response3[:150]}...")
    print(f"⚡ Latency: {latency3:.2f}s")
    print()

    stats = agent.get_cache_stats()
    print(f"📊 Cache: Hits={stats['hits']}, Misses={stats['misses']}, Hit Rate={stats['hit_rate']:.1%}")
    print()

    # === Test 4: Different query (Cache Miss) ===
    print("="*70)
    print("TEST 4: Different Query (Expected: Cache Miss)")
    print("="*70)
    print()

    query4 = "What is JavaScript used for?"
    print(f"👤 User: {query4}")
    print("⏳ Calling LLM...")

    start = time.time()
    response4 = agent.chat(query4, thread_id="demo_thread")
    latency4 = time.time() - start

    print(f"🤖 Assistant: {response4[:150]}...")
    print(f"⚡ Latency: {latency4:.2f}s")
    print()

    stats = agent.get_cache_stats()
    print(f"📊 Cache: Hits={stats['hits']}, Misses={stats['misses']}, Hit Rate={stats['hit_rate']:.1%}")
    print()

    # === Test 5: Repeat of different query (Cache Hit) ===
    print("="*70)
    print("TEST 5: Repeat Different Query (Expected: Cache Hit)")
    print("="*70)
    print()

    print(f"👤 User: {query4}")
    print("⏳ Checking cache...")

    start = time.time()
    response5 = agent.chat(query4, thread_id="demo_thread")
    latency5 = time.time() - start

    print(f"🤖 Assistant: {response5[:150]}...")
    print(f"⚡ Latency: {latency5:.2f}s")
    print(f"🚀 Speedup: {latency4/latency5:.1f}x faster")
    print()

    stats = agent.get_cache_stats()
    print(f"📊 Cache: Hits={stats['hits']}, Misses={stats['misses']}, Hit Rate={stats['hit_rate']:.1%}")
    print()

    # === Display comprehensive optimization report ===
    print("="*70)
    print("COMPREHENSIVE OPTIMIZATION REPORT")
    print("="*70)
    print()

    agent.print_optimization_report()

    # === Detailed metrics breakdown ===
    print("="*70)
    print("DETAILED METRICS")
    print("="*70)
    print()

    opt_summary = agent.get_optimization_summary()

    print("💾 Cache Performance:")
    print(f"   • Cache hit rate: {opt_summary['cache_hit_rate']:.1%}")
    print(f"   • Total requests: {opt_summary['total_requests']}")
    print(f"   • Cache entries stored: {opt_summary['cache_entries']}")
    print()

    print("💰 Cost Analysis:")
    print(f"   • Actual cost: ${opt_summary['actual_cost']:.6f}")
    print(f"   • Cost without cache: ${opt_summary['cost_without_cache']:.6f}")
    print(f"   • Savings: ${opt_summary['cost_savings']:.6f} ({opt_summary['savings_percentage']:.1f}%)")
    print()

    print("⚡ Performance Metrics:")
    print(f"   • Average latency (all): {opt_summary['avg_latency']:.2f}s")
    print(f"   • Average latency (cached): {opt_summary['avg_cached_latency']:.2f}s")
    print(f"   • Average latency (uncached): {opt_summary['avg_uncached_latency']:.2f}s")
    print(f"   • Latency improvement: {opt_summary['latency_improvement']:.1%}")
    print()

    # === Cost projection ===
    print("="*70)
    print("COST PROJECTION")
    print("="*70)
    print()

    # Project costs for 1000 similar requests
    cost_per_request_uncached = opt_summary['cost_without_cache'] / max(opt_summary['total_requests'], 1)
    cost_per_request_cached = opt_summary['actual_cost'] / max(opt_summary['total_requests'], 1)

    requests_to_project = 1000

    projected_cost_uncached = cost_per_request_uncached * requests_to_project
    projected_cost_cached = cost_per_request_cached * requests_to_project
    projected_savings = projected_cost_uncached - projected_cost_cached

    print(f"For {requests_to_project:,} requests:")
    print(f"   • Without caching: ${projected_cost_uncached:.2f}")
    print(f"   • With caching: ${projected_cost_cached:.2f}")
    print(f"   • Savings: ${projected_savings:.2f}")
    print()

    # === Final summary ===
    print("="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print()
    print("✅ Semantic caching works for similar (not just identical) queries")
    print("✅ Cache provides both cost savings and performance improvements")
    print("✅ Hit rate increases over time as cache warms up")
    print("✅ Cost tracking helps measure ROI of caching")
    print()
    print(f"💡 In this demo, caching achieved:")
    print(f"   • {opt_summary['cache_hit_rate']:.0%} cache hit rate")
    print(f"   • {opt_summary['savings_percentage']:.0f}% cost reduction")
    print(f"   • {opt_summary['latency_improvement']:.0%} latency improvement")
    print()


if __name__ == "__main__":
    main()
