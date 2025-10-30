"""
Redis Semantic Cache Implementation

Implements semantic caching for LLM calls using Redis. Semantic caching
matches similar queries (not just exact matches) to reduce API calls and costs.

Features:
- Semantic similarity matching
- Configurable TTL
- Similarity threshold tuning
- Cache invalidation
- Hit/miss tracking

Examples:
    >>> cache = RedisSemanticCache(redis_url, similarity_threshold=0.95)
    >>> cached_llm = get_cached_llm(llm, cache)
    >>> response = cached_llm.invoke("What is Python?")
"""

import hashlib
import json
import time
from typing import Optional, Any, Dict, List
from redis import Redis
from langchain_core.language_models import BaseChatModel
from langchain_core.caches import BaseCache
from langchain_core.messages import BaseMessage, AIMessage


class RedisSemanticCache(BaseCache):
    """
    Semantic cache using Redis for LLM responses.

    Caches LLM responses and retrieves them based on semantic similarity
    rather than exact string matching.

    Args:
        redis_url: Redis connection URL
        redis_password: Redis password (optional)
        ttl: Time-to-live for cache entries in seconds (default: 3600 = 1 hour)
        similarity_threshold: Minimum similarity score for cache hits (0.0-1.0)
        namespace: Cache key namespace prefix

    Examples:
        >>> cache = RedisSemanticCache(
        ...     redis_url="redis://localhost:6379",
        ...     ttl=3600,
        ...     similarity_threshold=0.95
        ... )
    """

    def __init__(
        self,
        redis_url: str,
        redis_password: Optional[str] = None,
        ttl: int = 3600,
        similarity_threshold: float = 0.95,
        namespace: str = "llm_cache"
    ):
        self.redis_url = redis_url
        self.ttl = ttl
        self.similarity_threshold = similarity_threshold
        self.namespace = namespace

        # Connect to Redis
        self.redis_client = Redis.from_url(
            redis_url,
            password=redis_password,
            decode_responses=True
        )

        # Verify connection
        self.redis_client.ping()

        # Metrics
        self._hits = 0
        self._misses = 0

    def _generate_key(self, prompt: str, llm_string: str) -> str:
        """Generate cache key from prompt and LLM configuration."""
        # Include LLM config in key to ensure different models don't share cache
        content = f"{llm_string}:{prompt}"
        hash_value = hashlib.sha256(content.encode()).hexdigest()
        return f"{self.namespace}:{hash_value}"

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity between two texts.

        This is a simplified implementation using token overlap.
        For production, use embeddings-based similarity.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score between 0.0 and 1.0
        """
        # Simplified Jaccard similarity
        # In production, use sentence transformers or OpenAI embeddings

        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())

        if not tokens1 or not tokens2:
            return 0.0

        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)

        return len(intersection) / len(union)

    def lookup(self, prompt: str, llm_string: str) -> Optional[List[Any]]:
        """
        Look up cached response for a prompt.

        Args:
            prompt: Input prompt
            llm_string: LLM configuration string

        Returns:
            Cached response if found and similarity >= threshold, else None
        """
        # Try exact match first
        exact_key = self._generate_key(prompt, llm_string)
        cached = self.redis_client.get(exact_key)

        if cached:
            self._hits += 1
            result = json.loads(cached)
            return [AIMessage(content=result["content"])]

        # Try semantic similarity search
        # In production, use vector similarity search (e.g., Redis Vector Similarity)
        # For this workshop, we'll use a simplified approach

        # Get all keys in namespace
        pattern = f"{self.namespace}:*"
        cache_keys = list(self.redis_client.scan_iter(match=pattern, count=100))

        best_similarity = 0.0
        best_match = None

        for key in cache_keys[:50]:  # Limit search for performance
            try:
                cached_data = self.redis_client.get(key)
                if not cached_data:
                    continue

                cached_obj = json.loads(cached_data)
                cached_prompt = cached_obj.get("prompt", "")

                similarity = self._calculate_similarity(prompt, cached_prompt)

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = cached_obj

            except Exception:
                continue

        # Return if similarity meets threshold
        if best_similarity >= self.similarity_threshold and best_match:
            self._hits += 1
            return [AIMessage(content=best_match["content"])]

        self._misses += 1
        return None

    def update(self, prompt: str, llm_string: str, return_val: List[Any]) -> None:
        """
        Store a new response in the cache.

        Args:
            prompt: Input prompt
            llm_string: LLM configuration string
            return_val: LLM response to cache
        """
        key = self._generate_key(prompt, llm_string)

        # Extract content from response
        if return_val and len(return_val) > 0:
            if isinstance(return_val[0], BaseMessage):
                content = return_val[0].content
            else:
                content = str(return_val[0])
        else:
            content = ""

        # Store with metadata
        cache_data = {
            "prompt": prompt,
            "content": content,
            "timestamp": time.time(),
            "llm_string": llm_string
        }

        # Set with TTL
        self.redis_client.setex(
            key,
            self.ttl,
            json.dumps(cache_data)
        )

    def clear(self, **kwargs: Any) -> None:
        """Clear all cache entries in this namespace."""
        pattern = f"{self.namespace}:*"
        keys = list(self.redis_client.scan_iter(match=pattern))

        if keys:
            self.redis_client.delete(*keys)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache metrics
        """
        total_requests = self._hits + self._misses
        hit_rate = self._hits / total_requests if total_requests > 0 else 0.0

        # Count cache entries
        pattern = f"{self.namespace}:*"
        entry_count = sum(1 for _ in self.redis_client.scan_iter(match=pattern, count=1000))

        return {
            "hits": self._hits,
            "misses": self._misses,
            "total_requests": total_requests,
            "hit_rate": hit_rate,
            "cache_entries": entry_count,
            "ttl": self.ttl,
            "similarity_threshold": self.similarity_threshold
        }

    def reset_stats(self) -> None:
        """Reset hit/miss counters."""
        self._hits = 0
        self._misses = 0


def get_cached_llm(
    llm: BaseChatModel,
    redis_url: str,
    redis_password: Optional[str] = None,
    ttl: int = 3600,
    similarity_threshold: float = 0.95
) -> BaseChatModel:
    """
    Wrap an LLM with Redis semantic caching.

    Args:
        llm: Base LLM to wrap
        redis_url: Redis connection URL
        redis_password: Redis password (optional)
        ttl: Cache TTL in seconds
        similarity_threshold: Similarity threshold for cache hits

    Returns:
        LLM wrapped with caching

    Examples:
        >>> from src.utils.llm_provider import get_llm
        >>> llm = get_llm()
        >>> cached_llm = get_cached_llm(
        ...     llm,
        ...     redis_url="redis://localhost:6379",
        ...     ttl=3600
        ... )
        >>> response = cached_llm.invoke("What is Python?")
    """
    cache = RedisSemanticCache(
        redis_url=redis_url,
        redis_password=redis_password,
        ttl=ttl,
        similarity_threshold=similarity_threshold
    )

    # Note: LangChain's set_llm_cache is global
    # For per-instance caching, we'd need to implement a wrapper
    # This is a simplified version for the workshop

    from langchain.globals import set_llm_cache
    set_llm_cache(cache)

    return llm


class CachedLLMWrapper:
    """
    Wrapper for LLM with instance-level caching.

    Provides a cleaner interface for cache management.

    Args:
        llm: Base LLM instance
        cache: RedisSemanticCache instance

    Examples:
        >>> cache = RedisSemanticCache(redis_url)
        >>> cached_llm = CachedLLMWrapper(llm, cache)
        >>> response = cached_llm.invoke("Hello")
        >>> stats = cached_llm.get_cache_stats()
    """

    def __init__(self, llm: BaseChatModel, cache: RedisSemanticCache):
        self.llm = llm
        self.cache = cache
        self._llm_string = str(llm)

    def invoke(self, messages: Any, **kwargs) -> Any:
        """
        Invoke LLM with caching.

        Args:
            messages: Input messages (str or list of messages)
            **kwargs: Additional arguments for LLM

        Returns:
            LLM response (from cache or fresh call)
        """
        # Convert messages to string for cache lookup
        if isinstance(messages, str):
            prompt = messages
        elif isinstance(messages, list):
            prompt = "\n".join(
                msg.content if isinstance(msg, BaseMessage) else str(msg)
                for msg in messages
            )
        else:
            prompt = str(messages)

        # Try cache
        cached_response = self.cache.lookup(prompt, self._llm_string)
        if cached_response:
            return cached_response[0]

        # Call LLM
        response = self.llm.invoke(messages, **kwargs)

        # Store in cache
        self.cache.update(prompt, self._llm_string, [response])

        return response

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return self.cache.get_stats()

    def clear_cache(self) -> None:
        """Clear all cache entries."""
        self.cache.clear()

    def reset_stats(self) -> None:
        """Reset cache statistics."""
        self.cache.reset_stats()


# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from src.utils.llm_provider import get_llm

    load_dotenv()

    # Get Redis URL
    redis_url = os.getenv("UPSTASH_REDIS_REST_URL") or "redis://localhost:6379"
    redis_password = os.getenv("UPSTASH_REDIS_REST_TOKEN")

    print("Testing Redis Semantic Cache...\n")

    # Create cache
    cache = RedisSemanticCache(
        redis_url=redis_url,
        redis_password=redis_password,
        ttl=300,  # 5 minutes
        similarity_threshold=0.9
    )

    # Create cached LLM
    llm = get_llm()
    cached_llm = CachedLLMWrapper(llm, cache)

    # Test 1: Fresh call
    print("Test 1: First call (should miss cache)")
    response1 = cached_llm.invoke("What is Python?")
    print(f"Response: {response1.content[:100]}...")
    stats = cached_llm.get_cache_stats()
    print(f"Stats: Hits={stats['hits']}, Misses={stats['misses']}\n")

    # Test 2: Exact repeat (should hit cache)
    print("Test 2: Exact repeat (should hit cache)")
    response2 = cached_llm.invoke("What is Python?")
    print(f"Response: {response2.content[:100]}...")
    stats = cached_llm.get_cache_stats()
    print(f"Stats: Hits={stats['hits']}, Misses={stats['misses']}\n")

    # Test 3: Similar query (should hit if similarity >= threshold)
    print("Test 3: Similar query (semantic match)")
    response3 = cached_llm.invoke("Tell me about Python")
    print(f"Response: {response3.content[:100]}...")
    stats = cached_llm.get_cache_stats()
    print(f"Stats: Hits={stats['hits']}, Misses={stats['misses']}\n")

    print(f"Final hit rate: {stats['hit_rate']:.1%}")
