---
title: Building Stateful AI Agents
sub_title: Memory Systems and Semantic Caching with LangGraph and Redis
author: Ben Labaschin | Principal Machine Learning Engineer | Workhelix
theme:
  path: themes/large-text.yaml
options:
  end_slide_shorthand: true
---

# Building Stateful AI Agents
## Memory Systems and Semantic Caching with LangGraph and Redis

<!-- column_layout: [1, 1] -->

<!-- column: 0 -->

**Connect:** \
\
🐙 @EconoBen (github.com/EconoBen) \
🌐 econoben.dev


**Workshop Repository:**
github.com/EconoBen/langgraph-redis-workshop


**Agentic Books:**

What Are AI Agents? \
ISBN: 9781098159726

Managing Memory for LLM Agents \
ISBN: 9798341661257


<!-- column: 1 -->

![Memory Architecture](images/memory-system.png)

<!-- reset_layout -->

---

# The AI Implementation Crisis

> "Nearly half of Fortune 500 executives believe artificial intelligence is actively damaging their organizations"

**May Habib, CEO, Writer AI** | TED AI Conference 2024

*Source: [VentureBeat, October 2024](https://venturebeat.com/ai/ai-is-tearing-companies-apart-writer-ai-ceo-slams-fortune-500-leaders-for)*

<!--
speaker_note: |
  Recently, an article was posted in my work Slack about how half of fortune 500 executives believe AI isn't helping their organizations.

  Now I'm not entirely sold by the validity of the survey, but taking that stat at face value I'm liable to agree: most AI products probably aren't helping how employees work.
-->

---

# The Problem Isn't the Technology

**From the article:**

> "Business leaders are making a category error, treating AI transformation like previous technology rollouts and delegating it to IT departments. This approach has led to billions of dollars spent on AI initiatives that are going nowhere."

**The core issue**: Misunderstanding the nature of AI as organizational capability, not infrastructure deployment.

<!-- speaker_note: That's because most business leaders are treating GenAI like any other IT product, when it's much different. -->

---

# Who I am and what I do

<!-- column_layout: [2, 1] -->

<!-- column: 0 -->

**My Background:**
- Principal Machine Learning Engineer
- Workhelix: AI and labor productivity

**My Mission**:
To understand what makes workers more productive and to empower organizations to leverage that understanding.

<!-- column: 1 -->

![](images/profile.png)

<!-- reset_layout -->

<!--
speaker_note: |
  At my job at Workhelix, I'm tasked with thinking about AI and labor productivity. I'm a reformed data scientist who now focuses on machine learning engineering. But I retain a lot of my learnings from that time, the fundamentals of which were this: as data scientists, our job is to help businesses make better decisions and choices to either reduce costs, increase revenue, or increase efficiency which ultimately leads to one of those two outcomes.

  In this workshop, I'll be demonstrating to you how to build AI agents that not only retain that mindset, but actually help businesses make better decisions and choices to either reduce costs, increase revenue, or increase efficiency which ultimately leads to one of those two outcomes.
-->

---

# Why Memory Systems?

<!-- column_layout: [2, 1] -->

<!-- column: 0 -->

**Doing More with Less:**
- Context is expensive
- Forgetting is expensive

**This Workshop**:
One small step toward empowering leadership and employees to use AI correctly—demonstrating fundamental patterns that enable productive AI agents.
no
<!-- column: 1 -->

![Memory Systems](images/managing_memory.png)

<!-- reset_layout -->

<!-- speaker_note:
After doing research for this book, I came to the conclusion that memory systems are the key to building productive AI agents and that doing more with the same or less context is key to the future of working with AI.
-->

---

# The Category Error in Practice

**What goes wrong:**

Treating AI agents as stateless services → Agents fail to maintain context
- No memory of previous interactions
- Repeated expensive computations
- Poor user experience
- Unmeasurable productivity impact

**What's needed:**
Understanding agent architecture: memory systems, cost optimization, and measurable outcomes.

---

# Today's Focus: Foundational Patterns

**Two core capabilities for productive AI agents:**

1. **Memory Systems** (LangGraph)
   - Short-term: Conversation context (Checkpointer)
   - Long-term: Persistent facts (Store)

2. **Semantic Caching** (Redis)
   - Cost reduction through intelligent query matching
   - Latency optimization

**Goal**: Equip you to implement agents that deliver measurable productivity gains.

---

# Workshop Structure

| Time | Section | Content |
|------|---------|---------|
| 0-15 min | **Theoretical Foundation** | LangGraph architecture, memory theory |
| 15-30 min | **Exercise 1** | Implement memory systems |
| 30-40 min | **Caching Theory** | Redis semantic caching, similarity metrics |
| 40-50 min | **Exercise 2** | Implement semantic caching |
| 50-60 min | **Exercise 3** | Measure optimization impact |

---

# Follow Along: Setup Instructions

**Clone the workshop repository:**

```bash
git clone https://github.com/EconoBen/langgraph-redis-workshop.git
cd langgraph-redis-workshop
```

**Setup environment:**

```bash
# Start Redis
docker-compose up -d

# Launch Jupyter
jupyter notebook
```

**Repository**: github.com/EconoBen/langgraph-redis-workshop

---

# Part 1: LangGraph Theoretical Foundation

## Graph-Based Agent Orchestration

---

# What is LangGraph?

**Formal Definition**:
A framework for building stateful, multi-step agent workflows represented as directed graphs where nodes perform computational transformations on shared state.

**Core Abstraction**:
Moving from function calling to cognitive architecture—agents that reason across multiple steps while maintaining coherent state.

**Why It Matters**:
Enables the shift from stateless request-response patterns to stateful agent capabilities.

---

# LangGraph Core Concepts: Glossary

**StateGraph**: Directed graph where nodes transform typed state dictionaries \
**Checkpointer**: Persistence layer for conversation state across invocations \
**Store**: Semantic memory layer for long-term fact storage and retrieval \
**Node**: Computational step (Python function) that transforms state \
**Edge**: Directed transition between nodes in the graph \
**State**: TypedDict defining the data structure flowing through the graph \
**Thread**: Isolated conversation context with unique identifier \
**Namespace**: Hierarchical organization structure for Store items

---

# Architecture Flow

**Three-Layer Integration**:

1. **StateGraph** orchestrates computational flow through Nodes connected by Edges
2. **Checkpointer** persists State snapshots for each Thread (conversation context)
3. **Store** maintains long-term facts organized by Namespace (hierarchical categories)

---

# LangGraph Memory Architecture

**Two-Tier System:**

**1. Checkpointer (Short-Term Memory)**
- Thread-scoped conversation history
- Automatic persistence of message sequences
- Temporal context window management
- Implementations: `InMemorySaver`, `PostgresSaver`, `RedisSaver`

**2. Store (Long-Term Memory)**
- Cross-thread semantic fact storage
- Searchable memory with similarity matching
- Namespace-based organization
- Implementations: `InMemoryStore`, `PostgresStore`

---

# Checkpointer: Short-Term Memory Implementation

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph
from typing_extensions import TypedDict

class State(TypedDict):
    messages: list

# Create checkpointer for conversation persistence
checkpointer = InMemorySaver()

# Compile graph with checkpointer
graph = StateGraph(State)
# ... add nodes and edges ...
app = graph.compile(checkpointer=checkpointer)

# Each thread maintains independent conversation state
app.invoke(
    {"messages": [...]},
    config={"configurable": {"thread_id": "conversation_1"}}
)
```

---

# Store: Long-Term Memory Implementation

```python
from langgraph.store.memory import InMemoryStore

# Create store for cross-thread facts
store = InMemoryStore()

# Store a fact with namespace organization
store.put(
    namespace=("user_facts", "user_123"),
    key="occupation",
    value={"fact": "Software Engineer", "confidence": 0.95}
)

# Retrieve across any thread using semantic search
results = store.search(
    namespace=("user_facts", "user_123"),
    query="What does the user do professionally?"
)

# Access stored facts
for result in results:
    print(result.value["fact"])
```

---

# Memory Types Taxonomy

**Based on cognitive science research:**

**1. Semantic Memory**
- Domain: Facts, knowledge, preferences
- Example: "User works as a Software Engineer at Google"
- Storage: LangGraph Store with semantic namespaces

**2. Episodic Memory**
- Domain: Time-stamped experiences, conversation history
- Example: "User asked about Python caching on Tuesday at 2pm"
- Storage: LangGraph Checkpointer with thread IDs

**3. Procedural Memory**
- Domain: Learned behaviors, interaction patterns
- Example: "User prefers concise technical answers"
- Storage: LangGraph Store with behavior tracking

---

# Memory Implementation Pattern

```python
# Three-node architecture: Retrieve → Process → Store

def retrieve_memory_node(state, *, store):
    """Retrieve relevant long-term memories"""
    last_message = state["messages"][-1].content
    memories = store.search(
        namespace=("user_facts", "user_123"),
        query=last_message
    )
    return {"memories": [m.value for m in memories]}

def process_node(state):
    """Generate response using memories + conversation history"""
    system_context = format_memories(state["memories"])
    messages = [system_context] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

def store_memory_node(state, *, store):
    """Extract and store new facts"""
    facts = extract_facts(state["messages"][-2].content)
    for fact in facts:
        store.put(("user_facts", "user_123"), key=uuid4(), value=fact)
    return {}
```

---

# State Management in LangGraph

**StateGraph Compilation**:

```python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(StateWithMemory)

# Add computational nodes
graph.add_node("retrieve_memory", retrieve_memory_node)
graph.add_node("process", process_node)
graph.add_node("store_memory", store_memory_node)

# Define execution flow
graph.add_edge(START, "retrieve_memory")
graph.add_edge("retrieve_memory", "process")
graph.add_edge("process", "store_memory")
graph.add_edge("store_memory", END)

# Compile with both memory layers
app = graph.compile(
    checkpointer=checkpointer,  # Short-term
    store=store                  # Long-term
)
```

---

# Configuration and Thread Management

```python
from typing_extensions import TypedDict

class Config(TypedDict):
    configurable: dict

# Thread-based conversation isolation
config_thread_1 = {
    "configurable": {
        "thread_id": "conversation_alpha",
        "user_id": "user_123"
    }
}

config_thread_2 = {
    "configurable": {
        "thread_id": "conversation_beta",
        "user_id": "user_123"  # Same user, different thread
    }
}

# Thread 1: Conversation history isolated
app.invoke({"messages": [...]}, config=config_thread_1)

# Thread 2: Different history, same long-term memories
app.invoke({"messages": [...]}, config=config_thread_2)
```

---

# Exercise 1: Implement Memory Systems

**Time**: 15 minutes

**Open in Jupyter**: `notebooks/01_memory_implementation.ipynb`

**Objectives**:
1. Implement StateGraph with Checkpointer for short-term memory
2. Configure Store for long-term semantic memory
3. Build three-node architecture (retrieve → process → store)
4. Test cross-thread memory persistence

---

# Part 2: Redis Semantic Caching Theory

## Cost Optimization Through Intelligent Query Matching

---

# Cache Theory: Foundational Principles

**Principle of Locality**:
- **Temporal Locality**: Recently accessed items likely to be accessed again
- **Spatial Locality**: Items near recently accessed items likely to be accessed

**Cache Hierarchy in Computing**:
- L1/L2/L3 CPU caches → Microsecond access
- RAM → Nanosecond access
- **Redis as L1 cache for LLMs** → Millisecond access vs. seconds for LLM calls

**Purpose**: Reduce latency and cost by avoiding redundant expensive computations.

---

# Traditional vs. Semantic Caching

**Traditional Caching (Exact Match)**:
- Key: Hash of exact query string
- Lookup: Binary (hit or miss)
- Example: `"What is Python?"` ≠ `"What is Python"`

**Semantic Caching (Similarity Match)**:
- Key: Embedding or token-based representation
- Lookup: Similarity threshold (e.g., ≥0.95)
- Example: `"What is Python?"` ≈ `"Tell me about Python"` ≈ `"Explain Python"`

**Tradeoff**: Computational cost of similarity calculation vs. savings from cache hits.

---

# Why Semantic Caching for LLMs

**Problem**: Natural language has infinite variations

```python
# All semantically equivalent, different exact strings:
"What is Python?"
"Tell me about Python"
"Explain Python to me"
"Can you describe Python?"
"Python explanation please"
```

**Solution**: Match queries by meaning, not exact string.

**Impact**: 40-70% cache hit rate vs. <5% with exact matching.

---

# Redis as Semantic Cache Infrastructure

**Redis Data Structures**:
- **Strings**: Store query → response mappings
- **Hashes**: Store query metadata (embeddings, timestamps)
- **Sorted Sets**: Maintain TTL-based expiration

**Key Features**:
- **In-memory performance**: Sub-millisecond lookups
- **Persistence options**: AOF (append-only file), RDB (snapshots)
- **Scalability**: Redis Cluster for horizontal scaling
- **TTL support**: Automatic expiration of stale entries

**Why Redis**: Speed + persistence + production-ready infrastructure.

---

# Redis Semantic Cache: Decision Flow

![Redis Cache Flow](images/redis-cache-flow.png)

**Cache Decision Flow**:
1. **Tokenize incoming query** (split into tokens/generate embedding)
2. **Fetch all cached queries** from Redis and compare
3. **Calculate similarity** (Jaccard or Cosine) for each cached query
4. **Check threshold**: If any similarity ≥ threshold → **Cache Hit** (green path)
5. **Cache Miss**: Call LLM API, store result with TTL (red path)

---

# Similarity Metrics: Mathematical Foundation

**1. Jaccard Similarity (Set-Based)**

**Formula**: `J(A,B) = |A ∩ B| / |A ∪ B|`

**Example**:
```
Query A: "What is Python?"  → {what, is, python}
Query B: "Tell me about Python" → {tell, me, about, python}

Intersection: {python} = 1 word
Union: {what, is, python, tell, me, about} = 6 words

Similarity = 1/6 ≈ 0.167 (low similarity)
```

**Use Case**: Quick prototyping, no embeddings required, low latency.

---

# Similarity Metrics: Cosine Similarity

**2. Cosine Similarity (Embedding-Based)**

**Formula**: `cos(θ) = (A · B) / (||A|| × ||B||)`

**Process**:
```python
# 1. Generate embeddings (vector representations)
embedding_a = embed("What is Python?")  # [0.23, 0.61, ...]
embedding_b = embed("Tell me about Python")  # [0.25, 0.59, ...]

# 2. Calculate cosine similarity
similarity = dot_product(embedding_a, embedding_b) / (
    norm(embedding_a) * norm(embedding_b)
)
# Result: 0.96 (high similarity)
```

**Use Case**: Production systems, better semantic understanding.

**Tradeoff**: Embedding computation cost (~50ms) vs. better accuracy.

---

# Threshold Tuning: Precision vs. Recall

**Similarity Threshold**: Minimum score for cache hit

**High Threshold (0.98-1.0)**:
- High precision: Fewer false positives
- Low recall: Fewer cache hits
- Use case: When response accuracy critical

**Medium Threshold (0.90-0.95)**:
- Balanced precision/recall
- Optimal for most applications
- **Recommended starting point**

**Low Threshold (0.80-0.90)**:
- High recall: More cache hits
- Lower precision: Some false positives
- Use case: When cost savings prioritized over perfect accuracy

---

# Semantic Cache Implementation (Jaccard)

```python
from redis import Redis
from typing import Optional

class SimpleSemanticCache:
    def __init__(self, redis_client: Redis, ttl: int = 3600,
                 similarity_threshold: float = 0.90):
        self.redis = redis_client
        self.ttl = ttl
        self.threshold = similarity_threshold

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity between two texts"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = words1 & words2
        union = words1 | words2

        return len(intersection) / len(union)
```

---

# Semantic Cache Implementation (Continued)

```python
    def get(self, query: str) -> Optional[str]:
        """Retrieve cached response if similarity >= threshold"""
        cache_keys = self.redis.keys("cache:*")

        for key in cache_keys:
            cached_query = key.replace("cache:", "")
            similarity = self._jaccard_similarity(query, cached_query)

            if similarity >= self.threshold:
                return self.redis.get(key)  # Cache hit

        return None  # Cache miss

    def set(self, query: str, response: str):
        """Store query-response pair with TTL"""
        key = f"cache:{query}"
        self.redis.setex(key, self.ttl, response)
```

---

# Cache Integration with LLM Calls

```python
import time

def cached_llm_call(query: str, llm, cache: SimpleSemanticCache):
    """LLM call with semantic caching"""

    # Check cache first
    start = time.time()
    cached_response = cache.get(query)

    if cached_response:
        latency = time.time() - start
        return {
            "response": cached_response,
            "cached": True,
            "latency": latency,  # ~0.001s
            "cost": 0.0          # No LLM call
        }

    # Cache miss: call LLM
    response = llm.invoke(query)
    latency = time.time() - start

    # Store in cache
    cache.set(query, response.content)

    return {
        "response": response.content,
        "cached": False,
        "latency": latency,  # ~2.5s
        "cost": calculate_cost(response)
    }
```

---

# Cost Model: Economic Analysis

**Token-Based Pricing** (Example: Claude Sonnet):
- Input tokens: $3.00 per 1M tokens
- Output tokens: $15.00 per 1M tokens

**Cost Formula**:
```
Cost_call = (input_tokens / 1000) × cost_per_1k_input +
            (output_tokens / 1000) × cost_per_1k_output

Cost_total = (misses × Cost_call) + (total_calls × Cost_cache)
```

**Where**:
- `Cost_cache` ≈ $0.0001 (Redis lookup + similarity calc)
- `Cost_call` ≈ $0.03 (average LLM call)

**Savings**:
```
Savings = (hit_rate × total_calls × Cost_call) -
          (total_calls × Cost_cache)
```

---

# Break-Even Analysis

**When does caching pay off?**

**Given**:
- LLM cost: $0.03 per call
- Cache cost: $0.0001 per lookup
- Hit rate: `h`
- Total calls: `n`

**Break-even equation**:
```
Savings ≥ Infrastructure_cost

h × n × 0.03 - n × 0.0001 ≥ Redis_infrastructure

Minimum hit rate for positive ROI:
h ≥ (Redis_infrastructure / n + 0.0001) / 0.03
```

**For most production workloads**: Break-even at ~5-10% hit rate.
**Typical achieved hit rate**: 40-70% (5-10x ROI).

---

# Production Redis Configuration

```python
from redis import Redis

# Development: Local Redis
redis_client = Redis.from_url(
    "redis://localhost:6379",
    decode_responses=True  # Automatic string decoding
)

# Production: Redis with connection pooling
redis_client = Redis.from_url(
    "redis://production-host:6379",
    decode_responses=True,
    max_connections=50,      # Connection pool size
    socket_timeout=5,        # Timeout for operations
    socket_connect_timeout=5 # Timeout for connection
)

# Test connection
redis_client.ping()  # Returns True if connected
```

---

# Redis Persistence Strategies

**Append-Only File (AOF)**:
- Logs every write operation
- Better durability, slower performance
- Config: `appendonly yes`

**Redis Database (RDB)**:
- Point-in-time snapshots
- Faster, less durable
- Config: `save 900 1` (save if 1 write in 900s)

**Hybrid Approach** (Recommended for production):
```
appendonly yes
save 900 1
```

**Cache-specific consideration**: Some data loss acceptable for cache, prioritize performance.

---

# Exercise 2: Implement Semantic Caching

**Time**: 10 minutes

**Open in Jupyter**: `notebooks/02_redis_caching.ipynb`

**Objectives**:
1. Implement SimpleSemanticCache with Jaccard similarity
2. Configure Redis client with proper TTL
3. Integrate cache with LLM invocation pattern
4. Measure cache hit rate and latency improvements

---

# Part 3: Integration Patterns

## Unified Architecture for Memory + Caching

---

# Why Both Memory and Cache?

**Different Optimization Targets**:

**Memory (LangGraph Store)**:
- **Goal**: Context and personalization
- **Metric**: User satisfaction, conversation coherence
- **Persistence**: Long-term (days/weeks)
- **Scope**: Per-user

**Cache (Redis)**:
- **Goal**: Cost and latency reduction
- **Metric**: Hit rate, cost savings
- **Persistence**: Short-term (hours)
- **Scope**: Global (all users)

**Together**: Personalized, fast, cost-effective agents.

---

# Integrated Architecture Pattern

**Retrieve Path** (User query → Response):
```
1. Check semantic cache → If hit, return cached response
2. Retrieve user memories from Store
3. Combine memories + conversation history
4. Call LLM with enriched context
5. Store response in cache
6. Update long-term memories if needed
```

**Benefits**:
- Cache handles repetitive queries (cost savings)
- Memory handles personalization (user experience)
- Both reduce LLM calls (latency + cost)

---

# Complete Agent Implementation

```python
class OptimizedAgent:
    def __init__(self, llm, checkpointer, store, cache):
        self.llm = llm
        self.checkpointer = checkpointer
        self.store = store
        self.cache = cache
        self.cost_tracker = CostTracker()

    def invoke(self, query: str, config: dict):
        # 1. Check cache
        cached = self.cache.get(query)
        if cached:
            self.cost_tracker.record_call(0, 0, cached=True, latency=0.001)
            return {"response": cached, "cached": True}

        # 2. Retrieve memories
        memories = self.store.search(
            ("user_facts", config["user_id"]),
            query=query
        )

        # 3. Build context
        context = self._build_context(memories, query)
```

---

# Complete Agent Implementation (Continued)

```python
        # 4. Call LLM
        start = time.time()
        response = self.llm.invoke(context)
        latency = time.time() - start

        # 5. Cache response
        self.cache.set(query, response.content)

        # 6. Extract and store new facts
        facts = self._extract_facts(query)
        for fact in facts:
            self.store.put(
                ("user_facts", config["user_id"]),
                key=uuid4(),
                value=fact
            )

        # 7. Track costs
        tokens = self._count_tokens(context, response)
        self.cost_tracker.record_call(
            tokens["input"], tokens["output"],
            cached=False, latency=latency
        )

        return {"response": response.content, "cached": False}
```

---

# Production Considerations: Persistence

**Development Setup**:
```python
checkpointer = InMemorySaver()
store = InMemoryStore()
redis = Redis.from_url("redis://localhost:6379")
```

**Production Setup**:
```python
# Persistent checkpointer
from langgraph.checkpoint.postgres import PostgresSaver
checkpointer = PostgresSaver(connection_string=POSTGRES_URL)

# Persistent store
from langgraph.store.postgres import PostgresStore
store = PostgresStore(connection_string=POSTGRES_URL)

# Production Redis (managed service)
redis = Redis.from_url(
    REDIS_CLOUD_URL,
    ssl=True,
    ssl_cert_reqs="required"
)
```

---

# Production Considerations: Scaling

**Horizontal Scaling (Redis Cluster)**:
```python
from redis.cluster import RedisCluster

redis_cluster = RedisCluster(
    startup_nodes=[
        {"host": "node1", "port": "6379"},
        {"host": "node2", "port": "6379"},
        {"host": "node3", "port": "6379"}
    ],
    decode_responses=True
)
```

**Namespace Sharding (Store)**:
```python
# Shard by user ID hash
shard_id = hash(user_id) % NUM_SHARDS
namespace = (f"shard_{shard_id}", "user_facts", user_id)

store.put(namespace, key, value)
```

---

# Monitoring and Observability

```python
class MetricsCollector:
    def __init__(self):
        self.metrics = {
            "cache_hits": 0,
            "cache_misses": 0,
            "total_cost": 0.0,
            "total_latency": 0.0,
            "memory_operations": 0
        }

    def record_cache_hit(self, latency):
        self.metrics["cache_hits"] += 1
        self.metrics["total_latency"] += latency

    def record_llm_call(self, cost, latency):
        self.metrics["cache_misses"] += 1
        self.metrics["total_cost"] += cost
        self.metrics["total_latency"] += latency

    def get_summary(self):
        total = self.metrics["cache_hits"] + self.metrics["cache_misses"]
        hit_rate = self.metrics["cache_hits"] / total if total > 0 else 0
        avg_latency = self.metrics["total_latency"] / total if total > 0 else 0

        return {
            "hit_rate": hit_rate,
            "avg_latency": avg_latency,
            "total_cost": self.metrics["total_cost"]
        }
```

---

# Security Considerations

**Data Isolation**:
```python
# Namespace design for multi-tenancy
namespace = ("organization_id", "user_id", "data_type")

# Never mix user data
store.put(("org_1", "user_123", "facts"), key, value)
store.put(("org_2", "user_456", "facts"), key, value)
```

**Cache TTL Policies**:
```python
# Shorter TTL for sensitive data
SENSITIVE_TTL = 300  # 5 minutes
GENERAL_TTL = 3600   # 1 hour

if is_sensitive(query):
    cache.set(query, response, ttl=SENSITIVE_TTL)
else:
    cache.set(query, response, ttl=GENERAL_TTL)
```

---

# Exercise 3: Measure Optimization Impact

**Time**: 10 minutes

**Open in Jupyter**: `notebooks/03_cost_optimization.ipynb`

**Objectives**:
1. Implement complete agent with memory + cache + cost tracking
2. Run workload with mixed queries (new, repeated, similar)
3. Calculate cost savings and latency improvements
4. Project ROI at production scale (100K, 1M requests)

---

# Results and Reflection

---

# Expected Results from Exercises

**After completing the workshop, you will have implemented:**

1. **Memory-enabled agent** with:
   - Short-term conversation history (Checkpointer)
   - Long-term fact storage (Store)
   - Cross-thread memory persistence

2. **Cost-optimized agent** with:
   - Semantic caching (40-70% hit rate)
   - 60-70% cost reduction
   - 40-50% latency improvement

3. **Production-ready patterns** for:
   - Persistence (PostgreSQL)
   - Scaling (Redis Cluster)
   - Monitoring (metrics collection)

---

# Measuring Productivity Impact

**Framework for assessing AI agent value:**

1. **Task Completion Time**
   - Baseline (without agent): X hours
   - With agent: Y hours
   - Productivity gain: (X - Y) / X

2. **Cost per Interaction**
   - Without optimization: $0.30
   - With optimization: $0.10
   - Cost reduction: 67%

3. **User Satisfaction**
   - Conversation coherence (memory)
   - Response speed (cache)
   - Personalization (long-term memory)

**Workhelix Perspective**: Measure, don't assume. Track actual productivity impact.

---

# From Theory to Practice: Key Takeaways

**Technical Implementation**:
- Memory systems enable coherent multi-turn conversations
- Semantic caching provides measurable cost/latency improvements
- Integration requires thoughtful architecture decisions

**Business Value**:
- Not all AI initiatives fail—those with solid foundations succeed
- Productivity gains require measurable outcomes
- Implementation patterns matter as much as model selection

**Next Steps**:
- Apply these patterns to your production agents
- Measure impact quantitatively
- Iterate based on data, not hype

---

# Additional Resources

**LangGraph Documentation**:
- Official docs: [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph/)
- Memory guide: [Checkpointers and Store](https://langchain-ai.github.io/langgraph/concepts/memory/)

**Redis Documentation**:
- Redis caching patterns: [redis.io/docs](https://redis.io/docs/)
- Production deployment: [Redis Enterprise](https://redis.io/docs/enterprise/)

**This Workshop**:
- Repository: [github.com/EconoBen/langgraph-redis-workshop](https://github.com/EconoBen/langgraph-redis-workshop)
- Theory supplement: `THEORY.md` (comprehensive glossary and references)

---

# Thank You

## Building Stateful AI Agents
### Memory Systems and Semantic Caching with LangGraph and Redis

**Ben Labaschin** | Workhelix | [@EconoBen](https://github.com/EconoBen)

🔗 **github.com/EconoBen/langgraph-redis-workshop**

---
