# Theoretical Foundations: AI Agent Architecture

## Comprehensive Glossary and Reference

This document provides theoretical foundations for the concepts covered in the "Practical AI Agent Architecture" workshop. It serves as a comprehensive reference for LangGraph memory systems, Redis semantic caching, and production deployment patterns.

---

## Table of Contents

1. [LangGraph Core Concepts](#langgraph-core-concepts)
2. [Memory Systems Theory](#memory-systems-theory)
3. [Semantic Caching Theory](#semantic-caching-theory)
4. [Cost Economics](#cost-economics)
5. [Production Patterns](#production-patterns)
6. [Mathematical Foundations](#mathematical-foundations)
7. [References & Further Reading](#references--further-reading)

---

## LangGraph Core Concepts

### StateGraph

**Definition**: A directed graph data structure where nodes represent computational transformations and edges define execution flow, operating on a shared typed state dictionary.

**Mathematical Representation**:
```
G = (V, E, S)
where:
  V = set of nodes (computational functions)
  E = set of directed edges (transitions)
  S = TypedDict (shared state)
```

**Properties**:
- **Deterministic**: Given state S and node N, output is deterministic
- **Composable**: Multiple graphs can be composed into larger workflows
- **Type-safe**: State transformations preserve type contracts (TypedDict)

**Implementation**:
```python
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

class State(TypedDict):
    messages: list
    context: dict

graph = StateGraph(State)
graph.add_node("process", lambda s: {"messages": [...], "context": {...}})
graph.add_edge(START, "process")
graph.add_edge("process", END)
app = graph.compile()
```

---

### Checkpointer

**Definition**: A persistence mechanism that maintains conversation state across graph invocations, providing thread-based isolation and automatic state management.

**Conceptual Model**: Analogous to database transactions with ACID properties for conversation state.

**Characteristics**:
- **Thread-scoped**: Each thread_id maintains independent state history
- **Automatic**: No manual save/load required
- **Versioned**: Each invocation creates a new checkpoint version
- **Queryable**: Can retrieve historical state at any checkpoint

**Implementations**:

| Implementation | Storage | Persistence | Use Case |
|----------------|---------|-------------|----------|
| `InMemorySaver` | RAM | None | Development, testing |
| `SqliteSaver` | Local file | Disk | Single-instance production |
| `PostgresSaver` | PostgreSQL | ACID-compliant DB | Multi-instance production |
| `RedisSaver` | Redis | In-memory with AOF/RDB | High-throughput production |

**Theoretical Basis**: Implements the **Von Neumann architecture** concept of working memory (RAM) for agents.

---

### Store

**Definition**: A semantic memory layer providing cross-thread fact storage with similarity-based retrieval and hierarchical namespace organization.

**Conceptual Model**: Combines aspects of:
- **Key-value stores** (fast lookup)
- **Vector databases** (similarity search)
- **Document stores** (structured data)

**Namespace Design**:
```python
namespace: tuple[str, ...]

Examples:
  ("user_facts", "user_123")                    # User-specific facts
  ("organization_123", "user_456", "preferences") # Org-scoped user prefs
  ("agent_strategies", "task_type_A")           # Agent learning
```

**Operations**:

```python
# Store operation
store.put(
    namespace=("user_facts", "user_123"),
    key="occupation",
    value={"fact": "Software Engineer", "confidence": 0.95, "source": "conversation"}
)

# Search operation (semantic)
results = store.search(
    namespace=("user_facts", "user_123"),
    query="What does the user do professionally?"
)
# Returns items sorted by relevance
```

**Theoretical Basis**: Implements **semantic memory** from cognitive science—long-term storage of facts and knowledge.

---

### Node

**Definition**: A computational unit (Python function) that accepts state as input and returns state updates as output.

**Function Signature**:
```python
def node_function(state: State, config: RunnableConfig, *, store: BaseStore) -> dict:
    """
    Args:
        state: Current graph state (TypedDict)
        config: Runtime configuration (thread_id, etc.)
        store: Optional store instance for memory operations

    Returns:
        dict: Partial state updates to merge with current state
    """
    pass
```

**Properties**:
- **Pure function preference**: Ideally deterministic given inputs
- **Partial updates**: Return only changed state fields
- **Composable**: Can call other functions/services
- **Error handling**: Should handle exceptions gracefully

**Example**:
```python
def retrieve_memories_node(state: State, *, store: BaseStore) -> dict:
    last_message = state["messages"][-1].content
    results = store.search(("user_facts", "user_123"), query=last_message)
    memories = [r.value for r in results]
    return {"memories": memories}  # Partial update
```

---

### Edge

**Definition**: A directed connection between nodes defining execution flow.

**Types**:

1. **Conditional Edge**: Runtime decision on next node
   ```python
   def should_continue(state):
       return "continue" if state["count"] < 10 else "end"

   graph.add_conditional_edges("process", should_continue, {
       "continue": "process",
       "end": END
   })
   ```

2. **Static Edge**: Fixed transition
   ```python
   graph.add_edge("node_a", "node_b")
   ```

**Properties**:
- **Acyclic preference**: Avoid infinite loops (though cycles allowed for iteration)
- **Type-safe**: All paths must preserve state type contract
- **Deterministic**: Given state, next node is deterministic

---

### State

**Definition**: A TypedDict specifying the data structure flowing through the graph.

**Design Principles**:

1. **Type Safety**: Use TypedDict for IDE support and runtime validation
2. **Immutability Preference**: Treat state as immutable, return new state
3. **Minimal Scope**: Include only data needed across nodes
4. **Clear Semantics**: Field names should be self-documenting

**Example**:
```python
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages

class ConversationState(TypedDict):
    messages: Annotated[list, add_messages]  # Auto-deduplication
    user_id: str
    session_id: str
    context: dict
    memories: list[str]
```

**Special Annotations**:
- `Annotated[list, add_messages]`: Automatic message deduplication and merging
- Custom reducers for complex merge logic

---

### Thread

**Definition**: An isolated conversation context identified by a unique `thread_id`, maintaining independent state history.

**Purpose**: Enable multi-user systems where each user/conversation has separate state.

**Configuration**:
```python
config = {
    "configurable": {
        "thread_id": "conversation_abc123",
        "user_id": "user_456"  # Optional metadata
    }
}

response = app.invoke({"messages": [...]}, config=config)
```

**Thread Isolation Guarantees**:
- State modifications in thread A do not affect thread B
- Checkpoints are thread-specific
- Concurrent access to different threads is safe

---

### Namespace

**Definition**: A hierarchical tuple-based organization structure for Store items, enabling scoped data access and multi-tenancy.

**Design Patterns**:

1. **User-scoped**:
   ```python
   ("user_facts", "user_123")
   ```

2. **Organization + User**:
   ```python
   ("org_456", "user_123", "preferences")
   ```

3. **Agent-specific**:
   ```python
   ("agent_strategies", "customer_support")
   ```

4. **Temporal**:
   ```python
   ("events", "2025-01", "user_123")
   ```

**Scoping Rules**:
- More specific namespaces for finer-grained access control
- Hierarchical for efficient prefix queries
- Tuple immutability ensures namespace integrity

---

## Memory Systems Theory

### Von Neumann Architecture Analogy

LangGraph memory systems map directly to Von Neumann computer architecture:

| Von Neumann Component | LangGraph Component | Purpose |
|-----------------------|---------------------|---------|
| **RAM (volatile)** | Checkpointer | Working memory for active computation |
| **Disk (persistent)** | Store | Long-term storage surviving restarts |
| **CPU** | Nodes | Computational transformations |
| **Program Counter** | Graph edges | Execution flow control |

**Implications**:
- Checkpointer = fast, temporary (conversation state)
- Store = slower, permanent (accumulated knowledge)
- Both needed for complete agent cognition

---

### Cognitive Science Memory Taxonomy

LangGraph implements memory types from cognitive psychology research:

#### 1. Semantic Memory

**Definition**: Long-term memory of facts, concepts, and meanings independent of personal experience.

**Characteristics**:
- Context-free knowledge
- Not tied to specific episodes
- Slowly changing over time
- High confidence in stored facts

**Examples**:
- "User's occupation: Software Engineer"
- "User prefers Python over JavaScript"
- "User lives in San Francisco"

**Implementation Pattern**:
```python
store.put(
    namespace=("semantic_memory", "user_123"),
    key="occupation",
    value={
        "fact": "Software Engineer at Google",
        "category": "professional",
        "confidence": 0.95,
        "last_updated": "2025-01-15"
    }
)
```

---

#### 2. Episodic Memory

**Definition**: Memory of specific events and experiences, temporally and contextually bound.

**Characteristics**:
- Time-stamped experiences
- Contextually rich
- Ordered chronologically
- Degrades over time (can be summarized)

**Examples**:
- "User asked about caching at 2:30pm on Tuesday"
- "Previous conversation about Python debugging"
- "User expressed frustration with slow performance"

**Implementation Pattern**:
```python
# Automatic via Checkpointer
checkpointer = PostgresSaver(DATABASE_URL)
app = graph.compile(checkpointer=checkpointer)

# Each message automatically becomes part of episodic memory
app.invoke(
    {"messages": [HumanMessage("Tell me about caching")]},
    config={"configurable": {"thread_id": "conv_123"}}
)
```

---

#### 3. Procedural Memory

**Definition**: Memory of how to perform tasks and procedures, often implicit and learned through repetition.

**Characteristics**:
- Skill-based knowledge
- Improves with practice
- Often unconscious/automatic
- Resistant to forgetting

**Examples**:
- "For code review tasks, detailed analysis yields 85% user satisfaction"
- "User responds better to brief answers in the morning"
- "Technical questions should include code examples"

**Implementation Pattern**:
```python
store.put(
    namespace=("procedural_memory", "agent_strategies"),
    key=f"strategy_{task_type}_{strategy_id}",
    value={
        "task_type": "code_review",
        "approach": {
            "style": "detailed",
            "focus": ["security", "performance"],
            "code_examples": True
        },
        "success_rate": 0.85,
        "sample_size": 47,
        "last_used": "2025-01-15T14:30:00Z"
    }
)
```

---

### Memory Architecture Pattern

**Three-Node Pipeline**:

```
┌─────────────┐      ┌──────────┐      ┌────────────┐
│  Retrieve   │─────→│ Process  │─────→│   Store    │
│  Memory     │      │          │      │   Memory   │
└─────────────┘      └──────────┘      └────────────┘
      ↓                    ↓                  ↓
  [Store]              [LLM]              [Store]
```

**Flow**:
1. **Retrieve**: Query Store for relevant long-term memories
2. **Process**: Generate response using memories + conversation history
3. **Store**: Extract and persist new facts to Store

**Code Implementation**:
```python
def retrieve_memory_node(state, *, store):
    query = state["messages"][-1].content
    memories = store.search(("user_facts", "user_123"), query=query)
    return {"memories": [m.value["fact"] for m in memories]}

def process_node(state):
    context = build_context(state["memories"])
    messages = [context] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

def store_memory_node(state, *, store):
    facts = extract_facts(state["messages"][-2].content)
    for fact in facts:
        store.put(("user_facts", "user_123"), str(uuid4()), {"fact": fact})
    return {}
```

---

## Semantic Caching Theory

### Cache Locality Principles

**Temporal Locality**: If data is accessed, it will likely be accessed again soon.
- **Application to LLMs**: Similar queries often occur in bursts
- **Implication**: Cache recent responses with reasonable TTL

**Spatial Locality**: If data is accessed, nearby data will likely be accessed.
- **Application to LLMs**: Semantically similar queries often co-occur
- **Implication**: Use semantic similarity, not just exact match

---

### Cache Hierarchy

Traditional computing has multi-level caches:
```
CPU Registers → L1 Cache → L2 Cache → L3 Cache → RAM → Disk
(fastest)                                              (slowest)
```

For LLM systems:
```
Redis Semantic Cache → LLM API Call
(milliseconds, cheap)   (seconds, expensive)
```

**Redis as L1 Cache for LLMs**:
- Access time: 1-10ms (vs 1-5s for LLM)
- Cost: $0.0001 per lookup (vs $0.01-0.10 per LLM call)
- Hit rate: 40-70% typical

---

### Traditional vs. Semantic Caching

**Traditional Caching (Exact Match)**:

```python
def traditional_cache_lookup(query: str, cache: dict) -> Optional[str]:
    key = hashlib.sha256(query.encode()).hexdigest()
    return cache.get(key)
```

**Limitations**:
- "What is Python?" ≠ "What is Python" (whitespace)
- "What is Python?" ≠ "Tell me about Python" (semantic equivalence)
- Hit rate: <5% for natural language

---

**Semantic Caching (Similarity-Based)**:

```python
def semantic_cache_lookup(query: str, cache: SemanticCache,
                          threshold: float = 0.95) -> Optional[str]:
    for cached_query, response in cache.items():
        similarity = calculate_similarity(query, cached_query)
        if similarity >= threshold:
            return response
    return None
```

**Advantages**:
- Handles paraphrasing and variations
- Tolerates minor typos/whitespace
- Hit rate: 40-70% for natural language

**Tradeoff**:
- Additional computation for similarity calculation
- Tunable threshold (precision vs recall)

---

### Similarity Metrics

#### Jaccard Similarity (Set-Based)

**Formula**:
```
J(A, B) = |A ∩ B| / |A ∪ B|
```

where A and B are sets of tokens (words)

**Example Calculation**:
```python
query_a = "What is Python?"  # {what, is, python}
query_b = "Tell me about Python"  # {tell, me, about, python}

intersection = {python}  # 1 word
union = {what, is, python, tell, me, about}  # 6 words

similarity = 1 / 6 ≈ 0.167
```

**Properties**:
- Range: [0, 1]
- Symmetric: J(A,B) = J(B,A)
- Fast: O(|A| + |B|)
- No ML required

**Limitations**:
- Ignores word order
- Treats all words equally (no semantic weighting)
- Poor for short texts (high variance)

**Use Cases**:
- Quick prototyping
- Low-latency requirements
- No embedding infrastructure

---

#### Cosine Similarity (Embedding-Based)

**Formula**:
```
cos(θ) = (A · B) / (||A|| × ||B||)
```

where A and B are embedding vectors

**Example Calculation**:
```python
embedding_a = [0.23, 0.61, -0.45, ...]  # 1536-dim vector
embedding_b = [0.25, 0.59, -0.43, ...]  # 1536-dim vector

dot_product = sum(a_i * b_i for a_i, b_i in zip(embedding_a, embedding_b))
norm_a = sqrt(sum(a_i**2 for a_i in embedding_a))
norm_b = sqrt(sum(b_i**2 for b_i in embedding_b))

similarity = dot_product / (norm_a * norm_b)  # ≈ 0.96
```

**Properties**:
- Range: [-1, 1] (typically [0,1] for text embeddings)
- Symmetric: cos(A,B) = cos(B,A)
- Semantic: Captures meaning, not just tokens
- Requires: Embedding model (OpenAI, Cohere, etc.)

**Computational Cost**:
- Embedding generation: ~50ms per query
- Similarity calculation: O(d) where d = embedding dimension

**Use Cases**:
- Production systems
- High accuracy requirements
- Semantic understanding critical

---

### Threshold Tuning

**Precision vs. Recall Tradeoff**:

```
Precision = True Positives / (True Positives + False Positives)
Recall = True Positives / (True Positives + False Negatives)
```

**For caching**:
- **True Positive**: Cached response is semantically equivalent
- **False Positive**: Cached response is not equivalent (cache pollution)
- **False Negative**: Miss on semantically equivalent query (wasted LLM call)

**Threshold Selection**:

| Threshold | Precision | Recall | Hit Rate | Use Case |
|-----------|-----------|--------|----------|----------|
| 0.98-1.0 | Very High | Low | 10-20% | Critical accuracy |
| 0.90-0.95 | High | Medium | 40-60% | **Recommended** |
| 0.80-0.90 | Medium | High | 60-80% | Cost optimization priority |

**Empirical Tuning**:
```python
# A/B test different thresholds
for threshold in [0.85, 0.90, 0.95]:
    cache = SemanticCache(threshold=threshold)
    metrics = run_workload(cache)
    print(f"Threshold {threshold}: hit_rate={metrics.hit_rate}, "
          f"false_positive_rate={metrics.fp_rate}")
```

---

## Cost Economics

### Token-Based Pricing Model

**LLM Providers** charge per token (roughly 0.75 words per token):

**Example Pricing** (as of January 2025):

| Provider | Model | Input (per 1M tokens) | Output (per 1M tokens) |
|----------|-------|-----------------------|------------------------|
| Anthropic | Claude Sonnet 4.5 | $3.00 | $15.00 |
| OpenAI | GPT-4 Turbo | $10.00 | $30.00 |
| OpenAI | GPT-4o Mini | $0.15 | $0.60 |

**Cost Formula**:
```
Cost_call = (input_tokens / 1,000,000) × Price_input +
            (output_tokens / 1,000,000) × Price_output
```

**Example**:
```python
# Claude Sonnet call
input_tokens = 1500
output_tokens = 500

cost = (1500 / 1_000_000) × 3.00 + (500 / 1_000_000) × 15.00
     = 0.0045 + 0.0075
     = $0.012 per call
```

---

### Cache Economics

**Cache Cost Components**:

1. **Infrastructure**: Redis hosting ($0-50/month for small scale)
2. **Similarity Computation**: Negligible for Jaccard, ~$0.0001 for embeddings
3. **Network**: Minimal for local/cloud Redis

**Total Cache Cost per Lookup**: ~$0.0001

**Comparison**:
```
LLM Call:  $0.01 - $0.10
Cache Hit: $0.0001
Ratio:     100x - 1000x cheaper
```

---

### Break-Even Analysis

**Question**: What cache hit rate makes caching profitable?

**Variables**:
- `C_llm` = Cost per LLM call
- `C_cache` = Cost per cache lookup
- `h` = Hit rate (0 to 1)
- `n` = Total requests
- `C_infra` = Redis infrastructure cost

**Total Cost with Cache**:
```
Cost_with_cache = (n × h × C_cache) + (n × (1-h) × C_llm) + C_infra
```

**Total Cost without Cache**:
```
Cost_without_cache = n × C_llm
```

**Savings**:
```
Savings = Cost_without_cache - Cost_with_cache
        = n × C_llm - (n × h × C_cache) - (n × (1-h) × C_llm) - C_infra
        = n × h × (C_llm - C_cache) - C_infra
```

**Break-Even Condition** (`Savings ≥ 0`):
```
h ≥ C_infra / (n × (C_llm - C_cache))
```

**Example**:
```python
C_llm = 0.03        # $0.03 per LLM call
C_cache = 0.0001    # $0.0001 per cache lookup
C_infra = 20        # $20/month Redis
n = 10_000          # 10K requests/month

h_breakeven = 20 / (10_000 × (0.03 - 0.0001))
            = 20 / 299
            ≈ 0.067 (6.7%)
```

**Interpretation**: Need only 6.7% hit rate to break even. Typical hit rates of 40-70% provide 5-10x ROI.

---

### ROI Calculation

**Return on Investment**:
```
ROI = (Savings - Investment) / Investment
```

**Example** (1M requests/month, 60% hit rate):
```python
# Costs
C_llm = 0.03
C_cache = 0.0001
C_infra_monthly = 50  # $50/month for Redis
h = 0.60
n = 1_000_000

# With cache
cost_with = (n × h × C_cache) + (n × (1-h) × C_llm) + C_infra_monthly
         = (1M × 0.6 × 0.0001) + (1M × 0.4 × 0.03) + 50
         = 60 + 12_000 + 50
         = $12,110/month

# Without cache
cost_without = n × C_llm
             = 1M × 0.03
             = $30,000/month

# ROI
savings = 30_000 - 12_110 = $17,890/month
investment = 50  # Redis infrastructure
ROI = 17,890 / 50 = 357.8 = 35,780%
```

**Annual Savings**: $17,890 × 12 = $214,680

---

## Production Patterns

### Persistence Strategies

#### Checkpointer Persistence

**Development**:
```python
from langgraph.checkpoint.memory import InMemorySaver
checkpointer = InMemorySaver()  # Lost on restart
```

**Production (PostgreSQL)**:
```python
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = PostgresSaver.from_conn_string(
    "postgresql://user:pass@host:5432/dbname"
)
```

**Schema**:
```sql
CREATE TABLE checkpoints (
    thread_id TEXT,
    checkpoint_id TEXT,
    parent_checkpoint_id TEXT,
    checkpoint BYTEA,
    metadata JSONB,
    PRIMARY KEY (thread_id, checkpoint_id)
);
```

---

#### Store Persistence

**Development**:
```python
from langgraph.store.memory import InMemoryStore
store = InMemoryStore()  # Lost on restart
```

**Production (PostgreSQL)**:
```python
from langgraph.store.postgres import PostgresStore

store = PostgresStore.from_conn_string(
    "postgresql://user:pass@host:5432/dbname"
)
```

**Schema**:
```sql
CREATE TABLE store (
    namespace TEXT[],
    key TEXT,
    value JSONB,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (namespace, key)
);

CREATE INDEX idx_namespace ON store USING GIN (namespace);
```

---

### Scaling Patterns

#### Horizontal Scaling (Redis Cluster)

**Configuration**:
```python
from redis.cluster import RedisCluster

redis_cluster = RedisCluster(
    startup_nodes=[
        {"host": "redis-node-1", "port": 6379},
        {"host": "redis-node-2", "port": 6379},
        {"host": "redis-node-3", "port": 6379},
        {"host": "redis-node-4", "port": 6379},
        {"host": "redis-node-5", "port": 6379},
        {"host": "redis-node-6", "port": 6379}
    ],
    decode_responses=True,
    skip_full_coverage_check=False,  # Ensure full hash slot coverage
    max_connections_per_node=50
)
```

**Sharding**: Redis Cluster automatically shards data across nodes using hash slots (16384 slots).

**Benefits**:
- Horizontal scalability
- High availability (replica nodes)
- Automatic failover

---

#### Namespace Sharding (Store)

**Strategy**: Distribute Store data across multiple PostgreSQL instances based on namespace prefix.

```python
def get_shard_id(namespace: tuple[str, ...]) -> int:
    """Deterministic sharding based on namespace"""
    namespace_str = ":".join(namespace)
    hash_value = hashlib.md5(namespace_str.encode()).hexdigest()
    return int(hash_value, 16) % NUM_SHARDS

class ShardedStore:
    def __init__(self, connection_strings: list[str]):
        self.stores = [
            PostgresStore.from_conn_string(conn_str)
            for conn_str in connection_strings
        ]

    def put(self, namespace: tuple, key: str, value: dict):
        shard_id = get_shard_id(namespace)
        self.stores[shard_id].put(namespace, key, value)

    def search(self, namespace: tuple, query: str):
        shard_id = get_shard_id(namespace)
        return self.stores[shard_id].search(namespace, query)
```

---

### Monitoring and Observability

**Key Metrics**:

1. **Cache Performance**:
   - Hit rate
   - Miss rate
   - Average latency
   - P95/P99 latency

2. **Cost Metrics**:
   - Cost per request
   - Total cost (LLM + cache)
   - Savings percentage

3. **Memory Metrics**:
   - Store size (total items)
   - Namespace distribution
   - Query latency

4. **System Health**:
   - Redis connection pool usage
   - Database connection pool usage
   - Error rates

**Implementation**:
```python
from dataclasses import dataclass
import time

@dataclass
class AgentMetrics:
    cache_hits: int = 0
    cache_misses: int = 0
    total_llm_cost: float = 0.0
    total_latency: float = 0.0
    error_count: int = 0

    def record_cache_hit(self, latency: float):
        self.cache_hits += 1
        self.total_latency += latency

    def record_cache_miss(self, cost: float, latency: float):
        self.cache_misses += 1
        self.total_llm_cost += cost
        self.total_latency += latency

    def record_error(self):
        self.error_count += 1

    def get_summary(self) -> dict:
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total_requests if total_requests > 0 else 0
        avg_latency = self.total_latency / total_requests if total_requests > 0 else 0

        return {
            "hit_rate": hit_rate,
            "avg_latency": avg_latency,
            "total_cost": self.total_llm_cost,
            "error_rate": self.error_count / total_requests if total_requests > 0 else 0
        }
```

---

## Mathematical Foundations

### Graph Theory

**StateGraph** is a directed graph `G = (V, E)`:
- `V` = set of nodes (computational functions)
- `E ⊆ V × V` = set of directed edges

**Properties**:
- **Connected**: All nodes reachable from START
- **Acyclic preference**: Avoid infinite loops (though cycles allowed for iterative workflows)
- **Type-preserving**: All paths through graph preserve state type

**Topological Ordering**: For acyclic graphs, nodes can be ordered such that for every edge `(u,v)`, `u` appears before `v` in the ordering.

---

### Set Theory (Jaccard Similarity)

**Definition**:
```
J(A, B) = |A ∩ B| / |A ∪ B|
```

**Properties**:
1. **Non-negativity**: `J(A,B) ≥ 0`
2. **Upper bound**: `J(A,B) ≤ 1`
3. **Identity**: `J(A,A) = 1`
4. **Symmetry**: `J(A,B) = J(B,A)`
5. **Triangle inequality**: Does NOT satisfy (not a true metric)

**Computational Complexity**:
- Time: `O(|A| + |B|)` with hash sets
- Space: `O(|A| + |B|)`

---

### Linear Algebra (Cosine Similarity)

**Definition** (for vectors A, B ∈ ℝⁿ):
```
cos(θ) = (A · B) / (||A||₂ × ||B||₂)
```

where:
- `A · B = Σᵢ aᵢbᵢ` (dot product)
- `||A||₂ = √(Σᵢ aᵢ²)` (Euclidean norm)

**Properties**:
1. **Range**: `[-1, 1]` (for text embeddings, typically `[0,1]`)
2. **Identity**: `cos(A,A) = 1`
3. **Symmetry**: `cos(A,B) = cos(B,A)`
4. **Orthogonality**: `cos(A,B) = 0` ⟺ A ⊥ B

**Computational Complexity**:
- Time: `O(n)` for n-dimensional vectors
- Space: `O(1)` (assuming vectors already in memory)

---

### Probability Theory

**Cache Hit Rate** as empirical probability:
```
P(hit) = lim_{n→∞} (hits / n)
```

**Binomial Distribution** for cache hits:
```
X ~ Binomial(n, p)
where:
  X = number of cache hits
  n = total requests
  p = hit rate probability
```

**Expected Cost**:
```
E[Cost] = n × [p × C_cache + (1-p) × C_llm]
```

---

## References & Further Reading

### Academic Papers

1. **Memory Systems**:
   - Tulving, E. (1972). "Episodic and Semantic Memory". *Organization of Memory*.
   - Squire, L. R. (2004). "Memory systems of the brain: A brief history and current perspective". *Neurobiology of Learning and Memory*.

2. **Caching Theory**:
   - Podlipnig, S., & Böszörmenyi, L. (2003). "A survey of web cache replacement strategies". *ACM Computing Surveys*.
   - Blankstein, A., et al. (2017). "Semantic caching with semantic hashing". *VLDB*.

3. **LLM Optimization**:
   - Bang, Y., et al. (2023). "Efficient Prompting via Caching and Retrieval". *arXiv:2307.06857*.
   - Chen, L., et al. (2023). "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance". *arXiv:2305.05176*.

### Technical Documentation

1. **LangGraph**:
   - [Official Documentation](https://langchain-ai.github.io/langgraph/)
   - [Checkpointers Guide](https://langchain-ai.github.io/langgraph/concepts/persistence/)
   - [Store Interface](https://langchain-ai.github.io/langgraph/concepts/memory/)

2. **Redis**:
   - [Redis Documentation](https://redis.io/docs/)
   - [Redis Cluster Specification](https://redis.io/docs/reference/cluster-spec/)
   - [Redis Persistence](https://redis.io/docs/manual/persistence/)

3. **LangChain**:
   - [LangChain Memory](https://python.langchain.com/docs/modules/memory/)
   - [Caching](https://python.langchain.com/docs/modules/model_io/llms/llm_caching/)

### Books

1. **Distributed Systems**:
   - Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly.

2. **AI/ML Systems**:
   - Ameisen, E. (2020). *Building Machine Learning Powered Applications*. O'Reilly.

3. **Cognitive Science**:
   - Anderson, J. R. (2015). *Cognitive Psychology and Its Implications*. Worth Publishers.

---

## Appendix: Cost Calculator

```python
class CostCalculator:
    """Production-ready cost calculator for LLM + Cache systems"""

    def __init__(self,
                 llm_cost_per_1k_input: float,
                 llm_cost_per_1k_output: float,
                 cache_cost_per_lookup: float = 0.0001,
                 redis_monthly_cost: float = 0):
        self.llm_input = llm_cost_per_1k_input
        self.llm_output = llm_cost_per_1k_output
        self.cache_lookup = cache_cost_per_lookup
        self.redis_monthly = redis_monthly_cost

    def calculate_llm_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for a single LLM call"""
        return (input_tokens / 1000) * self.llm_input + \
               (output_tokens / 1000) * self.llm_output

    def calculate_cache_cost(self, lookups: int) -> float:
        """Calculate cost for cache lookups"""
        return lookups * self.cache_lookup

    def project_monthly_cost(self,
                             requests_per_month: int,
                             hit_rate: float,
                             avg_input_tokens: int,
                             avg_output_tokens: int) -> dict:
        """Project monthly costs with caching"""
        cache_hits = requests_per_month * hit_rate
        cache_misses = requests_per_month * (1 - hit_rate)

        # Costs
        llm_cost = cache_misses * self.calculate_llm_cost(avg_input_tokens, avg_output_tokens)
        cache_cost = self.calculate_cache_cost(requests_per_month)
        total_with_cache = llm_cost + cache_cost + self.redis_monthly

        # Without cache (baseline)
        total_without_cache = requests_per_month * \
            self.calculate_llm_cost(avg_input_tokens, avg_output_tokens)

        savings = total_without_cache - total_with_cache
        roi = (savings / (cache_cost + self.redis_monthly)) if (cache_cost + self.redis_monthly) > 0 else 0

        return {
            "requests": requests_per_month,
            "hit_rate": hit_rate,
            "cache_hits": int(cache_hits),
            "cache_misses": int(cache_misses),
            "cost_with_cache": round(total_with_cache, 2),
            "cost_without_cache": round(total_without_cache, 2),
            "monthly_savings": round(savings, 2),
            "annual_savings": round(savings * 12, 2),
            "roi_percentage": round(roi * 100, 2)
        }


# Example usage
calculator = CostCalculator(
    llm_cost_per_1k_input=3.00,    # Claude Sonnet
    llm_cost_per_1k_output=15.00,
    cache_cost_per_lookup=0.0001,
    redis_monthly_cost=50
)

projection = calculator.project_monthly_cost(
    requests_per_month=1_000_000,
    hit_rate=0.60,
    avg_input_tokens=1500,
    avg_output_tokens=500
)

print(f"Monthly cost with cache: ${projection['cost_with_cache']:,.2f}")
print(f"Monthly cost without cache: ${projection['cost_without_cache']:,.2f}")
print(f"Monthly savings: ${projection['monthly_savings']:,.2f}")
print(f"Annual savings: ${projection['annual_savings']:,.2f}")
print(f"ROI: {projection['roi_percentage']}%")
```

---

**Document Version**: 1.0.0
**Last Updated**: January 2025
**Maintainer**: Ben Labaschin | Workhelix
