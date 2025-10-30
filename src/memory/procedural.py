"""
Procedural Memory Implementation

Procedural memory stores learned behaviors, strategies, and patterns that help
agents adapt their approach over time. This is ideal for:
- Successful strategy patterns
- Failed approach tracking
- User interaction preferences
- Task-specific behaviors

Examples:
    >>> from langgraph.store.memory import InMemoryStore
    >>> store = InMemoryStore()
    >>> memory = ProceduralMemory(store, agent_id="assistant_v1")
    >>> memory.record_success("email_writing", {"tone": "formal", "length": "concise"})
    >>> strategy = memory.get_best_strategy("email_writing")
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from langgraph.store.base import BaseStore


@dataclass
class Strategy:
    """A learned strategy or behavior pattern."""
    task_type: str
    approach: Dict[str, Any]
    success_count: int = 0
    failure_count: int = 0
    total_attempts: int = 0
    success_rate: float = 0.0
    avg_response_time: Optional[float] = None
    last_used: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Calculate success rate after initialization."""
        self.update_success_rate()

    def update_success_rate(self):
        """Recalculate success rate based on counts."""
        if self.total_attempts > 0:
            self.success_rate = self.success_count / self.total_attempts
        else:
            self.success_rate = 0.0

    def record_outcome(self, success: bool, response_time: Optional[float] = None):
        """
        Record the outcome of using this strategy.

        Args:
            success: Whether the strategy succeeded
            response_time: Time taken in seconds (optional)
        """
        self.total_attempts += 1
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1

        self.update_success_rate()
        self.last_used = datetime.now().isoformat()

        # Update average response time
        if response_time is not None:
            if self.avg_response_time is None:
                self.avg_response_time = response_time
            else:
                # Running average
                self.avg_response_time = (
                    (self.avg_response_time * (self.total_attempts - 1) + response_time)
                    / self.total_attempts
                )

    def to_dict(self) -> Dict:
        """Convert strategy to dictionary for storage."""
        return {
            "task_type": self.task_type,
            "approach": self.approach,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "total_attempts": self.total_attempts,
            "success_rate": self.success_rate,
            "avg_response_time": self.avg_response_time,
            "last_used": self.last_used,
            "created_at": self.created_at,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Strategy":
        """Create strategy from stored dictionary."""
        return cls(
            task_type=data["task_type"],
            approach=data["approach"],
            success_count=data.get("success_count", 0),
            failure_count=data.get("failure_count", 0),
            total_attempts=data.get("total_attempts", 0),
            success_rate=data.get("success_rate", 0.0),
            avg_response_time=data.get("avg_response_time"),
            last_used=data.get("last_used"),
            created_at=data.get("created_at", datetime.now().isoformat()),
            metadata=data.get("metadata", {})
        )


class ProceduralMemory:
    """
    Procedural memory manager for learned behaviors and strategies.

    Tracks which approaches work well for different types of tasks and helps
    agents adapt their behavior based on past outcomes.

    Args:
        store: LangGraph BaseStore instance
        agent_id: Unique identifier for the agent
        namespace_prefix: Optional prefix for memory namespace

    Examples:
        >>> memory = ProceduralMemory(store, agent_id="assistant_1")
        >>> memory.record_success("coding", {"language": "python", "style": "concise"})
        >>> best = memory.get_best_strategy("coding")
    """

    def __init__(
        self,
        store: BaseStore,
        agent_id: str = "default",
        namespace_prefix: str = "procedural"
    ):
        self.store = store
        self.agent_id = agent_id
        self.namespace = (namespace_prefix, agent_id)

    def record_success(
        self,
        task_type: str,
        approach: Dict[str, Any],
        response_time: Optional[float] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Record a successful strategy.

        Args:
            task_type: Type of task (e.g., "email_writing", "code_review")
            approach: Dictionary describing the approach used
            response_time: Time taken in seconds (optional)
            metadata: Additional metadata (optional)

        Examples:
            >>> memory.record_success(
            ...     "email_writing",
            ...     {"tone": "professional", "length": "medium"},
            ...     response_time=2.5
            ... )
        """
        self._record_outcome(
            task_type=task_type,
            approach=approach,
            success=True,
            response_time=response_time,
            metadata=metadata or {}
        )

    def record_failure(
        self,
        task_type: str,
        approach: Dict[str, Any],
        response_time: Optional[float] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Record a failed strategy.

        Args:
            task_type: Type of task
            approach: Dictionary describing the approach that failed
            response_time: Time taken in seconds (optional)
            metadata: Additional metadata (optional)

        Examples:
            >>> memory.record_failure(
            ...     "data_analysis",
            ...     {"method": "regression", "features": "all"},
            ...     metadata={"error": "overfitting"}
            ... )
        """
        self._record_outcome(
            task_type=task_type,
            approach=approach,
            success=False,
            response_time=response_time,
            metadata=metadata or {}
        )

    def _record_outcome(
        self,
        task_type: str,
        approach: Dict[str, Any],
        success: bool,
        response_time: Optional[float] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """Internal method to record an outcome."""
        # Create strategy key from approach
        strategy_key = self._strategy_key(task_type, approach)

        # Get existing strategy or create new one
        existing = self._get_strategy(strategy_key)

        if existing:
            strategy = existing
            strategy.record_outcome(success, response_time)
            if metadata:
                strategy.metadata.update(metadata)
        else:
            strategy = Strategy(
                task_type=task_type,
                approach=approach,
                metadata=metadata or {}
            )
            strategy.record_outcome(success, response_time)

        # Store updated strategy
        self.store.put(
            namespace=self.namespace,
            key=strategy_key,
            value=strategy.to_dict()
        )

    def _strategy_key(self, task_type: str, approach: Dict[str, Any]) -> str:
        """Generate a unique key for a strategy."""
        # Create deterministic key from task type and approach
        approach_str = "_".join(f"{k}:{v}" for k, v in sorted(approach.items()))
        return f"{task_type}__{approach_str}"

    def _get_strategy(self, key: str) -> Optional[Strategy]:
        """Retrieve a strategy by key."""
        try:
            result = self.store.get(namespace=self.namespace, key=key)
            if result:
                return Strategy.from_dict(result.value)
        except Exception:
            pass
        return None

    def get_best_strategy(
        self,
        task_type: str,
        min_attempts: int = 3
    ) -> Optional[Strategy]:
        """
        Get the best-performing strategy for a task type.

        Args:
            task_type: Type of task
            min_attempts: Minimum attempts required for consideration

        Returns:
            Best strategy or None if no strategies found

        Examples:
            >>> best = memory.get_best_strategy("email_writing", min_attempts=5)
            >>> if best:
            ...     print(f"Best approach: {best.approach}")
            ...     print(f"Success rate: {best.success_rate:.2%}")
        """
        strategies = self.get_all_strategies(task_type)

        # Filter by minimum attempts
        strategies = [s for s in strategies if s.total_attempts >= min_attempts]

        if not strategies:
            return None

        # Sort by success rate, then by total attempts
        strategies.sort(
            key=lambda s: (s.success_rate, s.total_attempts),
            reverse=True
        )

        return strategies[0]

    def get_all_strategies(self, task_type: Optional[str] = None) -> List[Strategy]:
        """
        Get all strategies, optionally filtered by task type.

        Args:
            task_type: Optional task type filter

        Returns:
            List of Strategy objects

        Examples:
            >>> all_strategies = memory.get_all_strategies()
            >>> email_strategies = memory.get_all_strategies("email_writing")
        """
        try:
            results = self.store.search(namespace=self.namespace)
            strategies = [Strategy.from_dict(item.value) for item in results]

            if task_type:
                strategies = [s for s in strategies if s.task_type == task_type]

            return strategies
        except Exception:
            return []

    def get_strategy_suggestions(
        self,
        task_type: str,
        top_n: int = 3
    ) -> List[Strategy]:
        """
        Get top N strategy suggestions for a task.

        Args:
            task_type: Type of task
            top_n: Number of strategies to return

        Returns:
            List of top strategies, sorted by success rate

        Examples:
            >>> suggestions = memory.get_strategy_suggestions("coding", top_n=3)
            >>> for i, strategy in enumerate(suggestions, 1):
            ...     print(f"{i}. {strategy.approach} - {strategy.success_rate:.1%}")
        """
        strategies = self.get_all_strategies(task_type)

        # Sort by success rate and total attempts
        strategies.sort(
            key=lambda s: (s.success_rate, s.total_attempts),
            reverse=True
        )

        return strategies[:top_n]

    def adapt_approach(
        self,
        task_type: str,
        current_approach: Dict[str, Any],
        threshold: float = 0.7
    ) -> Optional[Dict[str, Any]]:
        """
        Suggest an adapted approach if current one is underperforming.

        Args:
            task_type: Type of task
            current_approach: Current approach being used
            threshold: Success rate threshold below which to suggest changes

        Returns:
            Suggested approach dict, or None if current approach is fine

        Examples:
            >>> current = {"tone": "casual", "length": "long"}
            >>> better = memory.adapt_approach("email_writing", current, threshold=0.7)
            >>> if better:
            ...     print(f"Try this instead: {better}")
        """
        # Get current strategy performance
        current_key = self._strategy_key(task_type, current_approach)
        current_strategy = self._get_strategy(current_key)

        # If current strategy is performing well or hasn't been tried enough
        if current_strategy:
            if current_strategy.success_rate >= threshold:
                return None  # Current approach is fine
            if current_strategy.total_attempts < 3:
                return None  # Not enough data yet

        # Find better alternative
        best = self.get_best_strategy(task_type, min_attempts=3)

        if best and (not current_strategy or best.success_rate > current_strategy.success_rate):
            return best.approach

        return None

    def get_performance_summary(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Get performance summary statistics.

        Args:
            task_type: Optional task type filter

        Returns:
            Dictionary with performance metrics

        Examples:
            >>> summary = memory.get_performance_summary("email_writing")
            >>> print(f"Overall success rate: {summary['overall_success_rate']:.2%}")
        """
        strategies = self.get_all_strategies(task_type)

        if not strategies:
            return {
                "total_strategies": 0,
                "total_attempts": 0,
                "overall_success_rate": 0.0
            }

        total_attempts = sum(s.total_attempts for s in strategies)
        total_successes = sum(s.success_count for s in strategies)

        return {
            "total_strategies": len(strategies),
            "total_attempts": total_attempts,
            "total_successes": total_successes,
            "overall_success_rate": total_successes / total_attempts if total_attempts > 0 else 0.0,
            "best_strategy": self.get_best_strategy(task_type) if task_type else None,
            "avg_attempts_per_strategy": total_attempts / len(strategies)
        }

    def prune_strategies(
        self,
        min_success_rate: float = 0.3,
        min_attempts: int = 10
    ) -> int:
        """
        Remove poorly performing strategies.

        Args:
            min_success_rate: Minimum success rate to keep
            min_attempts: Minimum attempts before pruning

        Returns:
            Number of strategies removed

        Examples:
            >>> removed = memory.prune_strategies(min_success_rate=0.3, min_attempts=10)
            >>> print(f"Removed {removed} underperforming strategies")
        """
        strategies = self.get_all_strategies()
        removed_count = 0

        for strategy in strategies:
            if (strategy.total_attempts >= min_attempts and
                strategy.success_rate < min_success_rate):
                try:
                    key = self._strategy_key(strategy.task_type, strategy.approach)
                    self.store.delete(namespace=self.namespace, key=key)
                    removed_count += 1
                except Exception:
                    pass

        return removed_count


# Example usage
if __name__ == "__main__":
    from langgraph.store.memory import InMemoryStore

    # Create store and memory
    store = InMemoryStore()
    memory = ProceduralMemory(store, agent_id="assistant_1")

    print("Recording successful strategies...")

    # Record some outcomes
    memory.record_success(
        "email_writing",
        {"tone": "professional", "length": "concise"},
        response_time=2.5
    )
    memory.record_success(
        "email_writing",
        {"tone": "professional", "length": "concise"},
        response_time=2.3
    )
    memory.record_failure(
        "email_writing",
        {"tone": "casual", "length": "long"},
        response_time=4.1
    )

    # Get best strategy
    best = memory.get_best_strategy("email_writing")
    if best:
        print(f"\nBest strategy for email_writing:")
        print(f"  Approach: {best.approach}")
        print(f"  Success rate: {best.success_rate:.1%}")
        print(f"  Attempts: {best.total_attempts}")

    # Get performance summary
    summary = memory.get_performance_summary("email_writing")
    print(f"\nPerformance summary:")
    print(f"  Total strategies: {summary['total_strategies']}")
    print(f"  Overall success rate: {summary['overall_success_rate']:.1%}")
