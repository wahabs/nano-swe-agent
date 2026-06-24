"""Model implementations for build-your-own-agent."""

import threading


class GlobalModelStats:
    """Global model statistics tracker."""

    def __init__(self):
        self._cost = 0.0
        self._n_calls = 0
        self._lock = threading.Lock()

    def add(self, cost: float) -> None:
        """Add a model call with its cost."""
        with self._lock:
            self._cost += cost
            self._n_calls += 1

    @property
    def cost(self) -> float:
        return self._cost

    @property
    def n_calls(self) -> int:
        return self._n_calls


GLOBAL_MODEL_STATS = GlobalModelStats()
