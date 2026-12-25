"""Thread-safe sliding-window HTTP rate limiter for public API protection."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple


class SlidingWindowRateLimiter:
    """Limits requests per (scope, identity) within a sliding 60-second window."""

    def __init__(self, requests_per_minute: int = 120) -> None:
        self.limit = max(10, int(requests_per_minute))
        self.window_sec = 60.0
        self._lock = threading.Lock()
        self._buckets: Dict[Tuple[str, str], Deque[float]] = {}

    def check(self, scope: str, identity: str, cost: int = 1, custom_limit: Optional[int] = None) -> tuple[bool, int]:
        cap = max(1, int(custom_limit)) if custom_limit is not None else self.limit
        now = time.monotonic()
        cutoff = now - self.window_sec
        key = (scope, identity or "anon")
        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) + cost > cap:
                retry_after = max(1, int(round((dq[0] + self.window_sec) - now))) if dq else 60
                return False, retry_after
            for _ in range(cost):
                dq.append(now)
            return True, 0
