"""Tope de consultas por minuto (OWASP LLM10, consumo sin límite).

El Spark es compartido: sin tope, un bucle o una persona podrían acaparar el modelo y dejar a los demás
sin respuesta. Ventana deslizante de un minuto, en memoria: basta para un solo servidor.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable


def env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


class SlidingWindowLimiter:
    def __init__(self, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def over_limit(self, key: str, limit: int) -> bool:
        """Cuenta una petición de `key` y dice si pasa de `limit` en la ventana. `limit=0` no limita."""
        if limit <= 0:
            return False
        now = self._clock()
        with self._lock:
            if len(self._hits) > 5000:  # Olvida a quien ya no consulta
                for stale in [k for k, q in self._hits.items() if not q or now - q[-1] > self.window]:
                    del self._hits[stale]
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= limit:
                return True
            hits.append(now)
            return False
