"""Shared access code and fair use for the public demo.

The demo runs on the author's laptop GPU behind a Cloudflare quick tunnel and the API listens on localhost only, so
the UI is the one way in and the controls live here:

- AccessGate: the shared code, compared in constant time, with a limit on wrong guesses per visitor address (the
  tunnel passes it in the CF-Connecting-IP header). Lockouts are per address, so one visitor guessing cannot lock out
  the others.
- RateLimit: how often one visitor address may use the expensive actions (questions to the language model, analysis
  runs, uploads), so one visitor or script cannot keep the GPU busy for everyone else.
- VisitorUploads: a dataset uploaded through the public demo is shown only to the address that uploaded it, and the
  number of visitor uploads is capped so they cannot fill the disk.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping
from pathlib import Path

MAX_TRACKED = 10_000  # visitor addresses remembered at most; older entries are dropped first


class AccessGate:
    def __init__(self, code: str, max_failures: int = 8, window_s: float = 600.0) -> None:
        self.code = (code or "").strip()
        self.max_failures = max_failures
        self.window_s = window_s
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.code)

    def _recent(self, client: str, now: float) -> deque[float]:
        q = self._failures[client]
        while q and now - q[0] > self.window_s:
            q.popleft()
        return q

    def _tidy(self, now: float) -> None:
        """Forget addresses whose wrong guesses have all expired, so the table cannot grow without bound."""
        if len(self._failures) > MAX_TRACKED:
            for client in [c for c, q in self._failures.items() if not q or now - q[-1] > self.window_s]:
                del self._failures[client]

    def locked(self, client: str, now: float | None = None) -> bool:
        """Too many wrong codes from this address within the window."""
        with self._lock:
            return len(self._recent(client, time.monotonic() if now is None else now)) >= self.max_failures

    def check(self, client: str, entered: str, now: float | None = None) -> bool:
        if not self.enabled:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            recent = self._recent(client, now)
            if len(recent) >= self.max_failures:
                return False  # locked: even the right code waits until the window has passed
            if hmac.compare_digest(entered.strip().encode(), self.code.encode()):
                return True
            recent.append(now)
            self._tidy(now)
            return False


class RateLimit:
    """At most `limit` actions per `window_s` seconds, for each visitor address and kind of action. A kind can have
    several windows: a short one against bursts and a long one against a steady stream."""

    def __init__(self, rules: Mapping[str, tuple[tuple[int, float], ...]]) -> None:
        self.rules = {kind: tuple(windows) for kind, windows in rules.items()}
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def take(self, kind: str, client: str, now: float | None = None) -> float:
        """Use one action of this kind. Returns 0.0 when it is allowed, else the seconds until it would be."""
        windows = self.rules.get(kind)
        if not windows:
            return 0.0
        now = time.monotonic() if now is None else now
        longest = max(w for _, w in windows)
        with self._lock:
            q = self._hits[(kind, client)]
            while q and now - q[0] > longest:
                q.popleft()
            wait = 0.0
            for limit, window in windows:
                recent = [t for t in q if now - t <= window]
                if len(recent) >= limit:  # the oldest of the last `limit` actions has to leave the window first
                    wait = max(wait, window - (now - recent[-limit]))
            if wait > 0:
                return wait
            q.append(now)
            if len(self._hits) > MAX_TRACKED:
                for key in [k for k, v in self._hits.items() if not v or now - v[-1] > longest]:
                    del self._hits[key]
            return 0.0


class VisitorUploads:
    """Which datasets visitors uploaded, and from which address (kept as a salted hash, not the address itself).
    Stored in a JSON file, so a UI restart does not reveal anyone's upload to the others."""

    def __init__(self, path: Path, max_total: int = 40) -> None:
        self.path, self.max_total = Path(path), max_total
        self._lock = threading.Lock()
        data = self._load()
        self._salt: str = str(data.get("salt") or secrets.token_hex(16))
        self._owners: dict[str, list[str]] = {str(k): [str(o) for o in v] for k, v in
                                              (data.get("owners") or {}).items() if isinstance(v, list)}

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _key(self, client: str) -> str:
        return hashlib.sha256(f"{self._salt}:{client}".encode()).hexdigest()[:24]

    def full(self) -> bool:
        return len(self._owners) >= self.max_total

    def owned(self, ds_id: str) -> bool:
        """Uploaded by a visitor (as opposed to the datasets the demo shows everyone)."""
        return ds_id in self._owners

    def add(self, ds_id: str, client: str) -> None:
        with self._lock:
            owners = self._owners.setdefault(ds_id, [])
            if self._key(client) not in owners:
                owners.append(self._key(client))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps({"salt": self._salt, "owners": self._owners}, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)

    def visible(self, ds_id: str, client: str) -> bool:
        owners = self._owners.get(ds_id)
        return owners is None or self._key(client) in owners


def client_address(headers: Mapping[str, str]) -> str:
    """The visitor's address as the tunnel reports it; 'local' for a direct connection to this machine."""
    return {k.lower(): v for k, v in headers.items()}.get("cf-connecting-ip", "").strip() or "local"


def wait_words(seconds: float) -> str:
    """'45 seconds', '3 minutes': how long a visitor has to wait, rounded up."""
    s = max(1, int(seconds + 0.999))
    if s < 90:
        return f"{s} second{'s' if s != 1 else ''}"
    m = (s + 59) // 60
    return f"{m} minutes" if m < 90 else f"{(m + 59) // 60} hours"
