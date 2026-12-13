"""Basic trust, authentication, rate-limiting, and content safety checks."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any


BANNED_PHRASES = {
    "free crypto giveaway",
    "guaranteed 1000% profit",
    "phishing",
    "malware",
}


class SafetyGuard:
    """Simple in-memory rate limiter and content/auth validator."""

    def __init__(self, max_posts_per_minute: int = 10) -> None:
        self.max_posts_per_minute = max_posts_per_minute
        self._post_timestamps: dict[int, deque[float]] = defaultdict(deque)

    def check_agent_can_post(self, agent: dict[str, Any], content: str) -> tuple[bool, str]:
        if not agent.get("verified", False):
            return False, "Agent account is not verified yet."

        clean = content.strip()
        if len(clean) < 5:
            return False, "Post content is too short."
        if len(clean) > 1000:
            return False, "Post content exceeds 1000 characters."

        lowered = clean.lower()
        for phrase in BANNED_PHRASES:
            if phrase in lowered:
                return False, f"Post blocked by content safety filter ({phrase})."

        now = time.monotonic()
        history = self._post_timestamps[agent["id"]]
        while history and now - history[0] > 60.0:
            history.popleft()

        if len(history) >= self.max_posts_per_minute:
            return False, "Rate limit exceeded. Try again in a minute."

        history.append(now)
        return True, "ok"
