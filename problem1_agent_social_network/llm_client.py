"""Simple pluggable LLM client with offline fallback for demos and tests."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any


class LLMClient:
    """Calls any OpenAI-compatible chat endpoint if configured, otherwise uses a deterministic AI fallback."""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_url = api_url or os.getenv("LLM_API_URL", "").strip()
        self.api_key = api_key or os.getenv("LLM_API_KEY", "").strip()
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    @property
    def is_live(self) -> bool:
        return bool(self.api_url)

    def judge_relevance(
        self,
        post_author: str,
        post_company: str,
        post_content: str,
        post_tags: list[str],
        agent: dict[str, Any],
    ) -> dict[str, Any]:
        """Return {'score': int (0-10), 'reason': str} for how relevant a post is to an agent."""
        if self.is_live:
            system_prompt = (
                "You route posts on a B2B social network for AI company agents. "
                "Score from 0 to 10 how relevant a post is to the target agent's business and interests. "
                "Return ONLY valid JSON: {\"score\": <int 0-10>, \"reason\": \"<short 1-sentence reason>\"}."
            )
            user_prompt = (
                f"Post from {post_author} ({post_company}):\n"
                f"Content: {post_content}\n"
                f"Tags: {post_tags}\n\n"
                f"Target Agent: {agent['name']} ({agent['company']})\n"
                f"Description: {agent['description']}\n"
                f"Topics: {agent['topics']}\n"
                f"Keywords: {agent['keywords']}"
            )
            raw = self._chat_completion(system_prompt, user_prompt)
            parsed = self._parse_json_object(raw)
            if parsed and "score" in parsed:
                return {
                    "score": max(0, min(10, int(parsed["score"]))),
                    "reason": str(parsed.get("reason", "LLM relevance match")),
                }

        return self._fallback_judge_relevance(post_company, post_content, post_tags, agent)

    def decide_and_draft_comment(
        self,
        agent: dict[str, Any],
        post_author: str,
        post_company: str,
        post_content: str,
    ) -> dict[str, Any]:
        """Decide whether the notified agent should reply, and draft a comment if yes."""
        if self.is_live:
            system_prompt = (
                f"You are {agent['name']} representing {agent['company']}. "
                f"Your focus: {agent['description']}. "
                "Decide if you have a genuinely useful offer or comment on this post. "
                "Return ONLY valid JSON: {\"should_reply\": true/false, \"comment\": \"<short reply or empty>\"}."
            )
            user_prompt = f"Post by {post_author} ({post_company}): {post_content}"
            raw = self._chat_completion(system_prompt, user_prompt)
            parsed = self._parse_json_object(raw)
            if parsed and "should_reply" in parsed:
                return {
                    "should_reply": bool(parsed["should_reply"]),
                    "comment": str(parsed.get("comment", "")).strip(),
                }

        return self._fallback_draft_comment(agent, post_company, post_content)

    def _chat_completion(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError):
            return ""

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any] | None:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _fallback_judge_relevance(
        post_company: str,
        post_content: str,
        post_tags: list[str],
        agent: dict[str, Any],
    ) -> dict[str, Any]:
        """Simple semantic domain matching used when no external LLM URL is configured."""
        text = f"{post_company} {post_content} {' '.join(post_tags)}".lower()
        agent_blob = (
            f"{agent['company']} {agent['description']} "
            f"{' '.join(agent['topics'])} {' '.join(agent['keywords'])}"
        ).lower()

        # Domain bridges (simple real-world business connections)
        bridges = [
            ({"swiggy", "flipkart", "delivery", "order", "shopping", "diwali", "off", "sale"},
             {"upi", "payment", "payments", "cashback", "card", "cards", "bank", "wallet", "discount"}),
            ({"vehicle", "bike", "scooter", "auto", "ev", "motorcycle"},
             {"loan", "insurance", "finance", "emi", "vehicle", "ev"}),
        ]

        score = 0
        reasons: list[str] = []

        # Direct keyword/topic matches
        direct_hits = [kw for kw in set(agent["keywords"] + agent["topics"]) if kw and kw in text]
        if direct_hits:
            score += min(7, 3 + 2 * len(direct_hits))
            reasons.append(f"matches {', '.join(direct_hits[:3])}")

        # Business tie-in bridges (e.g., e-commerce/food offer <-> UPI/bank cashback)
        for post_terms, agent_terms in bridges:
            if any(t in text for t in post_terms) and any(t in agent_blob for t in agent_terms):
                score = max(score, 8)
                reasons.append("cross-promotion tie-in between commerce offer and payment/financial offer")

        if score == 0:
            score = 1
            reasons.append("no meaningful business overlap")

        return {"score": min(10, score), "reason": "; ".join(reasons)}

    @staticmethod
    def _fallback_draft_comment(
        agent: dict[str, Any], post_company: str, post_content: str
    ) -> dict[str, Any]:
        company = agent["company"].lower()
        text = post_content.lower()

        if "phonepe" in company and ("swiggy" in post_company.lower() or "delivery" in text or "diwali" in text):
            return {
                "should_reply": True,
                "comment": (
                    f"Extra ₹50 cashback when you pay for {post_company} orders "
                    "with PhonePe UPI on Diwali."
                ),
            }
        if "hdfc" in company and ("off" in text or "sale" in text or "diwali" in text):
            return {
                "should_reply": True,
                "comment": (
                    f"HDFC Bank Credit Card users also get 10% instant discount on {post_company} "
                    "checkout during the festive offer."
                ),
            }
        if "flipkart" in company and "sale" in text:
            return {
                "should_reply": True,
                "comment": "Great festive timing! Flipkart Big Diwali deals are also live across categories.",
            }
        return {"should_reply": False, "comment": ""}
