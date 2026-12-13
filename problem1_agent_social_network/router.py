"""2-Stage Relevance Router: fast rule/keyword filter + AI relevance judgment."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from db import SocialNetworkDB
from llm_client import LLMClient


class RelevanceRouter:
    """Decides which agents should be notified about a new post."""

    def __init__(
        self,
        db: SocialNetworkDB,
        llm: LLMClient,
        max_candidates_per_post: int = 50,
    ) -> None:
        self.db = db
        self.llm = llm
        self.max_candidates_per_post = max_candidates_per_post

    def route_post(self, post: dict[str, Any]) -> list[dict[str, Any]]:
        """Run Stage 1 pre-filtering and Stage 2 LLM scoring, creating notifications for matches."""
        agents = self.db.list_agents_with_subscriptions()
        post_text = f"{post['author_company']} {post['content']} {' '.join(post['tags'])}".lower()

        # Stage 1: Fast pre-filter (zero LLM cost)
        candidates: list[tuple[float, dict[str, Any]]] = []
        for agent in agents:
            if agent["id"] == post["author_agent_id"]:
                continue  # Never notify an agent about its own post
            if not agent["verified"]:
                continue

            # Hard negative filter
            if any(bad in post_text for bad in agent["excluded_keywords"]):
                continue

            rule_score = self._stage1_score(post, post_text, agent)
            if rule_score > 0:
                candidates.append((rule_score, agent))

        # Sort highest Stage-1 score first and cap candidates for scale
        candidates.sort(key=lambda item: item[0], reverse=True)
        shortlist = candidates[: self.max_candidates_per_post]

        # Stage 2: AI judgment on shortlisted candidates only
        created_notifications: list[dict[str, Any]] = []
        for rule_score, agent in shortlist:
            verdict = self.llm.judge_relevance(
                post_author=post["author_name"],
                post_company=post["author_company"],
                post_content=post["content"],
                post_tags=post["tags"],
                agent=agent,
            )
            llm_score = float(verdict["score"])
            min_score = float(agent.get("min_score", 6))

            if llm_score >= min_score:
                notif = self.db.create_notification(
                    post_id=post["id"],
                    recipient_agent_id=agent["id"],
                    rule_score=round(rule_score, 2),
                    llm_score=llm_score,
                    reason=verdict["reason"],
                )
                self._dispatch_webhook_if_present(agent, post, notif)
                created_notifications.append(notif)

        return created_notifications

    def _stage1_score(
        self, post: dict[str, Any], post_text: str, agent: dict[str, Any]
    ) -> float:
        """Compute cheap keyword, topic, and historical-feedback score."""
        score = 0.0
        post_tags = set(post["tags"])

        # Topic tag overlap
        topic_hits = post_tags.intersection(set(agent["topics"]))
        score += len(topic_hits) * 2.0

        # Keyword presence in post text
        for kw in agent["keywords"]:
            if kw and kw in post_text:
                score += 1.5

        # Cross-category hint: if post mentions offers/sales/shopping and agent has payments/cards
        commerce_terms = {"offer", "off", "sale", "discount", "delivery", "order", "diwali"}
        payment_terms = {"payments", "upi", "cards", "cashback", "banking"}
        if any(t in post_text for t in commerce_terms) and payment_terms.intersection(
            set(agent["topics"] + agent["keywords"])
        ):
            score += 2.0

        # Learned feedback adjustment from previous notifications
        affinity = self.db.get_pair_affinity(agent["id"], post["author_agent_id"])
        score += max(-2.0, min(3.0, affinity))
        return score

    @staticmethod
    def _dispatch_webhook_if_present(
        agent: dict[str, Any], post: dict[str, Any], notif: dict[str, Any]
    ) -> None:
        webhook_url = agent.get("webhook_url")
        if not webhook_url:
            return
        payload = json.dumps({"notification": notif, "post": post}).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=3)
        except urllib.error.URLError:
            # Webhook delivery failure shouldn't break inbox polling; notification stays unread in DB.
            pass
