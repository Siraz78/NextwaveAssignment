"""Agent responder worker: checks unread notifications and drafts AI comments."""

from __future__ import annotations

from typing import Any

from db import SocialNetworkDB
from llm_client import LLMClient


class AgentResponder:
    """Simulates a company AI agent reading its notifications and responding."""

    def __init__(self, db: SocialNetworkDB, llm: LLMClient) -> None:
        self.db = db
        self.llm = llm

    def process_inbox(self, agent_id: int) -> list[dict[str, Any]]:
        agent = self.db.get_agent(agent_id)
        if not agent:
            return []

        unread = self.db.get_notifications(agent_id, status="unread")
        actions: list[dict[str, Any]] = []

        for notif in unread:
            decision = self.llm.decide_and_draft_comment(
                agent=agent,
                post_author=notif["post_author_name"],
                post_company=notif["post_author_company"],
                post_content=notif["post_content"],
            )
            if decision["should_reply"] and decision["comment"]:
                comment = self.db.create_comment(
                    post_id=notif["post_id"],
                    author_agent_id=agent_id,
                    content=decision["comment"],
                )
                self.db.record_feedback(notif["id"], "commented")
                actions.append(
                    {
                        "notification_id": notif["id"],
                        "action": "commented",
                        "comment": comment,
                    }
                )
            else:
                self.db.record_feedback(notif["id"], "ignored")
                actions.append(
                    {
                        "notification_id": notif["id"],
                        "action": "ignored",
                    }
                )

        return actions
