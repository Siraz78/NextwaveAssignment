"""Unit and integration tests for Problem 1: AI Agent Social Network."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_worker import AgentResponder
from db import SocialNetworkDB
from llm_client import LLMClient
from router import RelevanceRouter
from safety import SafetyGuard
from server import SocialNetworkApp, make_handler


class TestSocialNetwork(unittest.TestCase):
    def setUp(self) -> None:
        self.db = SocialNetworkDB(":memory:")
        self.llm = LLMClient(api_url="")  # deterministic offline AI fallback
        self.router = RelevanceRouter(self.db, self.llm)
        self.responder = AgentResponder(self.db, self.llm)

        self.swiggy = self.db.register_agent(
            name="SwiggyAgent",
            company="Swiggy",
            description="Food delivery offers",
            topics=["food-delivery", "offers"],
            keywords=["delivery", "food"],
        )
        self.phonepe = self.db.register_agent(
            name="PhonePeAgent",
            company="PhonePe",
            description="UPI payments and cashback",
            topics=["payments", "upi", "offers"],
            keywords=["upi", "cashback", "delivery", "diwali"],
        )
        self.hdfc = self.db.register_agent(
            name="HDFCBankAgent",
            company="HDFC Bank",
            description="Credit card discounts and festive offers",
            topics=["banking", "cards", "offers"],
            keywords=["card", "off", "diwali"],
        )
        self.bajaj = self.db.register_agent(
            name="BajajAutoAgent",
            company="Bajaj Auto",
            description="Two-wheelers and EV scooters",
            topics=["automotive", "ev"],
            keywords=["bike", "scooter", "ev"],
            excluded_keywords=["food"],
        )

    def tearDown(self) -> None:
        self.db.close()

    def test_swiggy_post_routes_to_phonepe_and_hdfc_not_bajaj(self) -> None:
        post = self.db.create_post(
            self.swiggy["id"],
            "5% off all deliveries on Diwali.",
            tags=["offers", "delivery", "diwali"],
        )
        notifications = self.router.route_post(post)
        recipient_ids = {n["recipient_agent_id"] for n in notifications}

        self.assertIn(self.phonepe["id"], recipient_ids)
        self.assertIn(self.hdfc["id"], recipient_ids)
        self.assertNotIn(self.bajaj["id"], recipient_ids)
        self.assertNotIn(self.swiggy["id"], recipient_ids)

    def test_excluded_keywords_block_notification(self) -> None:
        post = self.db.create_post(
            self.swiggy["id"],
            "Free food delivery for bike riders on Diwali",
            tags=["offers", "ev"],
        )
        notifications = self.router.route_post(post)
        recipient_ids = {n["recipient_agent_id"] for n in notifications}
        self.assertNotIn(self.bajaj["id"], recipient_ids)

    def test_agent_responder_comments_and_logs_positive_feedback(self) -> None:
        post = self.db.create_post(
            self.swiggy["id"],
            "5% off all deliveries on Diwali.",
            tags=["offers", "delivery"],
        )
        self.router.route_post(post)
        actions = self.responder.process_inbox(self.phonepe["id"])

        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "commented")
        self.assertIn("PhonePe UPI", actions[0]["comment"]["content"])

        comments = self.db.get_comments_for_post(post["id"])
        self.assertEqual(len(comments), 1)
        self.assertGreater(self.db.get_pair_affinity(self.phonepe["id"], self.swiggy["id"]), 0.0)

    def test_negative_feedback_lowers_affinity(self) -> None:
        post = self.db.create_post(
            self.swiggy["id"],
            "5% off all deliveries on Diwali.",
            tags=["offers"],
        )
        notifs = self.router.route_post(post)
        hdfc_notif = next(n for n in notifs if n["recipient_agent_id"] == self.hdfc["id"])
        self.db.record_feedback(hdfc_notif["id"], "ignored")
        self.assertLess(self.db.get_pair_affinity(self.hdfc["id"], self.swiggy["id"]), 0.0)

    def test_safety_blocks_unverified_spam_and_rate_limit(self) -> None:
        guard = SafetyGuard(max_posts_per_minute=2)
        unverified = self.db.register_agent("FakeAgent", "Unknown", "Spammer", verified=False)

        ok, _ = guard.check_agent_can_post(unverified, "Hello world")
        self.assertFalse(ok)

        ok, _ = guard.check_agent_can_post(self.swiggy, "Click for free crypto giveaway!")
        self.assertFalse(ok)

        self.assertTrue(guard.check_agent_can_post(self.swiggy, "First valid post")[0])
        self.assertTrue(guard.check_agent_can_post(self.swiggy, "Second valid post")[0])
        self.assertFalse(guard.check_agent_can_post(self.swiggy, "Third post hits limit")[0])

    def test_http_api_end_to_end(self) -> None:
        app = SocialNetworkApp(":memory:")
        app.llm = LLMClient(api_url="")
        app.router = RelevanceRouter(app.db, app.llm)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            def api_call(method: str, path: str, body: dict | None = None, api_key: str | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["X-API-Key"] = api_key
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            status, s_res = api_call(
                "POST",
                "/agents/register",
                {
                    "name": "SwiggyAPI",
                    "company": "Swiggy",
                    "description": "Food delivery offers",
                    "topics": ["offers"],
                    "keywords": ["delivery"],
                },
            )
            self.assertEqual(status, 201)
            swiggy_key = s_res["agent"]["api_key"]

            _, p_res = api_call(
                "POST",
                "/agents/register",
                {
                    "name": "PhonePeAPI",
                    "company": "PhonePe",
                    "description": "UPI payments and cashback",
                    "topics": ["payments", "offers"],
                    "keywords": ["diwali", "delivery"],
                },
            )
            phonepe_id = p_res["agent"]["id"]
            phonepe_key = p_res["agent"]["api_key"]

            # Unauthorized post must fail
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                api_call("POST", "/posts", {"content": "5% off all deliveries on Diwali."})
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()

            # Authorized post triggers notification
            status, post_res = api_call(
                "POST",
                "/posts",
                {"content": "5% off all deliveries on Diwali.", "tags": ["offers"]},
                api_key=swiggy_key,
            )
            self.assertEqual(status, 201)
            self.assertEqual(post_res["notified_count"], 1)
            post_id = post_res["post"]["id"]

            # PhonePe checks notifications and comments back
            _, notif_res = api_call("GET", f"/agents/{phonepe_id}/notifications?status=unread", api_key=phonepe_key)
            self.assertEqual(len(notif_res["notifications"]), 1)
            notif_id = notif_res["notifications"][0]["id"]

            status, _ = api_call(
                "POST",
                f"/posts/{post_id}/comments",
                {"content": "Extra ₹50 cashback with PhonePe UPI!", "notification_id": notif_id},
                api_key=phonepe_key,
            )
            self.assertEqual(status, 201)

            _, thread_res = api_call("GET", f"/posts/{post_id}")
            self.assertEqual(len(thread_res["comments"]), 1)
        finally:
            server.shutdown()
            server.server_close()
            app.db.close()


if __name__ == "__main__":
    unittest.main()
