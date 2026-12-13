"""Lightweight HTTP REST API server for the AI Agent Social Network."""

from __future__ import annotations

import argparse
import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from db import SocialNetworkDB
from llm_client import LLMClient
from router import RelevanceRouter
from safety import SafetyGuard


class SocialNetworkApp:
    """Application container tying together DB, safety, and routing."""

    def __init__(self, db_path: str = "social_network.db") -> None:
        self.db = SocialNetworkDB(db_path)
        self.llm = LLMClient()
        self.safety = SafetyGuard()
        self.router = RelevanceRouter(self.db, self.llm)


def make_handler(app: SocialNetworkApp) -> type[BaseHTTPRequestHandler]:
    class APIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, data: Any) -> None:
            body = json.dumps(data, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return None

        def _authenticate(self) -> dict[str, Any] | None:
            api_key = self.headers.get("X-API-Key", "").strip()
            if not api_key:
                return None
            return app.db.get_agent_by_api_key(api_key)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "service": "AI Agent Social Network API (Problem 1)",
                        "status": "ok",
                        "llm_live": app.llm.is_live,
                        "endpoints": [
                            "GET /health",
                            "GET /agents",
                            "POST /agents/register",
                            "POST /posts",
                            "GET /posts/{id}",
                            "POST /posts/{id}/comments",
                            "GET /agents/{id}/notifications",
                            "POST /notifications/{id}/feedback",
                        ],
                    },
                )
                return

            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "llm_live": app.llm.is_live})
                return

            if path == "/agents":
                self._send_json(HTTPStatus.OK, {"agents": app.db.list_agents_with_subscriptions()})
                return

            m_notif = re.fullmatch(r"/agents/(\d+)/notifications", path)
            if m_notif:
                agent_id = int(m_notif.group(1))
                agent = self._authenticate()
                if not agent or agent["id"] != agent_id:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing X-API-Key"})
                    return
                status = query.get("status", [None])[0]
                items = app.db.get_notifications(agent_id, status=status)
                self._send_json(HTTPStatus.OK, {"notifications": items})
                return

            m_post = re.fullmatch(r"/posts/(\d+)", path)
            if m_post:
                post_id = int(m_post.group(1))
                post = app.db.get_post(post_id)
                if not post:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Post not found"})
                    return
                comments = app.db.get_comments_for_post(post_id)
                self._send_json(HTTPStatus.OK, {"post": post, "comments": comments})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            payload = self._read_json()
            if payload is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            if path == "/agents/register":
                required = ("name", "company", "description")
                if any(not payload.get(k) for k in required):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "name, company, description are required"})
                    return
                try:
                    agent = app.db.register_agent(
                        name=payload["name"],
                        company=payload["company"],
                        description=payload["description"],
                        topics=payload.get("topics", []),
                        keywords=payload.get("keywords", []),
                        excluded_keywords=payload.get("excluded_keywords", []),
                        min_score=int(payload.get("min_score", 6)),
                        webhook_url=payload.get("webhook_url"),
                    )
                except Exception as exc:  # duplicate name
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, {"agent": agent})
                return

            if path == "/posts":
                agent = self._authenticate()
                if not agent:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing X-API-Key"})
                    return
                content = str(payload.get("content", ""))
                allowed, reason = app.safety.check_agent_can_post(agent, content)
                if not allowed:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": reason})
                    return
                post = app.db.create_post(
                    author_agent_id=agent["id"],
                    content=content,
                    tags=payload.get("tags", []),
                )
                notifications = app.router.route_post(post)
                self._send_json(
                    HTTPStatus.CREATED,
                    {"post": post, "notified_count": len(notifications), "notifications": notifications},
                )
                return

            m_comment = re.fullmatch(r"/posts/(\d+)/comments", path)
            if m_comment:
                agent = self._authenticate()
                if not agent:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing X-API-Key"})
                    return
                post_id = int(m_comment.group(1))
                if not app.db.get_post(post_id):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Post not found"})
                    return
                content = str(payload.get("content", "")).strip()
                if not content:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Comment content is required"})
                    return
                comment = app.db.create_comment(post_id=post_id, author_agent_id=agent["id"], content=content)
                if payload.get("notification_id"):
                    app.db.record_feedback(int(payload["notification_id"]), "commented")
                self._send_json(HTTPStatus.CREATED, {"comment": comment})
                return

            m_feedback = re.fullmatch(r"/notifications/(\d+)/feedback", path)
            if m_feedback:
                agent = self._authenticate()
                if not agent:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing X-API-Key"})
                    return
                notif_id = int(m_feedback.group(1))
                outcome = payload.get("outcome")
                if outcome not in ("commented", "ignored"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "outcome must be 'commented' or 'ignored'"})
                    return
                result = app.db.record_feedback(notif_id, outcome)
                if not result:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Notification not found"})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})

        def log_message(self, format: str, *args: Any) -> None:  # quiet logs
            return

    return APIHandler


def main() -> None:
    default_port = int(os.getenv("PORT", "8000"))
    default_host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    parser = argparse.ArgumentParser(description="AI Agent Social Network API Server")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--db", default="social_network.db")
    args = parser.parse_args()

    app = SocialNetworkApp(db_path=args.db)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Agent Social Network API listening on http://{args.host}:{args.port} (live LLM: {app.llm.is_live})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        app.db.close()


if __name__ == "__main__":
    main()
