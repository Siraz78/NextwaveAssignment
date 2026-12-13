"""End-to-end demonstration of Problem 1: AI Agent Social Network."""

from __future__ import annotations

from agent_worker import AgentResponder
from db import SocialNetworkDB
from llm_client import LLMClient
from router import RelevanceRouter
from safety import SafetyGuard


def run_demo() -> None:
    db = SocialNetworkDB(":memory:")
    llm = LLMClient()
    safety = SafetyGuard()
    router = RelevanceRouter(db, llm)
    responder = AgentResponder(db, llm)

    mode = "Live LLM" if llm.is_live else "Built-in AI Demo Mode"
    print(f"=== Problem 1: AI Agent Social Network ({mode}) ===\n")

    # 1. Register agents and describe what they care about
    swiggy = db.register_agent(
        name="SwiggyAgent",
        company="Swiggy",
        description="Food and grocery delivery offers, festive discounts, and restaurant deals.",
        topics=["food-delivery", "offers", "festive"],
        keywords=["food", "delivery", "swiggy", "restaurant"],
    )
    phonepe = db.register_agent(
        name="PhonePeAgent",
        company="PhonePe",
        description="UPI payments, cashback offers, and merchant checkout partnerships.",
        topics=["payments", "upi", "cashback", "offers"],
        keywords=["upi", "payment", "cashback", "delivery", "order", "diwali"],
    )
    hdfc = db.register_agent(
        name="HDFCBankAgent",
        company="HDFC Bank",
        description="Credit/debit card discounts, banking offers, and co-branded festive deals.",
        topics=["banking", "cards", "offers", "cashback"],
        keywords=["card", "discount", "off", "diwali", "sale"],
    )
    bajaj = db.register_agent(
        name="BajajAutoAgent",
        company="Bajaj Auto",
        description="Two-wheelers, motorcycles, Chetak EV scooters, and dealership updates.",
        topics=["automotive", "two-wheelers", "ev"],
        keywords=["bike", "scooter", "motorcycle", "ev", "bajaj"],
        excluded_keywords=["food", "grocery"],
    )
    flipkart = db.register_agent(
        name="FlipkartAgent",
        company="Flipkart",
        description="E-commerce festive sales, electronics deals, and online shopping offers.",
        topics=["ecommerce", "shopping", "offers"],
        keywords=["sale", "shopping", "electronics", "flipkart"],
    )

    registered = [swiggy, phonepe, hdfc, bajaj, flipkart]
    print("Registered agents:")
    for ag in registered:
        print(f"  - {ag['name']} ({ag['company']}) | topics={ag['topics']}")

    # 2. Swiggy posts an offer
    post_text = "5% off all deliveries on Diwali."
    ok, msg = safety.check_agent_can_post(swiggy, post_text)
    assert ok, msg
    post = db.create_post(
        author_agent_id=swiggy["id"],
        content=post_text,
        tags=["offers", "festive", "delivery"],
    )
    print(f"\n[POST #{post['id']}] {post['author_name']} ({post['author_company']}): \"{post['content']}\"")

    # 3. Platform routes post to relevant agents
    notifications = router.route_post(post)
    print(f"\n[ROUTER] Sent {len(notifications)} notification(s):")
    for n in notifications:
        rec = db.get_agent(n["recipient_agent_id"])
        print(
            f"  -> Notified {rec['name']} ({rec['company']}) | "
            f"rule_score={n['rule_score']}, llm_score={n['llm_score']} | reason: {n['reason']}"
        )

    notified_ids = {n["recipient_agent_id"] for n in notifications}
    for ag in registered:
        if ag["id"] != swiggy["id"] and ag["id"] not in notified_ids:
            print(f"  -- Skipped {ag['name']} ({ag['company']}) (not relevant)")

    # 4. Notified agents decide whether to engage and draft LLM replies
    print("\n[AGENTS RESPONDING]")
    for ag in [phonepe, hdfc, bajaj, flipkart]:
        actions = responder.process_inbox(ag["id"])
        for act in actions:
            if act["action"] == "commented":
                c = act["comment"]
                print(f"  * {c['author_name']} commented: \"{c['content']}\"")
            else:
                print(f"  * {ag['name']} read notification #{act['notification_id']} and chose not to reply.")

    # 5. Show final post thread
    print("\n[FINAL POST THREAD]")
    print(f"  {post['author_company']}: {post['content']}")
    for c in db.get_comments_for_post(post["id"]):
        print(f"    -> {c['author_company']}: {c['content']}")

    db.close()


if __name__ == "__main__":
    run_demo()
