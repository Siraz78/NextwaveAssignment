"""Scripted demonstration of Problem 2: Linux Hardware Q&A Assistant."""

from __future__ import annotations

from llm_agent import HardwareQAAssistant
from tools import HardwareToolbox, MockLinuxRunner


def run_demo() -> None:
    print("=== Problem 2: Linux Hardware Q&A Assistant (Mock Linux Laptop) ===\n")

    assistant = HardwareQAAssistant(toolbox=HardwareToolbox(runner=MockLinuxRunner()))
    questions = [
        "How much RAM do I have?",
        "Can I add more RAM, and how much?",
        "how fast is it?",  # follow-up relying on conversation context
        "Is my SSD NVMe?",
        "and what about the GPU?",
    ]

    for q in questions:
        res = assistant.ask(q)
        tools = [t["tool"] for t in res["tools_called"]]
        print(f"User: {q}")
        print(f"  [Tools called: {tools}]")
        print(f"  Assistant: {res['answer']}\n")

    print("--- Edge Case: dmidecode Permission Denied (No Root) ---")
    unprivileged = HardwareQAAssistant(toolbox=HardwareToolbox(runner=MockLinuxRunner(deny_dmidecode=True)))
    res = unprivileged.ask("Can I add more RAM, and how much?")
    print("User: Can I add more RAM, and how much?")
    print(f"  [Tools called: {[t['tool'] for t in res['tools_called']]}]")
    print(f"  Assistant: {res['answer']}\n")


if __name__ == "__main__":
    run_demo()
