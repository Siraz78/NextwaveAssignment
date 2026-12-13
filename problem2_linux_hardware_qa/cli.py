"""Interactive CLI chat interface for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import argparse

from llm_agent import HardwareQAAssistant
from tools import CommandRunner, HardwareToolbox, MockLinuxRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Linux Hardware Q&A Assistant CLI")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use simulated Linux laptop hardware outputs (useful on Windows/macOS or for demos).",
    )
    parser.add_argument(
        "--show-tools",
        action="store_true",
        help="Print which read-only tools were called before each answer.",
    )
    args = parser.parse_args()

    runner = MockLinuxRunner() if args.mock else CommandRunner()
    toolbox = HardwareToolbox(runner=runner)
    assistant = HardwareQAAssistant(toolbox=toolbox)

    mode = "Mock Linux Laptop" if args.mock else "Live Local System"
    llm_mode = f"Live LLM ({assistant.model})" if assistant.is_live_llm else "Offline Tool-Calling Fallback"
    print(f"Linux Hardware Q&A Assistant [{mode} | {llm_mode}]")
    print("Type a question (e.g., 'Can I add more RAM?'), '/clear' to reset chat, or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Bye!")
            break
        if user_input.lower() == "/clear":
            assistant.reset()
            print("Conversation history cleared.\n")
            continue

        result = assistant.ask(user_input)
        if args.show_tools and result["tools_called"]:
            names = [t["tool"] for t in result["tools_called"]]
            print(f"[tools called: {', '.join(names)}]")
        print(f"AI> {result['answer']}\n")


if __name__ == "__main__":
    main()
