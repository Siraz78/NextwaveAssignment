"""Tool-calling Hardware Q&A Assistant with conversation history and local/offline LLM support."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from tools import HardwareToolbox

SYSTEM_PROMPT = (
    "You are a helpful Linux laptop hardware Q&A assistant. "
    "ALWAYS call the provided read-only hardware tools to inspect the machine before answering. "
    "NEVER guess hardware specs. Only state numbers, capacities, and device names returned by tools. "
    "If a tool fails due to permissions (e.g. dmidecode needs root) or a missing tool, clearly say "
    "\"I don't know\" for the missing facts and explain why."
)


class HardwareQAAssistant:
    """Conversational assistant that inspects hardware via allow-listed tools."""

    def __init__(
        self,
        toolbox: HardwareToolbox,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.toolbox = toolbox
        self.api_url = api_url if api_url is not None else os.getenv("LLM_API_URL", "").strip()
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "").strip()
        self.model = model if model is not None else os.getenv("LLM_MODEL", "llama3.2").strip()
        self.history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    @property
    def is_live_llm(self) -> bool:
        return bool(self.api_url)

    def reset(self) -> None:
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def ask(self, question: str) -> dict[str, Any]:
        """Process a user question, call tools as needed, and return answer + tool trace."""
        self.history.append({"role": "user", "content": question})

        if self.is_live_llm:
            result = self._ask_live_llm()
            if result is not None:
                return result

        return self._ask_offline_tool_caller(question)

    def _ask_live_llm(self) -> dict[str, Any] | None:
        """Standard OpenAI/Ollama tool-calling loop."""
        tool_trace: list[dict[str, Any]] = []
        tools = self.toolbox.get_tool_definitions()

        for _ in range(4):
            resp = self._post_chat(self.history, tools)
            if not resp:
                return None

            msg = resp["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = (msg.get("content") or "").strip()
                self.history.append({"role": "assistant", "content": answer})
                return {"answer": answer, "tools_called": tool_trace}

            self.history.append(msg)
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}

                output = self.toolbox.call_tool(fn_name, args)
                tool_trace.append({"tool": fn_name, "arguments": args, "output": output})
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", fn_name),
                        "content": json.dumps(output),
                    }
                )

        fallback_msg = "I could not finish gathering hardware details within the tool call limit."
        self.history.append({"role": "assistant", "content": fallback_msg})
        return {"answer": fallback_msg, "tools_called": tool_trace}

    def _post_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any] | None:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": messages,
            "tools": tools,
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
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, json.JSONDecodeError):
            return None

    def _ask_offline_tool_caller(self, question: str) -> dict[str, Any]:
        """Deterministic local tool-calling fallback when no external/Ollama LLM is running."""
        q = question.lower()
        tool_trace: list[dict[str, Any]] = []

        def run(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
            out = self.toolbox.call_tool(name, args)
            tool_trace.append({"tool": name, "arguments": args or {}, "output": out})
            return out

        # Route intent cleanly (handles follow-ups like "and what about the GPU?" or "how about storage?")
        if any(k in q for k in ("upgrade", "add more ram", "add ram", "slots", "max ram", "maximum ram", "stick")):
            out = run("get_ram_upgrade_info")
            answer = self._format_ram_upgrade(out)
        elif any(k in q for k in ("ram", "memory")):
            out = run("get_memory_info")
            answer = self._format_memory(out)
        elif any(k in q for k in ("nvme", "ssd", "disk", "storage", "drive", "hdd")):
            out = run("get_storage_info")
            answer = self._format_storage(out)
        elif any(k in q for k in ("gpu", "graphics", "video card", "nvidia", "amd", "radeon")):
            out = run("get_gpu_info")
            answer = self._format_gpu(out)
        elif any(k in q for k in ("cpu", "processor", "core", "cores", "thread")):
            out = run("get_cpu_info")
            answer = self._format_cpu(out)
        elif any(k in q for k in ("laptop", "model", "machine", "hardware", "specs", "overview")):
            cpu = run("get_cpu_info")
            mem = run("get_memory_info")
            disk = run("get_storage_info")
            gpu = run("get_gpu_info")
            answer = " ".join(
                [
                    self._format_cpu(cpu),
                    self._format_memory(mem),
                    self._format_storage(disk),
                    self._format_gpu(gpu),
                ]
            )
        elif any(k in q for k in ("how fast", "speed", "ddr")) and self._recent_topic_is("ram"):
            out = run("get_ram_upgrade_info")
            answer = self._format_ram_speed(out)
        else:
            answer = (
                "I don't know how to check that safely because only read-only CPU, RAM, storage, "
                "and GPU inspection tools are allow-listed. Try asking about your CPU, RAM, RAM upgrades, "
                "SSD/NVMe storage, or GPU."
            )

        self.history.append({"role": "assistant", "content": answer})
        return {"answer": answer, "tools_called": tool_trace}

    def _recent_topic_is(self, topic: str) -> bool:
        recent_text = " ".join(
            str(m.get("content", "")).lower() for m in self.history[-5:] if m.get("role") in ("user", "assistant")
        )
        return topic in recent_text

    @staticmethod
    def _format_memory(out: dict[str, Any]) -> str:
        if not out.get("ok"):
            return f"I don't know how much RAM you have ({out.get('error', 'tool failed')})."
        d = out["data"]
        return (
            f"You have {d['total_gb']} GB of RAM "
            f"({d.get('available_gb', 'unknown')} GB currently available)."
        )

    @staticmethod
    def _format_ram_upgrade(out: dict[str, Any]) -> str:
        if not out.get("ok"):
            known = out.get("known_memory")
            known_txt = f"You currently have {known['total_gb']} GB of RAM installed. " if known else ""
            if out.get("permission_denied"):
                return (
                    f"{known_txt}I don't know how many RAM slots you have or the maximum capacity "
                    "because `dmidecode` requires root permissions (try running with `sudo`)."
                )
            return f"{known_txt}I don't know if you can add more RAM ({out.get('error', 'tool failed')})."

        d = out["data"]
        installed = d.get("installed_gb")
        used = d.get("slots_used")
        total_slots = d.get("slots_total")
        max_cap = d.get("max_capacity_gb")
        max_per_slot = d.get("max_per_slot_gb")
        free = d.get("slots_free")

        if None in (installed, used, total_slots, max_cap):
            return "I could only read partial RAM slot data from `dmidecode`, so I don't know the exact upgrade limit."

        if free and free > 0 and max_per_slot:
            return (
                f"You have {int(installed) if installed.is_integer() else installed} GB in {used} of {total_slots} slots. "
                f"The board supports up to {int(max_cap) if max_cap.is_integer() else max_cap} GB, "
                f"so you can add a stick of up to {int(max_per_slot) if max_per_slot.is_integer() else max_per_slot} GB."
            )
        return (
            f"You have {installed} GB using all {used} of {total_slots} slots. "
            f"The board supports up to {max_cap} GB total, so upgrading requires replacing existing sticks."
        )

    @staticmethod
    def _format_ram_speed(out: dict[str, Any]) -> str:
        if not out.get("ok"):
            return "I don't know the RAM speed because `dmidecode` could not be read."
        sticks = out["data"].get("sticks") or []
        if not sticks:
            return "I don't know the RAM speed—no stick details were reported."
        details = ", ".join(f"{s.get('size_gb')} GB {s.get('type') or ''} @ {s.get('speed') or 'unknown'}" for s in sticks)
        return f"Installed RAM stick(s): {details}."

    @staticmethod
    def _format_storage(out: dict[str, Any]) -> str:
        if not out.get("ok"):
            return f"I don't know your storage details ({out.get('error', 'tool failed')})."
        disks = out["data"].get("disks") or []
        if not disks:
            return "I don't see any physical disks reported by `lsblk`."
        parts = []
        for d in disks:
            kind = "NVMe SSD" if d.get("is_nvme") else ("SATA/other SSD" if d.get("is_ssd") else "HDD")
            model = f" ({d['model']})" if d.get("model") else ""
            parts.append(f"{d['name']}{model}: {d.get('size', 'unknown size')}, {kind}")
        return "Storage drive(s): " + "; ".join(parts) + "."

    @staticmethod
    def _format_gpu(out: dict[str, Any]) -> str:
        if not out.get("ok"):
            return f"I don't know what GPU you have ({out.get('error', 'tool failed')})."
        gpus = out["data"].get("gpus") or []
        if not gpus:
            return "No GPU / display controller was detected in `lspci`."
        return "Detected GPU(s): " + "; ".join(gpus) + "."

    @staticmethod
    def _format_cpu(out: dict[str, Any]) -> str:
        if not out.get("ok"):
            return f"I don't know your CPU details ({out.get('error', 'tool failed')})."
        d = out["data"]
        return (
            f"CPU: {d.get('model', 'unknown')} ({d.get('architecture', 'unknown')}, "
            f"{d.get('cpus', 'unknown')} logical CPUs)."
        )
