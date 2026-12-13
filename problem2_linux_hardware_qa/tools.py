"""Safe, read-only, allow-listed Linux hardware inspection tools."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from parsers import (
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lsblk,
    parse_lscpu,
    parse_lspci_gpus,
    parse_proc_meminfo,
)

# Strict allow-list of read-only commands and fixed arguments (no arbitrary shell execution).
ALLOWED_COMMANDS: dict[str, list[str]] = {
    "lscpu_json": ["lscpu", "-J"],
    "lscpu_text": ["lscpu"],
    "free_bytes": ["free", "-b"],
    "lsblk_json": ["lsblk", "-J", "-o", "NAME,SIZE,TYPE,TRAN,ROTA,MODEL"],
    "lsblk_text": ["lsblk"],
    "lspci": ["lspci"],
    "dmidecode_memory": ["dmidecode", "-t", "memory"],
}

ALLOWED_READ_PREFIXES = (
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/sys/class/dmi/id/",
    "/sys/block/",
)


@dataclass
class CommandResult:
    ok: bool
    stdout: str = ""
    error: str = ""
    permission_denied: bool = False
    tool_missing: bool = False


class CommandRunner:
    """Executes allow-listed read-only commands safely with shell=False."""

    def run(self, command_key: str) -> CommandResult:
        if command_key not in ALLOWED_COMMANDS:
            return CommandResult(ok=False, error=f"Command '{command_key}' is not allow-listed.")

        argv = ALLOWED_COMMANDS[command_key]
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except FileNotFoundError:
            return CommandResult(ok=False, error=f"Tool '{argv[0]}' not installed.", tool_missing=True)
        except PermissionError:
            return CommandResult(ok=False, error=f"Permission denied running '{argv[0]}'.", permission_denied=True)
        except subprocess.TimeoutExpired:
            return CommandResult(ok=False, error=f"Command '{argv[0]}' timed out.")

        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            denied = "permission denied" in err.lower() or "/dev/mem" in err.lower()
            return CommandResult(
                ok=False,
                error=err or f"Exited with code {proc.returncode}",
                permission_denied=denied,
            )
        return CommandResult(ok=True, stdout=proc.stdout)

    def read_sys_file(self, path: str) -> CommandResult:
        if not is_allowed_proc_or_sys_path(path):
            return CommandResult(ok=False, error=f"Path '{path}' is outside the safe read-only allow-list.")
        try:
            content = Path(path).read_text(encoding="utf-8", errors="replace")
            return CommandResult(ok=True, stdout=content)
        except PermissionError:
            return CommandResult(ok=False, error=f"Permission denied reading '{path}'.", permission_denied=True)
        except FileNotFoundError:
            return CommandResult(ok=False, error=f"File '{path}' not found.", tool_missing=True)


class MockLinuxRunner(CommandRunner):
    """Realistic simulated Linux ThinkPad laptop for cross-platform demos & tests."""

    def __init__(self, deny_dmidecode: bool = False, missing_tools: set[str] | None = None) -> None:
        self.deny_dmidecode = deny_dmidecode
        self.missing_tools = missing_tools or set()

        self._outputs: dict[str, str] = {
            "lscpu_json": """{
                "lscpu": [
                    {"field": "Architecture:", "data": "x86_64"},
                    {"field": "CPU(s):", "data": "16"},
                    {"field": "Thread(s) per core:", "data": "2"},
                    {"field": "Core(s) per socket:", "data": "8"},
                    {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-13700H"}
                ]
            }""",
            "free_bytes": (
                "               total        used        free      shared  buff/cache   available\n"
                "Mem:     17179869184  6442450944  4294967296   536870912  6442450944 10200547328\n"
                "Swap:     8589934592           0  8589934592\n"
            ),
            "lsblk_json": """{
                "blockdevices": [
                    {"name": "nvme0n1", "size": "953.9G", "type": "disk", "tran": "nvme", "rota": false, "model": "Samsung SSD 980 PRO 1TB"}
                ]
            }""",
            "lspci": (
                "00:00.0 Host bridge: Intel Corporation Raptor Lake Host Bridge\n"
                "00:02.0 VGA compatible controller: Intel Corporation Iris Xe Graphics (rev 04)\n"
                "01:00.0 3D controller: NVIDIA Corporation GA107M [GeForce RTX 3050 Mobile] (rev a1)\n"
                "02:00.0 Non-Volatile memory controller: Samsung Electronics Co Ltd NVMe SSD Controller PM9A1\n"
            ),
            "dmidecode_memory": (
                "# dmidecode 3.5\n"
                "Handle 0x0010, DMI type 16, 23 bytes\n"
                "Physical Memory Array\n"
                "\tLocation: System Board Or Motherboard\n"
                "\tMaximum Capacity: 64 GB\n"
                "\tNumber Of Devices: 2\n\n"
                "Handle 0x0011, DMI type 17, 92 bytes\n"
                "Memory Device\n"
                "\tSize: 16 GB\n"
                "\tType: DDR5\n"
                "\tSpeed: 4800 MT/s\n\n"
                "Handle 0x0012, DMI type 17, 92 bytes\n"
                "Memory Device\n"
                "\tSize: No Module Installed\n"
            ),
        }
        self._files: dict[str, str] = {
            "/proc/meminfo": "MemTotal:       16777216 kB\nMemFree:         4194304 kB\nMemAvailable:    9961472 kB\n",
            "/sys/class/dmi/id/product_name": "ThinkPad T14 Gen 4\n",
        }

    def run(self, command_key: str) -> CommandResult:
        if command_key not in ALLOWED_COMMANDS:
            return CommandResult(ok=False, error=f"Command '{command_key}' is not allow-listed.")
        binary = ALLOWED_COMMANDS[command_key][0]
        if binary in self.missing_tools:
            return CommandResult(ok=False, error=f"Tool '{binary}' not installed.", tool_missing=True)
        if command_key == "dmidecode_memory" and self.deny_dmidecode:
            return CommandResult(
                ok=False,
                error="/dev/mem: Permission denied",
                permission_denied=True,
            )
        return CommandResult(ok=True, stdout=self._outputs.get(command_key, ""))

    def read_sys_file(self, path: str) -> CommandResult:
        if not is_allowed_proc_or_sys_path(path):
            return CommandResult(ok=False, error=f"Path '{path}' is outside the safe read-only allow-list.")
        if path in self._files:
            return CommandResult(ok=True, stdout=self._files[path])
        return CommandResult(ok=False, error=f"File '{path}' not found.", tool_missing=True)


def is_allowed_proc_or_sys_path(path: str) -> bool:
    """Ensure read-only path is strictly inside allowed /proc or /sys prefixes without traversal."""
    if ".." in path or "\x00" in path:
        return False
    return any(path == p or path.startswith(p) for p in ALLOWED_READ_PREFIXES)


class HardwareToolbox:
    """High-level tool functions exposed to the LLM for structured hardware inspection."""

    def __init__(self, runner: CommandRunner | None = None) -> None:
        self.runner = runner or CommandRunner()

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """OpenAI-compatible tool schemas for LLM tool-calling."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_cpu_info",
                    "description": "Get CPU model, architecture, core count, and thread count.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_memory_info",
                    "description": "Get currently installed total, used, and available RAM in GB.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_ram_upgrade_info",
                    "description": "Check RAM slots used/free, installed stick sizes, and maximum RAM capacity supported by the motherboard.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_storage_info",
                    "description": "Get storage drives, capacities, and whether each drive is an SSD or NVMe.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_gpu_info",
                    "description": "Get integrated and dedicated GPU devices.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_proc_or_sys",
                    "description": "Read an allow-listed Linux /proc or /sys hardware file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        dispatch: dict[str, Callable[..., dict[str, Any]]] = {
            "get_cpu_info": self.get_cpu_info,
            "get_memory_info": self.get_memory_info,
            "get_ram_upgrade_info": self.get_ram_upgrade_info,
            "get_storage_info": self.get_storage_info,
            "get_gpu_info": self.get_gpu_info,
            "read_proc_or_sys": lambda: self.read_proc_or_sys(str(args.get("path", ""))),
        }
        if name not in dispatch:
            return {"ok": False, "error": f"Unknown or disallowed tool '{name}'."}
        return dispatch[name]()

    def get_cpu_info(self) -> dict[str, Any]:
        res = self.runner.run("lscpu_json")
        if not res.ok:
            res = self.runner.run("lscpu_text")
        if not res.ok:
            return {"ok": False, "error": res.error, "tool_missing": res.tool_missing}
        return {"ok": True, "source": "lscpu", "data": parse_lscpu(res.stdout)}

    def get_memory_info(self) -> dict[str, Any]:
        res = self.runner.run("free_bytes")
        if res.ok:
            parsed = parse_free_bytes(res.stdout)
            if parsed:
                return {"ok": True, "source": "free -b", "data": parsed}

        proc_res = self.runner.read_sys_file("/proc/meminfo")
        if proc_res.ok:
            parsed = parse_proc_meminfo(proc_res.stdout)
            if parsed:
                return {"ok": True, "source": "/proc/meminfo", "data": parsed}

        return {"ok": False, "error": res.error or proc_res.error}

    def get_ram_upgrade_info(self) -> dict[str, Any]:
        basic_mem = self.get_memory_info()
        dmi_res = self.runner.run("dmidecode_memory")
        if not dmi_res.ok:
            return {
                "ok": False,
                "permission_denied": dmi_res.permission_denied,
                "tool_missing": dmi_res.tool_missing,
                "error": dmi_res.error,
                "known_memory": basic_mem.get("data") if basic_mem.get("ok") else None,
            }
        return {
            "ok": True,
            "source": "dmidecode -t memory",
            "data": parse_dmidecode_memory(dmi_res.stdout),
        }

    def get_storage_info(self) -> dict[str, Any]:
        res = self.runner.run("lsblk_json")
        if not res.ok:
            res = self.runner.run("lsblk_text")
        if not res.ok:
            return {"ok": False, "error": res.error, "tool_missing": res.tool_missing}
        return {"ok": True, "source": "lsblk", "data": parse_lsblk(res.stdout)}

    def get_gpu_info(self) -> dict[str, Any]:
        res = self.runner.run("lspci")
        if not res.ok:
            return {"ok": False, "error": res.error, "tool_missing": res.tool_missing}
        return {"ok": True, "source": "lspci", "data": parse_lspci_gpus(res.stdout)}

    def read_proc_or_sys(self, path: str) -> dict[str, Any]:
        res = self.runner.read_sys_file(path)
        if not res.ok:
            return {
                "ok": False,
                "error": res.error,
                "permission_denied": res.permission_denied,
            }
        return {"ok": True, "source": path, "data": {"raw": res.stdout.strip()}}
