"""Parsers that turn raw Linux command output into clean structured dictionaries."""

from __future__ import annotations

import json
import re
from typing import Any


def parse_free_bytes(raw: str) -> dict[str, Any]:
    """Parse `free -b` output into normalized GB values."""
    for line in raw.splitlines():
        if line.lower().startswith("mem:"):
            parts = line.split()
            if len(parts) >= 4:
                total_bytes = int(parts[1])
                used_bytes = int(parts[2])
                free_bytes = int(parts[3])
                avail_bytes = int(parts[6]) if len(parts) >= 7 else free_bytes
                gib = 1024 ** 3
                return {
                    "total_gb": round(total_bytes / gib, 1),
                    "used_gb": round(used_bytes / gib, 1),
                    "available_gb": round(avail_bytes / gib, 1),
                }
    return {}


def parse_proc_meminfo(raw: str) -> dict[str, Any]:
    """Fallback parser for `/proc/meminfo` when `free` is unavailable."""
    values_kb: dict[str, int] = {}
    for line in raw.splitlines():
        match = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
        if match:
            values_kb[match.group(1)] = int(match.group(2))
    if "MemTotal" not in values_kb:
        return {}
    kib_per_gib = 1024 * 1024
    total_gb = round(values_kb["MemTotal"] / kib_per_gib, 1)
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree", 0))
    return {
        "total_gb": total_gb,
        "available_gb": round(avail_kb / kib_per_gib, 1),
    }


def parse_dmidecode_memory(raw: str) -> dict[str, Any]:
    """Parse `dmidecode -t memory` into slots, installed sticks, and max board capacity."""
    max_capacity_gb: float | None = None
    slots_total: int | None = None
    sticks: list[dict[str, Any]] = []

    sections = raw.split("Handle ")
    for section in sections:
        if "Physical Memory Array" in section:
            cap_match = re.search(r"Maximum Capacity:\s*(\d+)\s*(GB|MB|TB)", section, re.IGNORECASE)
            if cap_match:
                val = float(cap_match.group(1))
                unit = cap_match.group(2).upper()
                if unit == "MB":
                    val /= 1024
                elif unit == "TB":
                    val *= 1024
                max_capacity_gb = round(val, 1)

            dev_match = re.search(r"Number Of Devices:\s*(\d+)", section, re.IGNORECASE)
            if dev_match:
                slots_total = int(dev_match.group(1))

        elif "Memory Device" in section and "Physical Memory Array" not in section:
            size_match = re.search(r"Size:\s*(.+)", section)
            if not size_match:
                continue
            size_str = size_match.group(1).strip()
            if "no module installed" in size_str.lower() or size_str.lower() == "none":
                sticks.append({"installed": False, "size_gb": 0.0})
                continue

            num_match = re.match(r"(\d+)\s*(GB|MB)", size_str, re.IGNORECASE)
            if num_match:
                val = float(num_match.group(1))
                if num_match.group(2).upper() == "MB":
                    val /= 1024
                type_match = re.search(r"Type:\s*(.+)", section)
                speed_match = re.search(r"Speed:\s*(.+)", section)
                sticks.append(
                    {
                        "installed": True,
                        "size_gb": round(val, 1),
                        "type": type_match.group(1).strip() if type_match else None,
                        "speed": speed_match.group(1).strip() if speed_match else None,
                    }
                )

    installed_sticks = [s for s in sticks if s["installed"]]
    if slots_total is None and sticks:
        slots_total = len(sticks)

    installed_gb = round(sum(s["size_gb"] for s in installed_sticks), 1) if sticks else None
    slots_used = len(installed_sticks) if sticks else None
    slots_free = (slots_total - slots_used) if (slots_total is not None and slots_used is not None) else None

    max_per_slot_gb = None
    if max_capacity_gb is not None and slots_total:
        max_per_slot_gb = round(max_capacity_gb / slots_total, 1)

    return {
        "installed_gb": installed_gb,
        "slots_total": slots_total,
        "slots_used": slots_used,
        "slots_free": slots_free,
        "max_capacity_gb": max_capacity_gb,
        "max_per_slot_gb": max_per_slot_gb,
        "sticks": installed_sticks,
    }


def parse_lscpu(raw: str) -> dict[str, Any]:
    """Parse `lscpu -J` JSON or plain-text `lscpu` output."""
    try:
        data = json.loads(raw)
        fields = {item["field"].rstrip(":").lower(): item["data"] for item in data.get("lscpu", [])}
        return {
            "model": fields.get("model name"),
            "architecture": fields.get("architecture"),
            "cpus": int(fields["cpu(s)"]) if fields.get("cpu(s)", "").isdigit() else fields.get("cpu(s)"),
            "cores_per_socket": fields.get("core(s) per socket"),
            "threads_per_core": fields.get("thread(s) per core"),
        }
    except (json.JSONDecodeError, KeyError, TypeError):
        info: dict[str, Any] = {}
        for line in raw.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k_low = k.strip().lower()
            v_str = v.strip()
            if k_low == "model name":
                info["model"] = v_str
            elif k_low == "architecture":
                info["architecture"] = v_str
            elif k_low == "cpu(s)" and v_str.isdigit():
                info["cpus"] = int(v_str)
        return info


def parse_lsblk(raw: str) -> dict[str, Any]:
    """Parse `lsblk -J` JSON or plain-text `lsblk` output for disks and NVMe/SSD flags."""
    disks: list[dict[str, Any]] = []
    try:
        data = json.loads(raw)
        for dev in data.get("blockdevices", []):
            if dev.get("type") != "disk":
                continue
            name = str(dev.get("name", ""))
            tran = str(dev.get("tran") or "").lower()
            rota = dev.get("rota")
            is_nvme = "nvme" in name.lower() or tran == "nvme"
            is_ssd = is_nvme or (rota in (False, 0, "0"))
            disks.append(
                {
                    "name": name,
                    "model": (dev.get("model") or "").strip() or None,
                    "size": dev.get("size"),
                    "transport": tran or ("nvme" if is_nvme else None),
                    "is_nvme": is_nvme,
                    "is_ssd": is_ssd,
                }
            )
        return {"disks": disks}
    except (json.JSONDecodeError, TypeError):
        for line in raw.splitlines():
            parts = line.split()
            if parts and parts[0].startswith(("nvme", "sd", "vd")):
                name = parts[0]
                disks.append(
                    {
                        "name": name,
                        "size": parts[3] if len(parts) > 3 else None,
                        "is_nvme": "nvme" in name.lower(),
                        "is_ssd": "nvme" in name.lower(),
                    }
                )
        return {"disks": disks}


def parse_lspci_gpus(raw: str) -> dict[str, Any]:
    """Extract GPU / display controllers from `lspci` output."""
    gpus: list[str] = []
    for line in raw.splitlines():
        if re.search(r"(VGA compatible controller|3D controller|Display controller)", line, re.IGNORECASE):
            # Format: "00:02.0 VGA compatible controller: Intel Corporation ..."
            desc = line.split(":", 2)[-1].strip()
            gpus.append(desc)
    return {"gpus": gpus}
