"""Unit and end-to-end tests for Problem 2: Linux Hardware Q&A Assistant."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_agent import HardwareQAAssistant
from parsers import parse_dmidecode_memory, parse_free_bytes, parse_lsblk, parse_lspci_gpus
from tools import CommandRunner, HardwareToolbox, MockLinuxRunner, is_allowed_proc_or_sys_path


class TestHardwareQA(unittest.TestCase):
    def test_parsers_normalize_outputs(self) -> None:
        mem = parse_free_bytes(
            "Mem: 17179869184 6442450944 4294967296 0 6442450944 10200547328\n"
        )
        self.assertEqual(mem["total_gb"], 16.0)

        dmi = parse_dmidecode_memory(MockLinuxRunner()._outputs["dmidecode_memory"])
        self.assertEqual(dmi["installed_gb"], 16.0)
        self.assertEqual(dmi["slots_used"], 1)
        self.assertEqual(dmi["slots_total"], 2)
        self.assertEqual(dmi["slots_free"], 1)
        self.assertEqual(dmi["max_capacity_gb"], 64.0)
        self.assertEqual(dmi["max_per_slot_gb"], 32.0)

        storage = parse_lsblk(MockLinuxRunner()._outputs["lsblk_json"])
        self.assertTrue(storage["disks"][0]["is_nvme"])
        self.assertTrue(storage["disks"][0]["is_ssd"])

        gpus = parse_lspci_gpus(MockLinuxRunner()._outputs["lspci"])
        self.assertEqual(len(gpus["gpus"]), 2)

    def test_safety_blocks_disallowed_commands_and_paths(self) -> None:
        runner = CommandRunner()
        bad_cmd = runner.run("rm -rf /")
        self.assertFalse(bad_cmd.ok)

        self.assertTrue(is_allowed_proc_or_sys_path("/proc/meminfo"))
        self.assertTrue(is_allowed_proc_or_sys_path("/sys/class/dmi/id/product_name"))
        self.assertFalse(is_allowed_proc_or_sys_path("/etc/passwd"))
        self.assertFalse(is_allowed_proc_or_sys_path("/proc/../etc/shadow"))

        toolbox = HardwareToolbox(runner=MockLinuxRunner())
        bad_tool = toolbox.call_tool("run_arbitrary_shell", {"cmd": "whoami"})
        self.assertFalse(bad_tool["ok"])

        bad_file = toolbox.read_proc_or_sys("/etc/shadow")
        self.assertFalse(bad_file["ok"])

    def test_permission_denied_does_not_hallucinate(self) -> None:
        assistant = HardwareQAAssistant(
            toolbox=HardwareToolbox(runner=MockLinuxRunner(deny_dmidecode=True)),
            api_url="",
        )
        res = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("16.0 GB", res["answer"])
        self.assertIn("I don't know", res["answer"])
        self.assertIn("root", res["answer"].lower())

    def test_missing_free_falls_back_to_proc_meminfo(self) -> None:
        toolbox = HardwareToolbox(runner=MockLinuxRunner(missing_tools={"free"}))
        mem = toolbox.get_memory_info()
        self.assertTrue(mem["ok"])
        self.assertEqual(mem["source"], "/proc/meminfo")
        self.assertEqual(mem["data"]["total_gb"], 16.0)

    def test_end_to_end_questions_and_followups(self) -> None:
        assistant = HardwareQAAssistant(
            toolbox=HardwareToolbox(runner=MockLinuxRunner()),
            api_url="",
        )
        ram_res = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("16 GB in 1 of 2 slots", ram_res["answer"])
        self.assertIn("64 GB", ram_res["answer"])
        self.assertIn("32 GB", ram_res["answer"])

        # Follow-up question relies on conversation history ("ram" topic)
        speed_res = assistant.ask("how fast is it?")
        self.assertIn("DDR5", speed_res["answer"])
        self.assertIn("4800 MT/s", speed_res["answer"])

        ssd_res = assistant.ask("Is my SSD NVMe?")
        self.assertIn("NVMe SSD", ssd_res["answer"])

        gpu_res = assistant.ask("and what about the GPU?")
        self.assertIn("Iris Xe", gpu_res["answer"])
        self.assertIn("RTX 3050", gpu_res["answer"])


if __name__ == "__main__":
    unittest.main()
