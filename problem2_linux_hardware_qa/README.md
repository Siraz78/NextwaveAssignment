# Problem 2: A Hardware Q&A Assistant for Your Linux Laptop

A local CLI chatbot that answers natural-language hardware questions about a Linux laptop by calling **safe, read-only, allow-listed system-inspection tools**, parsing their output into clean structured JSON, and answering accurately without guessing.

---

## 1. Core Flow

1. **Ask**: User asks a question in the CLI (e.g., `"Can I add more RAM, and how much?"`, `"Is my SSD NVMe?"`, or follow-up `"and what about the GPU?"`).
2. **Gather (Tool Calling)**: The AI assistant chooses which read-only hardware tools to call (`get_memory_info`, `get_ram_upgrade_info`, `get_storage_info`, `get_cpu_info`, `get_gpu_info`, `read_proc_or_sys`). It never guesses specs.
3. **Parse & Normalize**: Raw command outputs (`lscpu`, `lsblk`, `free -b`, `lspci`, `dmidecode -t memory`, `/proc/meminfo`) are parsed into structured dictionaries.
4. **Answer**: The assistant turns the verified data into a plain-language reply, and keeps conversation history so follow-ups work naturally.

### Example Interaction (Included in `demo.py`)
> **User**: *"Can I add more RAM, and how much?"*
> *(Assistant calls `get_ram_upgrade_info` -> parses `dmidecode -t memory` & `free -b`)*
> **Assistant**: *"You have 16 GB in 1 of 2 slots. The board supports up to 64 GB, so you can add a stick of up to 32 GB (or upgrade to 2 x 32 GB)."*

> **User**: *"and what about the GPU?"*
> *(Assistant understands follow-up context, calls `get_gpu_info` -> parses `lspci`)*
> **Assistant**: *"You have an integrated Intel Iris Xe Graphics GPU and an NVIDIA GeForce RTX 3050 Laptop GPU."*

---

## 2. Safety, Permissions, Accuracy, Portability & Privacy (Normal Concepts)

- **Safety (No Arbitrary Shell Execution)**:
  - `subprocess.run(argv, shell=False)` is used with a strict **command allow-list**: only `lscpu`, `lsblk`, `free`, `lspci`, `dmidecode` with fixed read-only flags are allowed.
  - File reads are restricted to specific safe prefixes (`/proc/cpuinfo`, `/proc/meminfo`, `/sys/class/dmi/id/`, `/sys/block/`) and reject `..` path traversal.
- **Permissions (`dmidecode` needs root)**:
  - First reads non-root sources (`free -b`, `/proc/meminfo`, `/sys/class/dmi/id`).
  - When `dmidecode -t memory` fails with permission denied, the tool returns `{"permission_denied": true, ...}` instead of crashing or guessing.
  - The assistant reports what it *can* verify (e.g. total installed RAM = 16 GB) and clearly states `"I don't know the slot count or maximum supported RAM because dmidecode requires root permissions (try running with sudo)."`
- **Accuracy (No Hallucinations)**:
  - The system prompt instructs the LLM to **only state numbers and hardware models present in tool outputs** and say `"I don't know"` when a field is missing or blocked.
- **Portability Across Distros**:
  - Supports JSON output (`lscpu -J`, `lsblk -J`) with plain-text fallbacks when older distro versions lack `-J`.
  - Handles missing binaries (`FileNotFoundError`) gracefully by falling back to `/proc` or `/sys` or reporting `tool_missing`.
  - Includes `--mock` mode simulating a Linux laptop so you can run the CLI, demo, and tests on any OS (Windows, macOS, or Linux).
- **Privacy**:
  - Designed to run **100% locally** using Ollama (`http://localhost:11434/v1/chat/completions`) or the built-in offline tool-calling engine. Hardware info only leaves the machine if the user explicitly configures a cloud API URL and key.

---

## 3. How to Run

### Run the Scripted Demo (Simulated Linux Laptop)
```bash
cd problem2_linux_hardware_qa
python demo.py
```

### Run Interactive Chat CLI
```bash
# On a real Linux laptop:
python cli.py

# Or using simulated Linux laptop data (works on Windows/macOS/Linux):
python cli.py --mock
```

### Use with Local Ollama (Optional, 100% Private)
```bash
export LLM_API_URL="http://localhost:11434/v1/chat/completions"
export LLM_MODEL="llama3.2"
python cli.py
```

### Run Tests
```bash
python -m unittest discover -s tests -v
```
