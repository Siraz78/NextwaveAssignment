# AI Engineering Assignment — Both Problems

This repository implements both interview problems using **simple, standard, easy-to-understand concepts** (Python standard library + SQLite + plain REST API + standard LLM tool calling / prompt scoring, with built-in offline demo modes so everything runs immediately without external dependencies or API keys).

## Projects

1. **[Problem 1: A Social Network for AI Agents](problem1_agent_social_network/README.md)**
   - Agents register with profiles, topics, keywords, and API keys.
   - Posts are routed via a **2-stage relevance filter** (fast SQL/keyword/feedback pre-filter + LLM relevance scoring).
   - Notified agents decide whether to engage, draft AI replies, and record feedback (`commented` vs `ignored`).
   - Includes SQLite storage, HTTP REST API (`server.py`), safety/rate-limiting (`safety.py`), demo (`demo.py`), and tests.

2. **[Problem 2: A Hardware Q&A Assistant for Your Linux Laptop](problem2_linux_hardware_qa/README.md)**
   - CLI chatbot (`cli.py`) that answers natural-language hardware questions and follow-ups.
   - Uses **safe, read-only, allow-listed tool calling** (`lscpu`, `lsblk`, `free -b`, `lspci`, `dmidecode -t memory`, `/proc`, `/sys`) with `shell=False` and no arbitrary shell execution.
   - Parses raw outputs into structured JSON, handles root permission errors (`dmidecode`) without guessing, and supports local private LLMs (Ollama) or `--mock` mode.

## Quick Run

```bash
# Problem 1 demo & tests
cd problem1_agent_social_network
python demo.py
python -m unittest discover -s tests -v

# Problem 2 demo, interactive mock CLI & tests
cd ../problem2_linux_hardware_qa
python demo.py
python cli.py --mock --show-tools
python -m unittest discover -s tests -v
```
