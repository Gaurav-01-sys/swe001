# mini-swe-rag

**Simple RAG + mini-SWE-agent style coding & issue-fixing agent**

A deliberately minimal, readable project that combines:

1. **mini-SWE-agent philosophy**  
   Linear history, bash-only actions, independent `subprocess` (or Docker) execution.

2. **Simple RAG**  
   Pure-Python TF-IDF retrieval that injects relevant code/docs before every LLM call.

3. **Issue-fixing mode**  
   Strong system prompt + repository mounting so the agent can fix real bugs in codebases.

**Primary LLM**: NVIDIA AI Endpoints (`ChatNVIDIA` / `mistralai/mistral-medium-3.5-128b`)  
Also supports Azure OpenAI and any OpenAI-compatible endpoint.

---

## Quick start

### Offline demo
```bash
python examples/run_demo.py
python -m src.main --mock "List files and create hello.py"
```

### NVIDIA (default)
```bash
export NVIDIA_API_KEY=nvapi-...
# or just put it in .env (already done for you)

python -m src.main "Add type hints to the main functions"
```

### Fix an issue in a real repository
```bash
# Point at any local repo + describe the bug
python -m src.main \
  --repo /path/to/your/project \
  --issue "The login endpoint returns 500 when email is missing. Fix it and make the tests pass."

# Or load the issue from a file
python -m src.main --repo ./myrepo --issue-file bug.md
```

### Run everything inside Docker (safe sandbox)
```bash
python -m src.main \
  --repo ./myrepo \
  --issue "..." \
  --docker \
  --docker-image python:3.12-slim
```

### Azure OpenAI
```bash
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_ENDPOINT=https://YOUR.openai.azure.com/
export AZURE_OPENAI_DEPLOYMENT=gpt-4o

python -m src.main --provider azure --repo ./myrepo --issue "..."
```

---

## How issue fixing works

```
You provide:  --repo <path>  +  --issue "description"
                │
                ▼
┌──────────────────────────────┐
│ 1. Index the repo with RAG   │
│ 2. Mount it as the cwd       │
│    (or inside Docker)        │
│ 3. Use the strong            │
│    ISSUE_FIX_PROMPT          │
└──────────────┬───────────────┘
               │
               ▼
     Agent explores with bash
     (ls, find, grep, cat, git …)
               │
               ▼
     Makes minimal edits
               │
               ▼
     Runs tests → observes output
               │
               ▼
     Iterates until tests pass
               │
               ▼
     echo SUBMIT
```

The agent can do anything a developer can do in a terminal: read files, edit with `sed`/`python`/`cat`, run `pytest`, create patches, etc.

---

## Project layout

```
mini-swe-rag/
├── .env / .env.example
├── README.md
├── requirements.txt
├── src/
│   ├── agent.py          # MiniSWERAGAgent + strong issue-fix prompt
│   ├── rag.py            # SimpleRAG (TF-IDF)
│   ├── environment.py    # LocalEnvironment + DockerEnvironment
│   ├── model.py          # NVIDIA (primary), Azure, OpenAI-compatible, Mock
│   └── main.py           # CLI with --repo / --issue / --docker
├── data/sample_docs/     # Extra knowledge base
└── examples/run_demo.py
```

---

## CLI reference (most useful flags)

| Flag | Description |
|------|-------------|
| `--repo PATH` | Target codebase (also indexed by RAG) |
| `--issue "..."` | Issue / bug description |
| `--issue-file FILE` | Load issue text from a file |
| `--docker` | Execute every command inside Docker |
| `--docker-image IMG` | Image to use (default `python:3.12-slim`) |
| `--provider nvidia\|azure\|openai` | LLM backend |
| `--mock` | Offline deterministic model |
| `--max-steps N` | Limit agent steps (default 25) |
| `--docs PATH` | Extra directory to index for RAG |

---

## Environment variables

| Variable | Purpose |
|----------|---------|
| `NVIDIA_API_KEY` | Primary – NVIDIA AI Endpoints |
| `AZURE_OPENAI_API_KEY` + `ENDPOINT` + `DEPLOYMENT` | Azure |
| `OPENAI_API_KEY` / `OPENROUTER_API_KEY` | Generic OpenAI-compatible |
| `MSWEA_PROVIDER` | Default provider (`nvidia`) |
| `MSWEA_MODEL_NAME` | Override model name |

---

## Extending

- Replace `SimpleRAG` with real embeddings + vector DB.
- Subclass `DockerEnvironment` for custom images, GPUs, network, etc.
- The trajectory (`agent.get_trajectory()`) is perfect for fine-tuning or RL data.

---

## License

MIT. Inspired by [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent).

---

## Web UI (recommended for watching the agent)

A Streamlit interface gives live visibility into every step, reasoning, commands and observations.

```bash
pip install streamlit
streamlit run ui/app.py
```

Then open the browser URL it prints (usually http://localhost:8501).

**UI features**
- Task mode or Issue-Fix mode
- Live step-by-step timeline
- LLM reasoning / chain-of-thought (when the model returns it)
- Command + observation side-by-side
- RAG context per step
- Docker toggle, model controls, max-steps, etc.

---

## Yeoman integration

The agent knows about [Yeoman](https://yeoman.io/) (via RAG docs + system prompt).

When a task involves scaffolding a new app, component, or large boilerplate, it can:

```bash
yo --version
yo                          # list generators
npm install -g generator-webapp
yo webapp
```

Then inspect the generated files and continue the normal implement/fix cycle.

### Scaffolding tools the agent knows
| Tool | Best for |
|------|----------|
| **Plop** | In-repo micro-generators (components, routes…) – preferred for day-to-day |
| **Hygen** | Simple template-based file generation |
| **Yeoman** | Full app starters + public generator ecosystem |
| **Cookiecutter** | New projects, especially Python |

The agent first checks whether the repo already has `plopfile.js`, hygen templates, etc., and uses the local tool when present.

---

## Deep Agents hybrid mode (the twist)

[Deep Agents](https://github.com/langchain-ai/deepagents) is LangChain’s batteries-included harness (planning, filesystem tools, subagents, memory).

**Use case we chose:** keep mini-swe-rag as the transparent bash-first fixer, and optionally use Deep Agents only as a **planner**.

```bash
# Plan with Deep Agents (if installed), then execute with mini-swe-rag
pip install deepagents
python -m src.main --repo ./myrepo --issue "..." --deep-plan
```

Flow:
1. Deep Agents produces a structured todo plan
2. The plan is injected into the task
3. mini-swe-rag executes with full bash + RAG visibility

Without `deepagents` installed, `--deep-plan` still works using a built-in fallback plan.

---

## Industry use case: FinTech payments

A ready-made demo lives in `examples/fintech/`.

**Problem:** payment capture is not idempotent → customers can be double-charged on client retry.

**Flow:**
1. RAG loads FinTech domain rules (idempotency, no PAN logging, minor units…)
2. Optional `--deep-plan` builds a structured fix plan
3. mini-swe-rag explores `examples/fintech`, runs `pytest`, patches `ledger.py`, re-runs tests

```bash
python -m src.main \
  --repo examples/fintech \
  --issue-file examples/fintech/issue.md \
  --deep-plan
```

See `examples/fintech/README.md` for full steps.

---

## Open any folder + Streamlit Cloud

- **Local:** sidebar → **Open workspace** → browse folders (Cursor-style) or paste a path.
- **Cloud:** use **Git URL** or **Upload zip** (remote servers cannot see your PC disks).

Deploy steps: see **[DEPLOY.md](DEPLOY.md)**  
Entry point for Streamlit Cloud: `streamlit_app.py`

---

## Native Open Folder (solves browser limitation)

Browsers cannot open a real OS folder dialog for full disk paths (security).

**Local desktop (recommended for real Open Folder):**
```bash
python launch_local.py
# or double-click Open_Folder_and_Launch.bat on Windows
```
This uses **tkinter’s native folder picker**, saves the path, then starts Streamlit. The UI auto-opens that workspace.

**In the browser only:** path text + folder browser, or Clone Repository / Upload Zip.

**On Streamlit Cloud / Render:** always use Clone or Zip — the server has no access to your laptop disks.
