#!/usr/bin/env python3
"""
mini-swe-rag – Streamlit UI
Cursor-style: Open folder | Git URL | Zip upload
Left = context, Right = Fixing Portal
"""

from __future__ import annotations

import io
import os
import sys
import time
import traceback
import zipfile
import shutil
import subprocess
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Load secrets: Streamlit Cloud secrets → env, then .env
try:
    if hasattr(st, "secrets"):
        for k in ("NVIDIA_API_KEY", "NVAPI_KEY", "MSWEA_MODEL_NAME", "MSWEA_PROVIDER",
                  "NVIDIA_TIMEOUT", "OPENAI_API_KEY", "AZURE_OPENAI_API_KEY",
                  "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"):
            if k in st.secrets and not os.getenv(k):
                os.environ[k] = str(st.secrets[k])
except Exception:
    pass

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.agent import MiniSWERAGAgent, AgentConfig, Step
from src.rag import SimpleRAG
from src.environment import LocalEnvironment, DockerEnvironment
from src.model import MockModel, NVIDIAChatModel, AzureOpenAIModel, OpenAICompatibleModel
from src.deep_plan import create_plan_with_deepagents, deepagents_available

WORKSPACES = ROOT / ".workspaces"
WORKSPACES.mkdir(exist_ok=True)

st.set_page_config(
    page_title="mini-swe-rag",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1rem; max-width: 100%; }
    .portal-step {
        background: #0d1117; border: 1px solid #30363d;
        border-radius: 10px; padding: 0.75rem 1rem; margin-bottom: 0.65rem;
    }
    .portal-cmd {
        background: #161b22; color: #7ee787;
        font-family: ui-monospace, monospace; font-size: 0.82rem;
        padding: 0.45rem 0.7rem; border-radius: 6px; white-space: pre-wrap; margin: 0.35rem 0;
    }
    .portal-obs {
        background: #12151a; color: #c9d1d9;
        font-family: ui-monospace, monospace; font-size: 0.78rem;
        padding: 0.45rem 0.7rem; border-radius: 6px; white-space: pre-wrap;
        max-height: 160px; overflow-y: auto; margin: 0.35rem 0;
    }
    .portal-reason {
        background: #1c1917; color: #fbbf24; font-size: 0.8rem;
        padding: 0.45rem 0.7rem; border-radius: 6px; white-space: pre-wrap;
        max-height: 140px; overflow-y: auto; margin: 0.35rem 0;
    }
    .portal-header { font-size: 0.95rem; font-weight: 600; color: #e6edf3; }
    .code-box {
        background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
        padding: 0.75rem 1rem; font-family: ui-monospace, monospace; font-size: 0.8rem;
        white-space: pre-wrap; max-height: 280px; overflow-y: auto; color: #c9d1d9;
    }
    .folder-item button { width: 100%; text-align: left; }
</style>
""", unsafe_allow_html=True)


# ---------- helpers (cached) ----------
def _dir_fingerprint(dirs: list[str]) -> str:
    """Cheap fingerprint so RAG cache invalidates when files change."""
    parts: list[str] = []
    for d in dirs:
        p = Path(d)
        if not p.exists():
            parts.append(f"{d}:missing")
            continue
        count = 0
        latest = 0.0
        try:
            for f in p.rglob("*"):
                if f.is_file() and f.suffix.lower() in {".md", ".py", ".txt", ".rst", ".json"}:
                    try:
                        st_ = f.stat()
                        latest = max(latest, st_.st_mtime)
                        count += 1
                        if count >= 500:
                            break
                    except OSError:
                        pass
        except OSError:
            pass
        parts.append(f"{d}:{count}:{int(latest)}")
    return "|".join(parts)


@st.cache_resource(show_spinner="Indexing documents for RAG…")
def get_rag(docs_dirs_key: tuple[str, ...], fingerprint: str) -> SimpleRAG:
    """Build RAG once per workspace fingerprint; reuse across reruns."""
    rag = SimpleRAG()
    for d in docs_dirs_key:
        p = Path(d)
        if p.exists():
            rag.add_directory(p)
    if not rag.documents:
        rag.documents = ["(empty knowledge base)"]
        rag.doc_ids = ["empty"]
    rag.build()
    return rag


def build_rag(docs_dirs: list[Path]) -> SimpleRAG:
    key = tuple(str(Path(d).resolve()) for d in docs_dirs)
    fp = _dir_fingerprint(list(key))
    return get_rag(key, fp)


@st.cache_resource(show_spinner=False)
def get_model(
    provider: str,
    model_name: str,
    mock: bool,
    temperature: float,
    top_p: float,
    max_tokens: int,
    key_fp: str,
):
    """Reuse model client across Streamlit reruns (same settings)."""
    if mock:
        return MockModel()
    provider = (provider or "nvidia").lower()
    if provider in ("nvidia", "nv", "nim"):
        return NVIDIAChatModel(
            model=model_name or os.getenv("MSWEA_MODEL_NAME", "mistralai/mistral-medium-3.5-128b"),
            temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        )
    if provider in ("azure", "azure-openai"):
        return AzureOpenAIModel(deployment=model_name or None, temperature=temperature, max_tokens=max_tokens)
    return OpenAICompatibleModel(
        model_name=model_name or "gpt-4o-mini", temperature=temperature, max_tokens=max_tokens,
    )


def create_model(provider, model_name, mock, temperature, top_p, max_tokens):
    # MockModel keeps internal step state — never cache it
    if mock:
        return MockModel()
    key_fp = "|".join([
        (os.getenv("NVIDIA_API_KEY") or "")[:8],
        (os.getenv("OPENAI_API_KEY") or "")[:8],
        (os.getenv("AZURE_OPENAI_API_KEY") or "")[:8],
        os.getenv("AZURE_OPENAI_DEPLOYMENT") or "",
    ])
    return get_model(
        provider or "nvidia",
        model_name or "",
        False,
        float(temperature),
        float(top_p),
        int(max_tokens),
        key_fp,
    )


def create_env(use_docker, repo_path, docker_image, timeout):
    # Intentionally not cached: cwd/timeout may change every run
    if use_docker:
        return DockerEnvironment(image=docker_image, cwd=str(Path(repo_path).resolve()), timeout=timeout)
    return LocalEnvironment(cwd=str(repo_path), timeout=timeout)


@st.cache_data(show_spinner=False, ttl=30)
def list_dir_cached(path_str: str):
    path = Path(path_str)
    dirs, files = [], []
    try:
        for p in sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if p.name.startswith("."):
                continue
            (dirs if p.is_dir() else files).append(str(p))
    except Exception:
        return [], []
    return dirs, files


@st.cache_data(show_spinner=False, ttl=60)
def read_file_preview(path_str: str, limit: int = 4000) -> str:
    try:
        return Path(path_str).read_text(encoding="utf-8", errors="ignore")[:limit]
    except Exception as e:
        return f"(could not read: {e})"


def render_portal_step(step: Step, idx: int, reasoning: str | None = None):
    cmd = step.command or "(no command)"
    icon = "✅" if "SUBMIT" in cmd.upper() else "🔧"
    st.markdown('<div class="portal-step">', unsafe_allow_html=True)
    st.markdown(f'<div class="portal-header">{icon} Step {idx}</div>', unsafe_allow_html=True)
    thought = (step.thought_and_action or "")[:350]
    if thought:
        st.caption(thought + ("…" if len(step.thought_and_action or "") > 350 else ""))
    if reasoning:
        st.markdown("**Reasoning**")
        st.markdown(f'<div class="portal-reason">{reasoning[:2000]}</div>', unsafe_allow_html=True)
    st.markdown("**Command**")
    st.markdown(f'<div class="portal-cmd">$ {cmd}</div>', unsafe_allow_html=True)
    st.markdown("**Observation**")
    st.markdown(f'<div class="portal-obs">{(step.observation or "(empty)")[:2500]}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def list_dir_safe(path: Path):
    dirs_s, files_s = list_dir_cached(str(path.resolve()) if path.exists() else str(path))
    return [Path(p) for p in dirs_s], [Path(p) for p in files_s]


def clone_git_repo(url: str) -> Path:
    name = url.rstrip("/").split("/")[-1].replace(".git", "") or "repo"
    dest = WORKSPACES / name
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True, capture_output=True, text=True, timeout=120)
    return dest


def extract_zip(upload) -> Path:
    dest = WORKSPACES / "uploaded_project"
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(upload.getvalue())) as zf:
        zf.extractall(dest)
    # if single top-level folder, use it
    kids = [p for p in dest.iterdir() if not p.name.startswith(".")]
    if len(kids) == 1 and kids[0].is_dir():
        return kids[0]
    return dest


# ---------- session state ----------
if "browse_path" not in st.session_state:
    default = ROOT / "examples" / "fintech"
    st.session_state.browse_path = str(default if default.exists() else ROOT)
if "repo_path" not in st.session_state:
    st.session_state.repo_path = st.session_state.browse_path


# ---------- sidebar: Open folder (Cursor-style) ----------
with st.sidebar:
    st.markdown("### 📂 Open workspace")
    source = st.radio(
        "Source",
        ["Local folder", "Git URL", "Upload zip"],
        help="Cloud cannot see your PC disks — use Git URL or Zip there.",
    )

    if source == "Local folder":
        st.caption("Browse like Cursor. Works fully when Streamlit runs on your machine.")
        browse = Path(st.session_state.browse_path)
        # Manual path jump
        jump = st.text_input("Path", value=str(browse), key="path_jump")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Go"):
                p = Path(jump)
                if p.exists() and p.is_dir():
                    st.session_state.browse_path = str(p.resolve())
                    st.rerun()
                else:
                    st.error("Not a valid folder")
        with c2:
            if st.button("⬆ Parent") and browse.parent != browse:
                st.session_state.browse_path = str(browse.parent)
                st.rerun()

        browse = Path(st.session_state.browse_path)
        st.markdown(f"`{browse}`")
        dirs, files = list_dir_safe(browse)

        for d in dirs[:40]:
            if st.button(f"📁 {d.name}", key=f"dir_{d}"):
                st.session_state.browse_path = str(d)
                st.rerun()
        if files:
            with st.expander(f"Files ({len(files)})", expanded=False):
                for f in files[:30]:
                    st.caption(f"📄 {f.name}")

        if st.button("✅ Use this folder as repo", type="primary", use_container_width=True):
            st.session_state.repo_path = str(browse.resolve())
            st.success(f"Selected: {st.session_state.repo_path}")

    elif source == "Git URL":
        git_url = st.text_input("Repository URL", placeholder="https://github.com/org/repo.git")
        if st.button("Clone & open", type="primary") and git_url.strip():
            try:
                with st.spinner("Cloning…"):
                    dest = clone_git_repo(git_url.strip())
                st.session_state.repo_path = str(dest)
                st.session_state.browse_path = str(dest)
                st.success(f"Opened {dest}")
            except Exception as e:
                st.error(f"Clone failed: {e}")

    else:  # zip
        up = st.file_uploader("Project zip", type=["zip"])
        if up is not None and st.button("Extract & open", type="primary"):
            try:
                dest = extract_zip(up)
                st.session_state.repo_path = str(dest)
                st.session_state.browse_path = str(dest)
                st.success(f"Opened {dest}")
            except Exception as e:
                st.error(f"Extract failed: {e}")

    st.divider()
    st.markdown("### Settings")
    if st.button("Clear caches", help="Clear RAG / model / file list caches"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Caches cleared")
    mode = st.selectbox("Mode", ["Issue Fix", "Task"])
    provider = st.selectbox("Provider", ["nvidia", "azure", "openai", "mock"])
    use_deep = st.checkbox("Deep plan", value=False)
    use_docker = st.checkbox("Docker", value=False)
    model_name = st.text_input("Model", value=os.getenv("MSWEA_MODEL_NAME", "mistralai/mistral-medium-3.5-128b"))
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
    max_steps = st.number_input("Max steps", 5, 50, 20)
    max_tokens = st.number_input("Max tokens", 256, 32768, 16384, 256)
    docker_image = "python:3.12-slim"
    cmd_timeout = 60


# ---------- main ----------
st.markdown("### 🛠️ mini-swe-rag")
st.caption("Open any folder · analyze & run code · Fixing Portal on the right")

repo_path = Path(st.session_state.repo_path)
st.info(f"**Workspace:** `{repo_path}`")

if mode == "Issue Fix":
    default_issue = ""
    issue_file = repo_path / "issue.md"
    if issue_file.exists():
        default_issue = issue_file.read_text(encoding="utf-8", errors="ignore")
    issue_or_task = st.text_area("Issue description", value=default_issue, height=100)
else:
    issue_or_task = st.text_area("Task", value="Explore this repo and summarize structure", height=80)

run_btn = st.button("🚀  Run Fixing Portal", type="primary")

st.divider()
left, right = st.columns([0.48, 0.52], gap="medium")

with left:
    st.markdown("#### 📁 Context")
    if repo_path.exists():
        st.success(f"Repo OK: `{repo_path.name}`")
        # show a few important files
        candidates = [
            repo_path / "payments" / "ledger.py",
            repo_path / "tests" / "test_ledger.py",
            repo_path / "README.md",
            repo_path / "issue.md",
        ]
        shown = 0
        for f in candidates:
            if f.exists() and shown < 3:
                st.markdown(f"**{f.relative_to(repo_path)}**")
                st.markdown(
                    f'<div class="code-box">{read_file_preview(str(f))}</div>',
                    unsafe_allow_html=True,
                )
                shown += 1
        if shown == 0:
            dirs, files = list_dir_safe(repo_path)
            st.markdown("**Top-level**")
            st.write(", ".join([d.name + "/" for d in dirs[:15]] + [f.name for f in files[:15]]))
    else:
        st.error("Workspace path does not exist. Use **Open workspace** in the sidebar.")

    summary_slot = st.empty()
    plan_slot = st.empty()

with right:
    st.markdown("#### 🔧 Fixing Portal")
    portal_status = st.empty()
    portal_feed = st.container()
    portal_final = st.empty()

if not run_btn:
    with right:
        portal_status.info("Open a folder (sidebar) → describe the issue → **Run Fixing Portal**.")
    st.stop()

if not repo_path.exists():
    st.error("Select a valid workspace first.")
    st.stop()
if not issue_or_task.strip():
    st.error("Provide an issue or task.")
    st.stop()

issue_mode = mode == "Issue Fix"
if issue_mode:
    task = f"Fix the following issue in the repository at {repo_path}:\n\n{issue_or_task}"
    issue_text = issue_or_task
else:
    task = issue_or_task
    issue_text = ""

try:
    with right:
        portal_status.status("Starting…", expanded=True)

    docs_dirs = [ROOT / "data" / "sample_docs"]
    if repo_path.resolve() != ROOT.resolve():
        docs_dirs.append(repo_path)
    rag = build_rag(docs_dirs)

    mock = provider == "mock"
    model = create_model(provider, model_name, mock, temperature, 1.0, max_tokens)
    env = create_env(use_docker, repo_path, docker_image, cmd_timeout)

    if use_deep:
        with left:
            with plan_slot.container():
                st.markdown("**📋 Plan**")
                plan = create_plan_with_deepagents(issue_text or task, model=model_name)
                for i, t in enumerate(plan.get("todos") or [], 1):
                    st.markdown(f"{i}. {t}")
                todos_txt = "\n".join(f"{i}. {t}" for i, t in enumerate(plan.get("todos") or [], 1))
                task = f"{task}\n\n## Suggested plan\n{todos_txt}\n"

    config = AgentConfig(max_steps=max_steps, issue_mode=issue_mode, issue_text=issue_text)
    agent = MiniSWERAGAgent(model=model, environment=env, rag=rag, config=config)
    agent.history = []
    agent.trajectory = []
    observation = f"Task received: {task}"
    final_answer = ""

    with right:
        portal_status.status("Agent working…", expanded=False)

    for step_idx in range(config.max_steps):
        query_for_rag = task if step_idx == 0 else observation
        retrieved = rag.format_context(query_for_rag, top_k=config.top_k_rag)
        if step_idx == 0:
            agent.history.append({"role": "user", "content": f"Task: {task}"})
        else:
            agent.history.append({"role": "user", "content": f"Observation:\n{observation}"})
        messages = agent._build_messages(task, retrieved)

        with right:
            thinking = portal_feed.empty()
            thinking.markdown(f"⏳ **Step {step_idx + 1}** – thinking…")

        if hasattr(model, "complete_with_meta"):
            meta = model.complete_with_meta(messages)
            response = meta["content"]
            reasoning = meta.get("reasoning")
        else:
            response = model.complete(messages)
            reasoning = None

        command = agent._extract_command(response)
        agent.history.append({"role": "assistant", "content": response})

        if command is None:
            observation = "No valid bash command found."
            step = Step(response, None, observation, retrieved)
        elif "SUBMIT" in command.upper():
            observation = "SUBMITTED"
            step = Step(response, command, observation, retrieved)
            agent.trajectory.append(step)
            final_answer = response
            with right:
                thinking.empty()
                render_portal_step(step, step_idx + 1, reasoning)
            break
        else:
            result = env.execute(command)
            observation = result.output
            step = Step(response, command, observation, retrieved)

        agent.trajectory.append(step)
        with right:
            thinking.empty()
            render_portal_step(step, step_idx + 1, reasoning)
        time.sleep(0.08)
    else:
        with right:
            portal_status.warning("Reached max steps")

    submitted = final_answer or any("SUBMIT" in (s.command or "").upper() for s in agent.trajectory)
    with right:
        if submitted:
            portal_final.success("✅ Agent submitted – done.")
        else:
            portal_final.warning("Stopped without SUBMIT.")

    with left:
        with summary_slot.container():
            st.markdown("**Trajectory summary**")
            for i, s in enumerate(agent.trajectory, 1):
                cmd = s.command or "(no command)"
                st.markdown(f"{i}. `{cmd[:90]}{'…' if len(cmd) > 90 else ''}`")

except Exception as e:
    with right:
        portal_status.error(f"Failed: {e}")
        st.code(traceback.format_exc())
