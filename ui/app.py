#!/usr/bin/env python3
"""
mini-swe-rag – Antigravity-style workspace UI
Welcome: Open Folder | Clone Repository | New Project | recent workspaces
In-workspace: Close Folder | New Terminal | Fixing Portal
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
import json
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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
RECENTS_FILE = WORKSPACES / "recents.json"
SELECTED_FILE = WORKSPACES / "selected_path.json"

st.set_page_config(page_title="mini-swe-rag", page_icon="A", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; max-width: 1100px; }
    .welcome-wrap { text-align: center; padding: 2rem 1rem 1rem; }
    .welcome-title { font-size: 1.75rem; font-weight: 600; margin: 0.5rem 0 1.5rem; }
    .portal-step {
        background: #0d1117; border: 1px solid #30363d; border-radius: 10px;
        padding: 0.75rem 1rem; margin-bottom: 0.65rem;
    }
    .portal-cmd {
        background: #161b22; color: #7ee787; font-family: ui-monospace, monospace;
        font-size: 0.82rem; padding: 0.45rem 0.7rem; border-radius: 6px;
        white-space: pre-wrap; margin: 0.35rem 0;
    }
    .portal-obs {
        background: #12151a; color: #c9d1d9; font-family: ui-monospace, monospace;
        font-size: 0.78rem; padding: 0.45rem 0.7rem; border-radius: 6px;
        white-space: pre-wrap; max-height: 160px; overflow-y: auto; margin: 0.35rem 0;
    }
    .portal-reason {
        background: #1c1917; color: #fbbf24; font-size: 0.8rem; padding: 0.45rem 0.7rem;
        border-radius: 6px; white-space: pre-wrap; max-height: 140px; overflow-y: auto; margin: 0.35rem 0;
    }
    .code-box {
        background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
        padding: 0.75rem 1rem; font-family: ui-monospace, monospace; font-size: 0.8rem;
        white-space: pre-wrap; max-height: 260px; overflow-y: auto; color: #c9d1d9;
    }
    .term-box {
        background: #0a0c10; border: 1px solid #30363d; border-radius: 8px;
        padding: 0.75rem 1rem; font-family: ui-monospace, monospace; font-size: 0.82rem;
        color: #7ee787; white-space: pre-wrap; min-height: 120px; max-height: 280px; overflow-y: auto;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ---------- recents ----------
def load_recents() -> list[dict]:
    if RECENTS_FILE.exists():
        try:
            return json.loads(RECENTS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_recent(path: str, name: str | None = None):
    p = Path(path)
    entry = {
        "name": name or p.name,
        "path": str(p.resolve()) if p.exists() else path,
        "opened_at": datetime.now().isoformat(timespec="seconds"),
    }
    recents = [r for r in load_recents() if r.get("path") != entry["path"]]
    recents.insert(0, entry)
    RECENTS_FILE.write_text(json.dumps(recents[:12], indent=2), encoding="utf-8")


# ---------- cache helpers ----------
def _dir_fingerprint(dirs: list[str]) -> str:
    parts = []
    for d in dirs:
        p = Path(d)
        if not p.exists():
            parts.append(f"{d}:missing")
            continue
        count, latest = 0, 0.0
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
    return get_rag(key, _dir_fingerprint(list(key)))


@st.cache_resource(show_spinner=False)
def get_model(provider: str, model_name: str, temperature: float, top_p: float, max_tokens: int, key_fp: str):
    provider = (provider or "nvidia").lower()
    if provider in ("nvidia", "nv", "nim"):
        return NVIDIAChatModel(
            model=model_name or os.getenv("MSWEA_MODEL_NAME", "mistralai/mistral-medium-3.5-128b"),
            temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        )
    if provider in ("azure", "azure-openai"):
        return AzureOpenAIModel(deployment=model_name or None, temperature=temperature, max_tokens=max_tokens)
    return OpenAICompatibleModel(model_name=model_name or "gpt-4o-mini", temperature=temperature, max_tokens=max_tokens)


def create_model(provider, model_name, mock, temperature, top_p, max_tokens):
    if mock:
        return MockModel()
    key_fp = "|".join([
        (os.getenv("NVIDIA_API_KEY") or "")[:8],
        (os.getenv("OPENAI_API_KEY") or "")[:8],
        (os.getenv("AZURE_OPENAI_API_KEY") or "")[:8],
    ])
    return get_model(provider or "nvidia", model_name or "", float(temperature), float(top_p), int(max_tokens), key_fp)


def create_env(use_docker, repo_path, docker_image, timeout):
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


def list_dir_safe(path: Path):
    ds, fs = list_dir_cached(str(path.resolve()) if path.exists() else str(path))
    return [Path(p) for p in ds], [Path(p) for p in fs]


@st.cache_data(show_spinner=False, ttl=60)
def read_file_preview(path_str: str, limit: int = 4000) -> str:
    try:
        return Path(path_str).read_text(encoding="utf-8", errors="ignore")[:limit]
    except Exception as e:
        return f"(could not read: {e})"


def clone_git_repo(url: str) -> Path:
    name = url.rstrip("/").split("/")[-1].replace(".git", "") or "repo"
    dest = WORKSPACES / name
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)],
        check=True, capture_output=True, text=True, timeout=180,
    )
    return dest


def extract_zip(upload) -> Path:
    dest = WORKSPACES / "uploaded_project"
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(upload.getvalue())) as zf:
        zf.extractall(dest)
    kids = [p for p in dest.iterdir() if not p.name.startswith(".")]
    if len(kids) == 1 and kids[0].is_dir():
        return kids[0]
    return dest


def scaffold_new_project(parent: Path, name: str) -> Path:
    dest = parent / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "README.md").write_text(f"# {name}\n\nCreated by mini-swe-rag.\n", encoding="utf-8")
    (dest / "src").mkdir(exist_ok=True)
    (dest / "src" / "__init__.py").write_text("", encoding="utf-8")
    (dest / "tests").mkdir(exist_ok=True)
    (dest / "tests" / "test_smoke.py").write_text(
        "def test_smoke():\n    assert True\n", encoding="utf-8"
    )
    return dest


def render_portal_step(step: Step, idx: int, reasoning: str | None = None):
    cmd = step.command or "(no command)"
    icon = "✅" if "SUBMIT" in cmd.upper() else "🔧"
    st.markdown('<div class="portal-step">', unsafe_allow_html=True)
    st.markdown(f"**{icon} Step {idx}**")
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


# ---------- session defaults ----------
if "repo_path" not in st.session_state:
    st.session_state.repo_path = ""
    # Native launcher (launch_local.py) writes selected_path.json
    if SELECTED_FILE.exists():
        try:
            data = json.loads(SELECTED_FILE.read_text(encoding="utf-8"))
            p = Path(data.get("path", ""))
            if p.exists() and p.is_dir():
                st.session_state.repo_path = str(p.resolve())
        except Exception:
            pass
if "browse_path" not in st.session_state:
    if st.session_state.repo_path:
        st.session_state.browse_path = st.session_state.repo_path
    else:
        home = Path.home()
        st.session_state.browse_path = str(home if home.exists() else ROOT)
if "welcome_action" not in st.session_state:
    st.session_state.welcome_action = None  # open | clone | new | zip
if "show_terminal" not in st.session_state:
    st.session_state.show_terminal = False
if "term_history" not in st.session_state:
    st.session_state.term_history = []


def open_workspace(path: str | Path, name: str | None = None):
    p = Path(path)
    st.session_state.repo_path = str(p.resolve() if p.exists() else p)
    st.session_state.browse_path = st.session_state.repo_path
    st.session_state.welcome_action = None
    st.session_state.show_terminal = False
    save_recent(st.session_state.repo_path, name=name or p.name)


def close_workspace():
    st.session_state.repo_path = ""
    st.session_state.welcome_action = None
    st.session_state.show_terminal = False
    st.session_state.term_history = []


# =====================================================================
# WELCOME SCREEN (no workspace) — Antigravity-like
# =====================================================================
repo_path_str = (st.session_state.repo_path or "").strip()
repo_path = Path(repo_path_str) if repo_path_str else None
workspace_open = bool(repo_path and repo_path.exists() and repo_path.is_dir())

if not workspace_open:
    st.markdown('<div class="welcome-wrap">', unsafe_allow_html=True)
    st.markdown("## mini-swe-rag")
    st.caption("Agent workspace · open a folder to analyze & fix code")
    st.info(
        "**Native Open Folder (like a desktop IDE):** run locally with "
        "`python launch_local.py` or double-click `Open_Folder_and_Launch.bat`. "
        "That uses the real OS folder dialog, then starts this UI. "
        "In the browser alone, use path browse / Clone / Zip (cloud-safe)."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Primary actions (like Antigravity)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📂  Open Folder", type="primary", use_container_width=True, key="welcome_open"):
            st.session_state.welcome_action = "open"
            st.rerun()
    with c2:
        if st.button("📦  Clone Repository", use_container_width=True, key="welcome_clone"):
            st.session_state.welcome_action = "clone"
            st.rerun()

    c3, c4 = st.columns(2)
    with c3:
        if st.button("✨  New Project", use_container_width=True, key="welcome_new"):
            st.session_state.welcome_action = "new"
            st.rerun()
    with c4:
        if st.button("⬆️  Upload Zip", use_container_width=True, key="welcome_zip"):
            st.session_state.welcome_action = "zip"
            st.rerun()

    action = st.session_state.welcome_action

    # ----- Open Folder panel -----
    if action == "open":
        st.markdown("### Open Folder")
        st.caption("Enter a path or browse subfolders, then open it as the workspace.")
        jump = st.text_input("Folder path", value=st.session_state.browse_path, key="welcome_path")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("Go", use_container_width=True, key="w_go"):
                p = Path(jump.strip().strip('"'))
                if p.exists() and p.is_dir():
                    st.session_state.browse_path = str(p.resolve())
                    st.rerun()
                else:
                    st.error("Not a valid folder")
        with b2:
            if st.button("Up", use_container_width=True, key="w_up"):
                b = Path(st.session_state.browse_path)
                if b.parent != b:
                    st.session_state.browse_path = str(b.parent)
                    st.rerun()
        with b3:
            if st.button("Home", use_container_width=True, key="w_home"):
                st.session_state.browse_path = str(Path.home())
                st.rerun()
        with b4:
            if st.button("Cancel", use_container_width=True, key="w_cancel_open"):
                st.session_state.welcome_action = None
                st.rerun()

        browse = Path(st.session_state.browse_path)
        st.code(str(browse))
        dirs, files = list_dir_safe(browse)
        st.markdown("**Subfolders**")
        cols = st.columns(2)
        for i, d in enumerate(dirs[:40]):
            with cols[i % 2]:
                if st.button(f"📁 {d.name}", key=f"wdir_{i}", use_container_width=True):
                    st.session_state.browse_path = str(d.resolve())
                    st.rerun()
        if st.button("Open this folder", type="primary", use_container_width=True, key="w_open_confirm"):
            if browse.exists() and browse.is_dir():
                open_workspace(browse)
                st.rerun()
            else:
                st.error("Folder does not exist")

    # ----- Clone panel -----
    elif action == "clone":
        st.markdown("### Clone Repository")
        url = st.text_input("Git URL", placeholder="https://github.com/org/repo.git", key="w_git_url")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Clone & Open", type="primary", use_container_width=True, key="w_clone_go"):
                if not (url or "").strip():
                    st.error("Paste a repository URL")
                else:
                    try:
                        with st.spinner("Cloning…"):
                            dest = clone_git_repo(url.strip())
                        open_workspace(dest)
                        st.rerun()
                    except FileNotFoundError:
                        st.error("Git is not installed or not on PATH")
                    except subprocess.CalledProcessError as e:
                        st.error((e.stderr or str(e))[:600])
                    except Exception as e:
                        st.error(str(e))
        with b2:
            if st.button("Cancel", use_container_width=True, key="w_cancel_clone"):
                st.session_state.welcome_action = None
                st.rerun()

    # ----- New Project panel -----
    elif action == "new":
        st.markdown("### New Project")
        parent = st.text_input("Parent folder", value=str(Path.home() / "Projects"), key="w_new_parent")
        name = st.text_input("Project name", value="my-app", key="w_new_name")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Create & Open", type="primary", use_container_width=True, key="w_new_go"):
                try:
                    parent_p = Path(parent.strip().strip('"'))
                    parent_p.mkdir(parents=True, exist_ok=True)
                    dest = scaffold_new_project(parent_p, name.strip() or "my-app")
                    open_workspace(dest)
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        with b2:
            if st.button("Cancel", use_container_width=True, key="w_cancel_new"):
                st.session_state.welcome_action = None
                st.rerun()

    # ----- Zip panel -----
    elif action == "zip":
        st.markdown("### Upload Zip")
        up = st.file_uploader("Project .zip", type=["zip"], key="w_zip")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Extract & Open", type="primary", use_container_width=True, key="w_zip_go"):
                if up is None:
                    st.error("Choose a zip file")
                else:
                    try:
                        dest = extract_zip(up)
                        open_workspace(dest)
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
        with b2:
            if st.button("Cancel", use_container_width=True, key="w_cancel_zip"):
                st.session_state.welcome_action = None
                st.rerun()

    # Recent workspaces
    st.markdown("---")
    st.markdown("#### Workspaces")
    recents = load_recents()
    if not recents:
        st.caption("No recent workspaces yet. Open a folder to get started.")
    for i, r in enumerate(recents[:8]):
        label = f"**{r.get('name', 'project')}**  \n`{r.get('path', '')}`"
        if st.button(label, key=f"recent_{i}", use_container_width=True):
            p = Path(r.get("path", ""))
            if p.exists() and p.is_dir():
                open_workspace(p, name=r.get("name"))
                st.rerun()
            else:
                st.warning("That folder no longer exists.")

    st.stop()


# =====================================================================
# WORKSPACE OPEN — toolbar + Fixing Portal
# =====================================================================
# Top toolbar (Antigravity-like primary options)
t1, t2, t3, t4, t5 = st.columns([1.2, 1.2, 1.2, 1.2, 2.5])
with t1:
    if st.button("Close Folder", use_container_width=True, key="tb_close"):
        close_workspace()
        st.rerun()
with t2:
    if st.button("Open Folder", use_container_width=True, key="tb_open"):
        close_workspace()
        st.session_state.welcome_action = "open"
        st.rerun()
with t3:
    if st.button("Clone Repo", use_container_width=True, key="tb_clone"):
        close_workspace()
        st.session_state.welcome_action = "clone"
        st.rerun()
with t4:
    if st.button("New Terminal", use_container_width=True, key="tb_term"):
        st.session_state.show_terminal = not st.session_state.show_terminal
        st.rerun()
with t5:
    st.caption(f"Workspace: `{repo_path}`")

# Settings row
with st.expander("Agent settings", expanded=False):
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        run_mode = st.selectbox("Mode", ["Issue Fix", "Task"], key="run_mode")
    with s2:
        provider = st.selectbox("Provider", ["nvidia", "azure", "openai", "mock"], key="provider")
    with s3:
        model_name = st.text_input("Model", value=os.getenv("MSWEA_MODEL_NAME", "mistralai/mistral-medium-3.5-128b"))
    with s4:
        max_steps = st.number_input("Max steps", 5, 50, 20)
    s5, s6, s7 = st.columns(3)
    with s5:
        temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
    with s6:
        use_deep = st.checkbox("Deep plan", value=False)
    with s7:
        use_docker = st.checkbox("Docker", value=False)
    max_tokens = 16384
    if st.button("Clear caches"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Caches cleared")

# New Terminal panel
if st.session_state.show_terminal:
    st.markdown("#### Terminal")
    st.caption(f"cwd = `{repo_path}`  · runs a single command in the workspace")
    cmd = st.text_input("Command", value="pytest -q", key="term_cmd")
    if st.button("Run command", key="term_run"):
        try:
            r = subprocess.run(
                cmd, shell=True, cwd=str(repo_path),
                capture_output=True, text=True, timeout=120,
            )
            out = (r.stdout or "") + (r.stderr or "")
            st.session_state.term_history.append({"cmd": cmd, "out": out, "code": r.returncode})
        except Exception as e:
            st.session_state.term_history.append({"cmd": cmd, "out": str(e), "code": -1})
    for h in reversed(st.session_state.term_history[-5:]):
        st.markdown(
            f'<div class="term-box">$ {h["cmd"]}\n{h["out"]}\n[exit {h["code"]}]</div>',
            unsafe_allow_html=True,
        )
    st.divider()

# Issue / task
if run_mode == "Issue Fix":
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
    st.markdown("#### Context")
    st.success(f"`{repo_path.name}`")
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
            st.markdown(f'<div class="code-box">{read_file_preview(str(f))}</div>', unsafe_allow_html=True)
            shown += 1
    if shown == 0:
        dirs, files = list_dir_safe(repo_path)
        st.write(", ".join([d.name + "/" for d in dirs[:12]] + [f.name for f in files[:12]]))
    summary_slot = st.empty()
    plan_slot = st.empty()

with right:
    st.markdown("#### Fixing Portal")
    portal_status = st.empty()
    portal_feed = st.container()
    portal_final = st.empty()

if not run_btn:
    with right:
        portal_status.info("Describe the issue, then **Run Fixing Portal**.")
    st.stop()

if not issue_or_task.strip():
    st.error("Provide an issue or task.")
    st.stop()

issue_mode = run_mode == "Issue Fix"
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
    env = create_env(use_docker, repo_path, "python:3.12-slim", 60)

    if use_deep:
        with left:
            with plan_slot.container():
                st.markdown("**Plan**")
                plan = create_plan_with_deepagents(issue_text or task, model=model_name)
                for i, t in enumerate(plan.get("todos") or [], 1):
                    st.markdown(f"{i}. {t}")
                todos_txt = "\n".join(f"{i}. {t}" for i, t in enumerate(plan.get("todos") or [], 1))
                task = f"{task}\n\n## Suggested plan\n{todos_txt}\n"

    config = AgentConfig(max_steps=int(max_steps), issue_mode=issue_mode, issue_text=issue_text)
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
        time.sleep(0.05)
    else:
        with right:
            portal_status.warning("Reached max steps")

    submitted = final_answer or any("SUBMIT" in (s.command or "").upper() for s in agent.trajectory)
    with right:
        if submitted:
            portal_final.success("Agent submitted – done.")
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
