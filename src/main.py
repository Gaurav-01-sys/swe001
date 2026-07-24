#!/usr/bin/env python3
"""
Entry point for mini-swe-rag.

Primary LLM: NVIDIA AI Endpoints (mistralai/mistral-medium-3.5-128b)
Supports: issue-fixing mode, Docker sandbox, Azure OpenAI, offline mock.

Examples
--------
# Offline demo
python -m src.main --mock "List files and create hello.py"

# Normal task with NVIDIA
python -m src.main "Add a README to this project"

# Fix an issue inside a repository
python -m src.main --repo /path/to/myrepo --issue "The login form crashes when email is empty"

# Fix issue from a file + Docker sandbox
python -m src.main --repo ./myrepo --issue-file issue.md --docker

# Azure
python -m src.main --provider azure --repo ./myrepo --issue "..."
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running as python -m src.main or python src/main.py
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Auto-load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.agent import MiniSWERAGAgent, AgentConfig
from src.rag import SimpleRAG
from src.environment import LocalEnvironment, DockerEnvironment
from src.deep_plan import create_plan_with_deepagents, deepagents_available
from src.model import (
    MockModel,
    NVIDIAChatModel,
    AzureOpenAIModel,
    OpenAICompatibleModel,
)


def build_rag(docs_dirs: list[Path]) -> SimpleRAG:
    rag = SimpleRAG()
    total = 0
    for d in docs_dirs:
        if d.exists():
            print(f"Indexing documents from {d} ...")
            before = len(rag.documents)
            rag.add_directory(d)
            added = len(rag.documents) - before
            total += added
            print(f"  +{added} chunks")
    if total == 0:
        print("Warning: no documents indexed – RAG will be empty.")
        rag.documents = ["(empty knowledge base)"]
        rag.doc_ids = ["empty"]
    rag.build()
    print(f"Total indexed chunks: {len(rag.documents)}\n")
    return rag


def create_model(args) -> object:
    if args.mock:
        print("Using MockModel (offline demo)\n")
        return MockModel()

    provider = (args.provider or "nvidia").lower()

    if provider in ("nvidia", "nv", "nim"):
        try:
            model = NVIDIAChatModel(
                model=args.model or "mistralai/mistral-medium-3.5-128b",
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
            )
            print(f"Using NVIDIA ChatNVIDIA  model={model.model_name}\n")
            return model
        except (ImportError, ValueError) as e:
            print(f"NVIDIA model unavailable: {e}")
            print("Falling back to MockModel. Set NVIDIA_API_KEY or use --mock.\n")
            return MockModel()

    if provider in ("azure", "azure-openai"):
        try:
            model = AzureOpenAIModel(
                deployment=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            print(f"Using Azure OpenAI  deployment={model.deployment}\n")
            return model
        except (ImportError, ValueError) as e:
            print(f"Azure OpenAI unavailable: {e}")
            print("Falling back to MockModel.\n")
            return MockModel()

    try:
        model = OpenAICompatibleModel(
            model_name=args.model or "gpt-4o-mini",
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        print(f"Using OpenAI-compatible  model={model.model_name}  base={args.base_url}\n")
        return model
    except ValueError as e:
        print(f"OpenAI-compatible model unavailable: {e}")
        print("Falling back to MockModel.\n")
        return MockModel()


def create_environment(args, repo_path: Path):
    if args.docker:
        image = args.docker_image or "python:3.12-slim"
        print(f"Using DockerEnvironment  image={image}  mount={repo_path}\n")
        return DockerEnvironment(
            image=image,
            cwd=str(repo_path.resolve()),
            timeout=args.timeout,
        )
    else:
        print(f"Using LocalEnvironment  cwd={repo_path}\n")
        return LocalEnvironment(cwd=str(repo_path), timeout=args.timeout)


def main():
    parser = argparse.ArgumentParser(
        description="mini-swe-rag – simple RAG + mini-SWE-agent style coding / issue-fixing agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "task",
        nargs="?",
        default=None,
        help="Task description (optional if --issue / --issue-file is used)",
    )

    # Issue-fixing mode
    parser.add_argument("--repo", default=None, help="Path to the target repository / codebase")
    parser.add_argument("--issue", default=None, help="Issue description text")
    parser.add_argument("--issue-file", default=None, help="Path to a file containing the issue description")

    # Environment
    parser.add_argument("--docker", action="store_true", help="Run all commands inside Docker")
    parser.add_argument("--docker-image", default="python:3.12-slim", help="Docker image to use")
    parser.add_argument("--timeout", type=int, default=60, help="Command timeout in seconds")

    # Model
    parser.add_argument(
        "--provider",
        default=os.getenv("MSWEA_PROVIDER", "nvidia"),
        choices=["nvidia", "nv", "nim", "azure", "azure-openai", "openai", "openrouter"],
        help="LLM provider (default: nvidia)",
    )
    parser.add_argument("--model", default=os.getenv("MSWEA_MODEL_NAME"), help="Model / deployment name")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--mock", action="store_true", help="Force offline MockModel")

    # Agent
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--docs", default=None, help="Extra documentation directory to index for RAG")
    parser.add_argument("--deep-plan", action="store_true",
                        help="Use Deep Agents (if installed) to create a structured plan before fixing")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Resolve repository path
    # ------------------------------------------------------------------
    if args.repo:
        repo_path = Path(args.repo).resolve()
        if not repo_path.exists():
            print(f"Error: --repo path does not exist: {repo_path}")
            sys.exit(1)
    else:
        repo_path = ROOT

    # ------------------------------------------------------------------
    # Resolve the task / issue text
    # ------------------------------------------------------------------
    issue_text = ""
    if args.issue_file:
        issue_path = Path(args.issue_file)
        if not issue_path.exists():
            print(f"Error: --issue-file not found: {issue_path}")
            sys.exit(1)
        issue_text = issue_path.read_text(encoding="utf-8")
    elif args.issue:
        issue_text = args.issue

    if issue_text:
        task = f"Fix the following issue in the repository at {repo_path}:\n\n{issue_text}"
        issue_mode = True
    elif args.task:
        task = args.task
        issue_mode = False
    else:
        task = "List the files in the current directory and create a simple hello.py that prints a greeting."
        issue_mode = False

    # ------------------------------------------------------------------
    # Build RAG (sample docs + the target repo itself)
    # ------------------------------------------------------------------
    docs_dirs = [ROOT / "data" / "sample_docs"]
    if args.docs:
        docs_dirs.append(Path(args.docs))
    # Also index the target repo so the agent has code context via RAG
    if repo_path != ROOT and repo_path.exists():
        docs_dirs.append(repo_path)

    rag = build_rag(docs_dirs)
    env = create_environment(args, repo_path)
    model = create_model(args)

    # Optional Deep Agents planning layer
    if args.deep_plan:
        print("── Deep plan ──")
        if deepagents_available():
            print("Using Deep Agents to produce a structured plan…")
        else:
            print("deepagents not installed – using built-in fallback plan.")
            print("Install with:  pip install deepagents")
        plan = create_plan_with_deepagents(issue_text or task, model=args.model)
        print(f"Backend: {plan.get('backend')}")
        print(f"Summary: {plan.get('plan_text', '')[:500]}")
        print("Todos:")
        for i, t in enumerate(plan.get("todos") or [], 1):
            print(f"  {i}. {t}")
        print()
        # Enrich the task with the plan so the mini agent sees it
        todos_txt = "\n".join(f"{i}. {t}" for i, t in enumerate(plan.get("todos") or [], 1))
        task = (
            f"{task}\n\n"
            f"## Suggested plan (follow or adapt as needed)\n{todos_txt}\n"
        )
        if issue_mode and issue_text:
            # also put plan into issue context
            pass

    config = AgentConfig(
        max_steps=args.max_steps,
        issue_mode=issue_mode,
        issue_text=issue_text,
    )

    agent = MiniSWERAGAgent(
        model=model,
        environment=env,
        rag=rag,
        config=config,
    )
    agent.run(task, verbose=True)


if __name__ == "__main__":
    main()
