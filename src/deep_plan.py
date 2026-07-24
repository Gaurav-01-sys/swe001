"""
Optional Deep Agents planning layer.

If `deepagents` is installed, we can use it as a high-level planner.
The actual code edits still go through mini-swe-rag (bash + RAG).

Use case:
  Deep Agents  →  structured plan (todos)
  mini-swe-rag →  execute each coding step with full visibility
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional


def deepagents_available() -> bool:
    try:
        import deepagents  # noqa: F401
        return True
    except ImportError:
        return False


def create_plan_with_deepagents(
    issue: str,
    repo_summary: str = "",
    model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Ask Deep Agents to produce a structured fix plan.
    Returns a dict with keys: plan_text, todos (list of strings), raw.
    Falls back to a simple heuristic plan if deepagents is not installed.
    """
    if not deepagents_available():
        return _fallback_plan(issue)

    from deepagents import create_deep_agent

    # Prefer NVIDIA via env if the user is already using it; otherwise let
    # deepagents use whatever model string is passed.
    model_name = model or os.getenv("MSWEA_MODEL_NAME") or "mistralai/mistral-medium-3.5-128b"

    system = (
        "You are a senior software engineer. Given a repository issue, "
        "produce a short, actionable plan to fix it. "
        "Reply with a JSON object only, of the form:\n"
        '{ "summary": "...", "todos": ["step 1", "step 2", ...] }\n'
        "Each todo should be a concrete, shell-level or code-edit step."
    )

    user = f"Issue:\n{issue}\n"
    if repo_summary:
        user += f"\nRepo context:\n{repo_summary[:3000]}\n"

    try:
        agent = create_deep_agent(
            model=model_name,
            system_prompt=system,
        )
        result = agent.invoke({"messages": [{"role": "user", "content": user}]})

        # Extract last AI message content
        content = ""
        messages = result.get("messages") if isinstance(result, dict) else None
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None) or (last.get("content") if isinstance(last, dict) else str(last))
        else:
            content = str(result)

        # Try to parse JSON from the reply
        todos = []
        summary = content
        try:
            # find first { ... }
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(content[start:end])
                summary = data.get("summary", summary)
                todos = data.get("todos", [])
        except Exception:
            # fallback: split lines that look like steps
            todos = [ln.strip("- ").strip() for ln in content.splitlines() if ln.strip().startswith(("-", "1", "2", "3"))]

        return {
            "plan_text": summary,
            "todos": todos or ["Explore the repo", "Reproduce the issue", "Implement minimal fix", "Run tests", "Submit"],
            "raw": content,
            "backend": "deepagents",
        }
    except Exception as e:
        plan = _fallback_plan(issue)
        plan["error"] = str(e)
        return plan


def _fallback_plan(issue: str) -> dict[str, Any]:
    """Simple plan when deepagents is not available."""
    return {
        "plan_text": "Standard SWE fix plan (deepagents not installed).",
        "todos": [
            "Explore repository structure (ls, find, git status)",
            "Locate relevant source and tests related to the issue",
            "Reproduce or understand the failure",
            "Implement the minimal fix",
            "Run the relevant tests",
            "Iterate until tests pass",
            "Submit",
        ],
        "raw": None,
        "backend": "fallback",
        "issue_preview": issue[:200],
    }
