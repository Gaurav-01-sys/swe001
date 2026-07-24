# LangChain Deep Agents – batteries-included agent harness

GitHub: https://github.com/langchain-ai/deepagents  
Docs: https://docs.langchain.com/oss/python/deepagents/overview

## What it is
Deep Agents is an **opinionated agent harness** built on LangChain + LangGraph.
It gives you a working agent out of the box with:

- **Planning** – `write_todos` tool, structured task lists
- **Filesystem** – `ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`, sandboxed `execute`
- **Subagents** – spawn isolated workers for subtasks via a `task` tool
- **Memory** – persistent context (e.g. AGENTS.md) across sessions
- **Human-in-the-loop** – approve/edit/reject tool calls
- Model-agnostic (any tool-calling LLM)

Install:
```bash
pip install deepagents
# or
uv add deepagents
```

Minimal usage:
```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="openai:gpt-4o",          # or any supported model string
    system_prompt="You are a coding assistant.",
)
result = agent.invoke({"messages": [{"role": "user", "content": "Fix the failing tests"}]})
```

## Deep Agents vs mini-swe-rag

| | mini-swe-rag | Deep Agents |
|---|--------------|-------------|
| Philosophy | Minimal, readable, bash-only | Batteries-included harness |
| Core loop | ~100 lines, linear history | LangGraph graph + middleware |
| Actions | Raw bash via subprocess/Docker | Filesystem tools + optional shell |
| Planning | Implicit in the prompt | Explicit `write_todos` |
| Subagents | None | Built-in task delegation |
| Best for | Transparent SWE fixes, teaching, FT/RL data | Long-horizon multi-step work, production agents |

## Recommended hybrid use case (the twist)

**Deep Agents = planner / orchestrator**  
**mini-swe-rag = specialized code-fixing worker**

1. Deep Agents receives a complex issue and produces a structured plan (todos).
2. Each concrete coding step is handed to mini-swe-rag (bash + RAG + issue-fix prompt).
3. Observations flow back; Deep Agents updates the plan or spawns another sub-task.
4. User sees both the high-level plan and the live bash trajectory.

This keeps mini-swe-rag’s simplicity and observability while gaining Deep Agents’ planning and delegation for hard multi-file issues.

## When to use which alone
- **Only mini-swe-rag** – quick fixes, learning, collecting clean trajectories, constrained environments
- **Only Deep Agents** – research agents, multi-tool workflows, long sessions with memory
- **Hybrid** – real GitHub issues that need both planning *and* precise shell-level edits
