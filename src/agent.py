"""
Mini-SWE-RAG Agent

A deliberately tiny agent that combines:
1. The radical simplicity of mini-SWE-agent (linear history, bash-only, independent subprocesses)
2. A simple TF-IDF RAG layer that injects relevant knowledge before every LLM call

This is meant as a readable teaching / research baseline you can extend.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

from .environment import LocalEnvironment, DockerEnvironment, ExecutionResult
from .model import BaseModel
from .rag import SimpleRAG


SYSTEM_PROMPT = """You are an expert software engineering agent that fixes real bugs and implements features in codebases.

You solve tasks by running bash commands one at a time. You have full shell access.

## Core workflow for fixing issues
1. Explore the repository structure (ls, find, tree, git status, git log --oneline -10)
2. Locate relevant source files and tests (grep -r, find, git grep)
3. Read the failing tests or reproduce the bug
4. Understand the root cause by reading the relevant source
5. Make the smallest possible change that fixes the issue
6. Run the tests again
7. If tests still fail → analyze the new failure and iterate
8. When all relevant tests pass, create a summary and submit

## Output format (strict)
- Think briefly about what to do next.
- Then output exactly one bash command inside a fenced block:

```bash
your-command-here
```

- Do NOT output multiple commands in one step (chain with && if needed).
- Do NOT use interactive editors (vim, nano). Prefer sed, python, or cat with heredoc.
- Prefer non-destructive commands. Avoid rm -rf /, sudo, etc.

## When you are done
Only when the issue is fixed and tests pass, run:

```bash
echo SUBMIT
```

You may also create a patch first:
```bash
git diff > /tmp/fix.patch && echo SUBMIT
```

## Style
- Be concise.
- Always verify your changes with tests when possible.
- Make minimal diffs – do not refactor unrelated code.

## Scaffolding tools
When the task involves creating a new app, component, route, or repeated boilerplate:

1. First look for tools already in the repo:
   - `plopfile.js` → use Plop (`npx plop`)
   - `_templates/` or hygen config → use Hygen
   - Yeoman / cookiecutter already present → use those

2. Choose the right tool:
   - **In-repo repeated files** (components, routes, modules) → Plop or Hygen (preferred)
   - **Brand-new full application** → Yeoman (`yo`), Cookiecutter, or framework CLIs
   - **Python projects** → Cookiecutter

3. Plop quick path:
   ```bash
   npx plop
   npx plop <generator> -- --name Foo
   ```

4. Yeoman quick path:
   ```bash
   yo --version
   npm install -g generator-XYZ
   yo XYZ
   ```

5. After scaffolding, always inspect generated files (`ls`, `cat`, `git status`) then continue the normal implement/test cycle.
"""

ISSUE_FIX_PROMPT = """You are an expert software engineering agent specialized in fixing GitHub-style issues.

You are working inside a real code repository. Your goal is to resolve the given issue completely.

## Mandatory workflow
1. Start by exploring the repo: `ls -la`, `find . -name "*.py" | head`, `git status`, `git log --oneline -5`
2. Search for relevant code and tests related to the issue (use grep -rn, git grep)
3. Read the key files with `cat` or `head`/`tail`
4. Reproduce or understand the failure (run the relevant test command if known)
5. Implement the minimal fix
6. Re-run the tests
7. Iterate until the tests pass
8. When fixed, output a short summary of the change and then:

```bash
echo SUBMIT
```

## Rules
- One bash command per step (you may chain with && or ; )
- Never use interactive tools (vim, less, top, …)
- Prefer editing with python scripts, sed, or cat > file << 'EOF' ... EOF
- Keep changes minimal and focused on the issue
- Always try to run tests after making changes
- Relevant documentation from the knowledge base may be injected for you
- If large scaffolding is needed, prefer Plop/Hygen (in-repo) or Yeoman/Cookiecutter (new projects) over hand-written boilerplate

Current issue to fix:
"""


@dataclass
class Step:
    thought_and_action: str
    command: Optional[str]
    observation: str
    retrieved_context: str = ""


@dataclass
class AgentConfig:
    max_steps: int = 25
    top_k_rag: int = 4
    system_prompt: str = SYSTEM_PROMPT
    issue_mode: bool = False          # use the stronger ISSUE_FIX_PROMPT
    issue_text: str = ""              # the actual issue description


class MiniSWERAGAgent:
    """
    The agent loop is intentionally kept under ~100 lines of core logic
    so it stays as readable as the original mini-SWE-agent.
    """

    def __init__(
        self,
        model: BaseModel,
        environment: LocalEnvironment | DockerEnvironment,
        rag: SimpleRAG,
        config: Optional[AgentConfig] = None,
    ):
        self.model = model
        self.env = environment
        self.rag = rag
        self.config = config or AgentConfig()
        self.history: List[Dict[str, str]] = []
        self.trajectory: List[Step] = []

    def _extract_command(self, text: str) -> Optional[str]:
        """Pull the first ```bash ... ``` block (or plain ``` ... ```)."""
        # Prefer bash-fenced blocks
        match = re.search(r"```(?:bash|sh)?\s*\n(.*?)\n```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    def _build_messages(self, task: str, retrieved: str) -> List[Dict[str, str]]:
        # Choose the right system prompt
        if self.config.issue_mode and self.config.issue_text:
            system = ISSUE_FIX_PROMPT + self.config.issue_text
        else:
            system = self.config.system_prompt

        messages = [{"role": "system", "content": system}]

        # Inject RAG context as a system-level note
        if retrieved and retrieved != "No relevant documents found.":
            messages.append({
                "role": "system",
                "content": f"Relevant knowledge from the local documentation / codebase:\n\n{retrieved}"
            })

        # Linear history (mini-SWE-agent style)
        messages.extend(self.history)

        # Current task / observation (only on first turn we inject the task)
        if not self.history:
            messages.append({"role": "user", "content": f"Task: {task}"})

        return messages

    def run(self, task: str, verbose: bool = True) -> str:
        """
        Main agent loop.
        Returns the final observation or a summary.
        """
        self.history = []
        self.trajectory = []

        if verbose:
            print(f"\n{'='*60}")
            mode = "ISSUE-FIX MODE" if self.config.issue_mode else "TASK MODE"
            print(f"{mode}")
            print(f"TASK: {task[:300]}{'...' if len(task) > 300 else ''}")
            print(f"{'='*60}\n")

        observation = f"Task received: {task}"
        final_answer = ""

        for step_idx in range(self.config.max_steps):
            # 1. Retrieve relevant context
            query_for_rag = task if step_idx == 0 else observation
            retrieved = self.rag.format_context(query_for_rag, top_k=self.config.top_k_rag)

            if verbose and step_idx == 0:
                print("── RAG Context (first step) ──")
                print(retrieved[:800] + ("..." if len(retrieved) > 800 else ""))
                print()

            # 2. Build messages and call model
            if step_idx == 0:
                self.history.append({"role": "user", "content": f"Task: {task}"})
            else:
                self.history.append({"role": "user", "content": f"Observation:\n{observation}"})

            messages = self._build_messages(task, retrieved)

            # Prefer richer interface when available (NVIDIA returns reasoning_content)
            if hasattr(self.model, "complete_with_meta"):
                meta = self.model.complete_with_meta(messages)
                response = meta["content"]
                reasoning = meta.get("reasoning")
            else:
                response = self.model.complete(messages)
                reasoning = None

            # 3. Parse action
            command = self._extract_command(response)
            self.history.append({"role": "assistant", "content": response})

            if verbose:
                print(f"── Step {step_idx + 1} ──")
                if reasoning:
                    print("[reasoning]")
                    print(reasoning[:1200] + ("..." if len(reasoning) > 1200 else ""))
                    print()
                print(response)
                print()

            if command is None:
                observation = "No valid bash command found in the response. Please output a ```bash ... ``` block."
                self.trajectory.append(Step(response, None, observation, retrieved))
                continue

            # Special stop condition
            if "SUBMIT" in command.upper() or command.strip().upper() == "ECHO SUBMIT":
                final_answer = response
                self.trajectory.append(Step(response, command, "SUBMITTED", retrieved))
                if verbose:
                    print("Agent submitted – task finished.")
                break

            # 4. Execute independently (stateless)
            result: ExecutionResult = self.env.execute(command)
            observation = result.output

            self.trajectory.append(Step(response, command, observation, retrieved))

            if verbose:
                print(f"$ {command}")
                print(observation)
                print()

        else:
            if verbose:
                print("Reached max steps.")

        return final_answer or observation

    def get_trajectory(self) -> List[Step]:
        return self.trajectory
