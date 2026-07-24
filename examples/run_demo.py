#!/usr/bin/env python3
"""
Quick offline demo of mini-swe-rag.
Run from the project root:
    python examples/run_demo.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import MiniSWERAGAgent, SimpleRAG, LocalEnvironment, MockModel, AgentConfig


def main():
    # 1. Build a tiny knowledge base
    rag = SimpleRAG()
    docs_dir = ROOT / "data" / "sample_docs"
    rag.add_directory(docs_dir)
    rag.build()
    print(f"RAG indexed {len(rag.documents)} chunks from {docs_dir}\n")

    # 2. Create the agent (fully offline)
    agent = MiniSWERAGAgent(
        model=MockModel(),
        environment=LocalEnvironment(cwd=str(ROOT)),
        rag=rag,
        config=AgentConfig(max_steps=6, top_k_rag=2),
    )

    # 3. Run a simple task
    task = (
        "First list the files in the current directory. "
        "Then create a file called hello.py that prints 'Hello from mini-swe-rag!'. "
        "Finally run that file."
    )
    agent.run(task, verbose=True)

    print("\n── Trajectory summary ──")
    for i, step in enumerate(agent.get_trajectory(), 1):
        cmd = step.command or "(no command)"
        print(f"Step {i}: {cmd[:60]}{'...' if len(cmd) > 60 else ''}")


if __name__ == "__main__":
    main()
