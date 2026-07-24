# Patterns for Mini Software Engineering Agents

## Agent Loop (inspired by mini-SWE-agent)
1. Receive task / observation
2. Retrieve relevant context (RAG)
3. Ask LLM for next bash command or code edit
4. Execute the command independently (subprocess)
5. Append output to history
6. Repeat until done or max steps

## Action Format
Agents should output actions inside triple backticks:
```bash
ls -la
```

Or for Python:
```python
print("hello")
```

## Stopping Conditions
- Emit a special "submit" or "done" command when the task is complete
- Reach maximum number of steps
- Detect repeated failures

## RAG Integration
Before each LLM call, retrieve top-k relevant documents from a local knowledge base
(code files, documentation, previous successful trajectories) and inject them into the prompt.
This dramatically improves performance on domain-specific or large-codebase tasks.
