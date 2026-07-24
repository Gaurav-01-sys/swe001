# Industry use case: FinTech payments (idempotent capture)

## Scenario
A payment ledger double-charges customers when the client retries after a
successful capture. The `capture` API ignores idempotency keys.

## Files
- `payments/ledger.py` – buggy ledger
- `tests/test_ledger.py` – includes a failing idempotency test
- `issue.md` – issue description for the agent

## Run the agent on this issue

From the **project root** (`mini-swe-rag/`):

```bash
# 1. See the failing test
cd examples/fintech
python -m pytest tests/ -v
cd ../..

# 2. Let the agent fix it (NVIDIA model from .env)
python -m src.main \
  --repo examples/fintech \
  --issue-file examples/fintech/issue.md \
  --max-steps 20

# 3. Optional: plan first with Deep Agents, then fix
python -m src.main \
  --repo examples/fintech \
  --issue-file examples/fintech/issue.md \
  --deep-plan \
  --max-steps 20
```

Or use the UI (`streamlit run ui/app.py`):
- Mode: **Issue Fix**
- Repo path: `examples/fintech` (absolute path recommended on Windows)
- Paste contents of `issue.md`
- Run Agent

## Why this is a good industry demo
- Real payment concern (double charge / idempotency)
- Clear failing test the agent can run
- Domain rules in RAG (`data/sample_docs/fintech_payments.md`)
- Optional Deep Agents planning for multi-step reasoning
- Safe: no real money, no card data
