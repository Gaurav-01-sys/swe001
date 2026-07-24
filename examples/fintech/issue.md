## FinTech issue: double charge on retry

Customers are sometimes double-charged when the client retries a failed HTTP
request after a successful capture. The capture endpoint is not idempotent.

### Expected
Calling `Ledger.capture(amount, idempotency_key=K)` twice with the same K
must return the same charge and must not create a second ledger entry.

### Actual
Each call creates a new charge (`ch_1`, `ch_2`, ...).

### Acceptance
- `test_idempotent_capture` passes
- Existing `test_capture_basic` still passes
- No secrets / card data logged
