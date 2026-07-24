# FinTech / Payments domain knowledge

## Common bug classes
- Idempotency failures (duplicate charges on retry)
- Webhook race conditions
- Currency / minor-unit mistakes
- Partial refund ledger imbalance
- Incorrect payment state machine

## Safe rules for agents
- Never log full PAN/CVV
- Use idempotency keys on charge/refund
- Money as integer minor units when possible
- Verify webhook signatures
- Run payment tests after every fix

## Example issue
Customers are double-charged when the client retries after a successful capture. Capture endpoint is not idempotent. Fix so same idempotency key returns original result without a second charge. Add tests.
