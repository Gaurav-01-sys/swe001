"""Tests that expose the double-charge bug."""
from payments.ledger import Ledger


def test_capture_basic():
    led = Ledger()
    c = led.capture(1000)
    assert c.status == "captured"
    assert c.amount_cents == 1000
    assert led.count() == 1


def test_idempotent_capture():
    """Same idempotency key must not create a second charge."""
    led = Ledger()
    c1 = led.capture(2500, idempotency_key="idem_abc")
    c2 = led.capture(2500, idempotency_key="idem_abc")
    assert c1.charge_id == c2.charge_id, "expected same charge on retry"
    assert led.count() == 1, "duplicate charge created – not idempotent"
