"""Minimal payment ledger – intentionally buggy (not idempotent)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Charge:
    charge_id: str
    amount_cents: int
    status: str  # authorized | captured | failed
    idempotency_key: Optional[str] = None


class Ledger:
    def __init__(self) -> None:
        self._charges: Dict[str, Charge] = {}
        self._by_idem: Dict[str, str] = {}
        self._seq = 0

    def capture(self, amount_cents: int, idempotency_key: Optional[str] = None) -> Charge:
        """
        Capture a payment.
        BUG: ignores idempotency_key and always creates a new charge.
        """
        self._seq += 1
        cid = f"ch_{self._seq}"
        charge = Charge(charge_id=cid, amount_cents=amount_cents, status="captured",
                        idempotency_key=idempotency_key)
        self._charges[cid] = charge
        # BUG: should have returned existing charge when key already seen
        if idempotency_key:
            self._by_idem[idempotency_key] = cid
        return charge

    def get(self, charge_id: str) -> Optional[Charge]:
        return self._charges.get(charge_id)

    def count(self) -> int:
        return len(self._charges)
