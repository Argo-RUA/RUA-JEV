"""
Formatting of the System-0 execution receipt that is fed back into the next prompt.
"""
from __future__ import annotations

from typing import Any, Dict, List

from onepass_demo.action_schema import SlotReceipt


def format_receipt_text(
    prev_guard_reason: str,
    prev_effective_m: int,
    prev_requested_len: int,
    receipts: List[SlotReceipt],
    proprio: Dict[str, Any],
) -> str:
    """
    Compact execution receipt (previous block status, per-slot outcome, proprioception)
    inserted into the prompt at the next block decision.
    """
    eef = [round(float(x), 3) for x in proprio["eef_world"]]
    grip = round(float(proprio["grip_cm"]), 2)
    rpy = [round(float(x), 2) for x in proprio["base_rpy"]]
    if not receipts:
        return f"state: init | eef={eef} rpy={rpy} grip_cm={grip}"
    parts = []
    for r in receipts:
        parts.append(
            f"s{r.slot_idx + 1}:{r.op}({r.guard_reason},err={r.pos_err_cm:.1f}cm,grip={r.end_grip_cm:.2f}cm)"
        )
    return (
        f"prev_block: m={prev_effective_m}/{prev_requested_len} status={prev_guard_reason} "
        f"[{'; '.join(parts)}] | eef={eef} rpy={rpy} grip_cm={grip}"
    )
