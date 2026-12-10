"""When to call: eligibility filters + priority score -> today's call queue (plan §7.1)."""
from __future__ import annotations

from datetime import datetime, time

from app import config
from app.db import Store


def parse_window(window: str) -> tuple[time, time]:
    a, b = window.split("-")
    return (datetime.strptime(a.strip(), "%H:%M").time(), datetime.strptime(b.strip(), "%H:%M").time())


def in_window(window: str, now: time) -> bool:
    start, end = parse_window(window)
    return start <= now < end


class CallPlanner:
    def __init__(self, store: Store):
        self.store = store

    def assess(self, r: dict, now: time | None = None) -> dict:
        """Eligibility and priority for one retailer, with a human-readable reason."""
        now = now or datetime.now().time()
        history = self.store.history(r["Retailer_ID"])
        freq = float(r["Purchase_Frequency_Days"]) or 30.0
        days_since = min((h["Days_Since_Last_Order"] for h in history), default=0)
        due_ratio = days_since / freq
        max_value = max(x["Typical_Order_Value_INR"] for x in self.store.retailers()) or 1
        value = r["Typical_Order_Value_INR"] / max_value
        seg_w = config.SEGMENT_WEIGHT.get(r["Retailer_Segment"], 0.7)
        opportunity = 0 if r["Cross_Sell_Opportunity"] == "No clear opportunity" else 1
        priority = 0.5 * min(due_ratio, 2) / 2 + 0.25 * value + 0.15 * seg_w + 0.10 * opportunity

        blocked, reasons = None, []
        if str(r["Do_Not_Call_Flag"]).strip().lower() == "yes":
            blocked = "Do-not-call flag is set - never call"
        elif self.store.count_orders_today(r["Retailer_ID"]):
            blocked = "Already ordered today"
        pending_cb = [e for e in self.store.events(kind="callback") if e["retailer_id"] == r["Retailer_ID"]]

        if due_ratio >= config.DUE_THRESHOLD:
            reasons.append(f"due: last order {days_since}d ago vs {int(freq)}d cycle")
        else:
            reasons.append(f"not yet due ({days_since}d of {int(freq)}d cycle)")
        if opportunity:
            reasons.append(f"opportunity: {r['Cross_Sell_Opportunity']}")
        window_ok = in_window(r["Preferred_Calling_Window"], now)
        return {
            "retailer_id": r["Retailer_ID"], "name": r["Retailer_Name"], "city": r["City"],
            "language": r["Preferred_Language"], "segment": r["Retailer_Segment"],
            "window": r["Preferred_Calling_Window"], "in_window_now": window_ok,
            "due_ratio": round(due_ratio, 2), "priority": round(priority, 3),
            "eligible": blocked is None and due_ratio >= config.DUE_THRESHOLD,
            "blocked_reason": blocked, "pending_callback": bool(pending_cb),
            "reason": "; ".join(reasons),
        }

    def queue(self, now: time | None = None, include_all: bool = False) -> list[dict]:
        rows = [self.assess(r, now) for r in self.store.retailers()]
        if not include_all:
            rows = [x for x in rows if x["eligible"]]
        # Callbacks first, then retailers whose window is open now, then by priority
        rows.sort(key=lambda x: (not x["pending_callback"], not x["in_window_now"], -x["priority"]))
        return rows
