"""Per-call state: the finite-state machine, the order cart and the transcript.

The LLM never holds the order in its head: the cart lives here and only tools change
it. Every cart change invalidates the last read-back, so `confirm_order` is possible
only right after the retailer has heard the current order (covers CS04 and CS17).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class State(str, Enum):
    GREETING = "GREETING"            # identity not yet confirmed: no history may be disclosed
    ORDERING = "ORDERING"            # discovery, recommendations, building the cart
    READ_BACK = "READ_BACK"          # full order read back; waiting for an explicit yes
    CONFIRMED = "CONFIRMED"          # order written; wrap up
    WRONG_PERSON = "WRONG_PERSON"    # identity failed: apologise and end
    CLOSED = "CLOSED"


ALL_TOOLS = ["add_item", "check_stock", "confirm_identity", "confirm_order", "end_call", "escalate_to_human",
             "get_recommendations", "log_complaint", "read_back_order", "record_market_insight", "remove_item",
             "schedule_callback", "search_products", "set_do_not_call", "update_item"]

# State-aware tool masking (plan §8.1a). The tool LIST sent to the model never changes,
# which keeps the prompt cache warm; this map is enforced by the dispatcher instead.
_ORDER_TOOLS = {"add_item", "check_stock", "get_recommendations", "search_products", "update_item", "remove_item",
                "read_back_order"}
_ALWAYS = {"end_call", "escalate_to_human", "schedule_callback", "set_do_not_call"}
ALLOWED_TOOLS_BY_STATE: dict[State, set[str]] = {
    State.GREETING: {"confirm_identity"} | _ALWAYS,
    State.ORDERING: _ORDER_TOOLS | _ALWAYS | {"log_complaint", "record_market_insight"},
    State.READ_BACK: _ORDER_TOOLS | _ALWAYS | {"confirm_order", "log_complaint", "record_market_insight"},
    State.CONFIRMED: _ALWAYS | {"log_complaint", "record_market_insight"},
    State.WRONG_PERSON: {"end_call"},
    State.CLOSED: set(),
}


@dataclass
class CartLine:
    sku_id: str
    product: str
    qty_units: int
    unit: str
    unit_price_inr: float
    source: str
    retailer_phrase: str = ""

    @property
    def value(self) -> float:
        return round(self.qty_units * self.unit_price_inr, 2)

    def as_dict(self) -> dict:
        return {"sku_id": self.sku_id, "product": self.product, "qty_units": self.qty_units, "unit": self.unit,
                "unit_price_inr": self.unit_price_inr, "line_value_inr": self.value, "source": self.source}


@dataclass
class CallSession:
    retailer_id: str
    retailer: dict
    language: str                                 # BCP-47 code currently in use
    call_id: str = field(default_factory=lambda: f"CALL-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}")
    state: State = State.GREETING
    identity_confirmed: bool = False
    cart: dict[str, CartLine] = field(default_factory=dict)
    readback_valid: bool = False
    readback_snapshot: dict[str, int] = field(default_factory=dict)
    cross_sell_offered: bool = False
    unclear_turns: int = 0
    order: dict | None = None
    outcome: str | None = None
    events: list[dict] = field(default_factory=list)       # what the dashboard shows
    transcript: list[dict] = field(default_factory=list)   # {"role": "agent"|"retailer"|"system", "text": ...}
    confirmed_large: set = field(default_factory=set)   # (sku_id, qty) pairs already read back once
    status_cb: Any =field(default=None, repr=False, compare=False)  # async (str) -> None; backend retry notices for the UI
    messages: list[dict] = field(default_factory=list)     # Claude history - append-only, never edited
    gemini_contents: list = field(default_factory=list)    # Gemini history - append-only, never edited
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # ---------------------------------------------------------------- state machine
    def allowed(self, tool: str) -> bool:
        return tool in ALLOWED_TOOLS_BY_STATE[self.state]

    def cart_changed(self) -> None:
        """Any edit after a read-back means the retailer has not heard the current order."""
        self.readback_valid = False
        if self.state == State.READ_BACK:
            self.state = State.ORDERING

    def cart_total(self) -> float:
        return round(sum(l.value for l in self.cart.values()), 2)

    def cart_view(self) -> list[dict]:
        return [l.as_dict() for l in self.cart.values()]

    def state_hint(self) -> str:
        """Short per-turn note appended at the END of each user message (never in the system prompt)."""
        allowed = sorted(ALLOWED_TOOLS_BY_STATE[self.state])
        cart = ", ".join(f"{l.product} x{l.qty_units}" for l in self.cart.values()) or "empty"
        parts = [f"STATE={self.state.value}", f"allowed_tools={','.join(allowed)}",
                 f"cart=[{cart}] total=₹{self.cart_total():g}",
                 f"readback_valid={str(self.readback_valid).lower()}",
                 f"cross_sell_offered={str(self.cross_sell_offered).lower()}",
                 f"language={self.language}"]
        if self.unclear_turns >= 2:
            parts.append("NOTE: speech unclear twice - offer a callback or a human instead of guessing")
        return "<call_state>" + " | ".join(parts) + "</call_state>"

    def snapshot(self) -> dict:
        """Everything the dashboard needs after each turn."""
        return {"call_id": self.call_id, "retailer_id": self.retailer_id, "state": self.state.value,
                "language": self.language, "identity_confirmed": self.identity_confirmed,
                "cart": self.cart_view(), "total_inr": self.cart_total(), "readback_valid": self.readback_valid,
                "events": self.events, "order": self.order, "outcome": self.outcome}
