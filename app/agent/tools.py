"""Tool schemas and their deterministic implementations ("LLM talks, code decides").

Every rule that must hold sits here, not in the prompt: stock caps, MOQ, unit
clarification, read-back-before-confirm, the identity gate and pricing at the
distributor billing price. A failed check returns a structured error that tells the
model what to say or do next; the model can't bypass it.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from app import config
from app.agent.session import ALLOWED_TOOLS_BY_STATE, CallSession, CartLine, State
from app.db import Store
from app.logic.catalog import Catalog
from app.logic.recommender import Recommender
from app.logic.units import parse_quantity, volume_to_packs


def _tool(name: str, description: str, props: dict[str, Any]) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": sorted(props),
                             "additionalProperties": False}}


_S = {"type": "string"}
_SKU = {"type": "string", "description": "SKU_ID such as P001 (from search_products or the retailer context)"}
_PHRASE = {"type": "string", "description": "The retailer's own words for this quantity, verbatim (e.g. '500 ml ke pandrah', "
                                            "'2 boxes'). Use an empty string only when the retailer simply accepted your suggestion."}
_UNIT = {"type": "string", "enum": ["piece", "pack", "sachet", "litre", "kg", "box"],
         "description": "Unit the retailer used. 'litre'/'kg' = a volume to convert into packs; 'box' = box/peti/carton."}

# Sorted by name and never changed during a call: a stable tool block keeps the prompt cache valid.
TOOLS: list[dict] = sorted([
    _tool("confirm_identity", "Record whether the person on the phone is from the named shop. Call this as soon as they "
          "confirm or deny. Only after a 'yes' do you receive the retailer's purchase history and recommendations.",
          {"is_named_retailer": {"type": "boolean"}, "spoke_to": {**_S, "description": "Name or role they gave, or ''"}}),
    _tool("search_products", "Resolve what the retailer said into catalogue SKUs. Pass every speech-recognition "
          "alternative you were given. If status is 'ambiguous', ask the retailer to choose - never pick for them.",
          {"query": _S, "alternatives": {"type": "array", "items": _S}}),
    _tool("check_stock", "Check the retailer's own distributor stock for a SKU. Returns in-stock substitutes when short.",
          {"sku_id": _SKU, "quantity_wanted": {"type": "integer", "description": "0 if not known yet"}}),
    _tool("get_recommendations", "Replenishment suggestions (SKUs due, with suggested quantities) and, once the main "
          "order has items, at most one cross-sell. Call it after identity is confirmed and again after the main order.",
          {}),
    _tool("add_item", "Add a product to the order cart. Validates SKU, unit, quantity, MOQ and distributor stock. "
          "If you don't know the SKU_ID, pass sku_id '' and the retailer's product words in product_text - the tool "
          "resolves it (no need to call search_products first) and returns the options if it is ambiguous. The first "
          "successful add also returns the one cross-sell suggestion, so you don't need get_recommendations.",
          {"sku_id": {"type": "string", "description": "SKU_ID such as P001, or '' to resolve from product_text"},
           "product_text": {"type": "string", "description": "Retailer's words for the product, e.g. 'Parachute 500 ml'; "
                                                            "'' if sku_id is given"},
           "speech_alternatives": {"type": "array", "items": {"type": "string"},
                                   "description": "Other speech-recognition alternatives you were given, or []"},
           "quantity": {"type": "integer"}, "unit": _UNIT, "retailer_phrase": _PHRASE,
           "source": {"type": "string", "enum": ["retailer_request", "recommendation", "cross_sell", "substitute"]}}),
    _tool("update_item", "Change the quantity of a SKU already in the cart (e.g. retailer changes 10 to 15).",
          {"sku_id": _SKU, "quantity": {"type": "integer"}, "unit": _UNIT, "retailer_phrase": _PHRASE}),
    _tool("remove_item", "Remove a SKU from the cart.", {"sku_id": _SKU}),
    _tool("read_back_order", "Get the canonical order summary to read aloud, word for word, before asking for "
          "confirmation. Must be called again after any change.", {}),
    _tool("confirm_order", "Finalise the order after the retailer explicitly said yes to the latest read-back.",
          {"retailer_confirmation": {**_S, "description": "The retailer's exact words of confirmation"}}),
    _tool("schedule_callback", "Schedule a callback (retailer busy, wants a call later, or wants a sales rep to call).",
          {"when": {**_S, "description": "When the retailer asked, e.g. 'after 5 PM', 'kal subah', or '' if unspecified"},
           "reason": _S, "with_human": {"type": "boolean", "description": "true if a human sales rep should call"}}),
    _tool("escalate_to_human", "Hand the matter to a human sales representative (explicit request, discount or scheme "
          "request, anger, anything outside your authority).",
          {"reason": _S, "category": {"type": "string", "enum": ["human_request", "complaint", "discount_request",
                                                                 "unclear_speech", "anger", "other"]},
           "priority": {"type": "string", "enum": ["low", "normal", "high"]}}),
    _tool("log_complaint", "Record a complaint about a previous order or delivery (wrong quantity, damaged goods, "
          "late delivery). Automatically escalates to the distributor/sales rep.",
          {"description": _S, "related_to": {**_S, "description": "e.g. 'last order', SKU, date, or ''"}}),
    _tool("record_market_insight", "Save market intelligence the retailer mentions (competitor scheme, demand "
          "trend, price issue) - even when there is no order.",
          {"insight": _S, "competitor": {**_S, "description": "Competitor brand or ''"},
           "category": {"type": "string", "enum": ["competitor_promotion", "demand_signal", "pricing", "other"]}}),
    _tool("set_do_not_call", "The retailer asked never to be called again. Records the do-not-call preference.",
          {"reason": _S}),
    _tool("end_call", "End the call. Say your goodbye in the same reply. An unconfirmed cart is discarded.",
          {"outcome": {"type": "string", "enum": ["order_placed", "no_order", "callback_scheduled", "escalated",
                                                   "do_not_call", "wrong_number"]},
           "summary": {**_S, "description": "One-line summary of the call for the sales team"}}),
], key=lambda t: t["name"])


def _err(code: str, message: str, what_to_do: str, **extra) -> dict:
    return {"ok": False, "error": code, "message": message, "what_to_do": what_to_do, **extra}


class ToolExecutor:
    def __init__(self, store: Store, catalog: Catalog, recommender: Recommender):
        self.store, self.catalog, self.rec = store, catalog, recommender

    # ------------------------------------------------------------------ dispatch
    def run(self, s: CallSession, name: str, args: dict) -> dict:
        if name not in {t["name"] for t in TOOLS}:
            return _err("UNKNOWN_TOOL", f"No tool named {name}", "Use one of the listed tools.")
        if not s.allowed(name):
            hint = {State.GREETING: "Confirm the retailer's identity first (confirm_identity).",
                    State.ORDERING: "Call read_back_order and get an explicit yes before confirm_order.",
                    State.WRONG_PERSON: "Apologise and end the call without sharing any details.",
                    State.CONFIRMED: "The order is already confirmed; wrap up or handle the new request.",
                    State.CLOSED: "The call has ended."}.get(s.state, "")
            return _err("NOT_ALLOWED_IN_STATE", f"{name} is not allowed in state {s.state.value}", hint,
                        allowed_tools=sorted(ALLOWED_TOOLS_BY_STATE[s.state]))
        try:
            return getattr(self, f"t_{name}")(s, **args)
        except TypeError as e:  # malformed arguments
            return _err("BAD_ARGUMENTS", str(e), "Call the tool again with all required arguments.")

    def _event(self, s: CallSession, kind: str, payload: dict) -> dict:
        ev = self.store.add_event(s.call_id, s.retailer_id, kind, payload)
        s.events.append(ev)
        return ev

    def _stock(self, s: CallSession, sku: str) -> int:
        return int(self.store.stock(s.retailer["Distributor_ID"], sku)["Available_Stock_Units"])

    # ------------------------------------------------------------------ identity
    def t_confirm_identity(self, s: CallSession, is_named_retailer: bool, spoke_to: str) -> dict:
        if not is_named_retailer:
            s.state = State.WRONG_PERSON
            self._event(s, "wrong_number", {"spoke_to": spoke_to, "note": "contact needs verification"})
            return {"ok": True, "identity": "not_confirmed",
                    "what_to_do": "Do NOT mention any order history, products bought or business details. "
                                  "Apologise briefly, thank them, and end_call with outcome 'wrong_number'."}
        s.identity_confirmed = True
        s.state = State.ORDERING
        r = s.retailer
        history = [{"sku_id": h["SKU_ID"],
                    "product": f"{self.store.products[h['SKU_ID']]['Product_Name']} {self.store.products[h['SKU_ID']]['Pack_Size']}",
                    "last_qty": h["Last_Order_Quantity_Units"], "previous_qty": h["Previous_Order_Quantity_Units"],
                    "days_since": h["Days_Since_Last_Order"]}
                   for h in self.store.history(s.retailer_id)[:6]]
        due = [d for d in self.rec.due_skus(s.retailer_id) if d["pitch"]][:3]
        return {"ok": True, "identity": "confirmed",
                "retailer": {"name": r["Retailer_Name"], "city": r["City"], "outlet_type": r["Outlet_Type"],
                             "segment": r["Retailer_Segment"], "preferred_language": r["Preferred_Language"],
                             "preferred_brands": r["Preferred_Brands"], "buys_every_days": r["Purchase_Frequency_Days"],
                             "typical_order_value_inr": r["Typical_Order_Value_INR"]},
                "recent_purchases": history,
                "top_due_items": [{k: d[k] for k in ("sku_id", "product", "last_order_qty", "suggested_qty",
                                                     "available_stock", "why")} for d in due],
                "what_to_do": "You already have the due items - do NOT call get_recommendations now. Ask about their "
                              "stock first; anchor on what they bought last time. Pitch at most 2-3 items. "
                              "The cross-sell suggestion arrives with your first successful add_item."}

    # ------------------------------------------------------------------ catalogue
    def t_search_products(self, s: CallSession, query: str, alternatives: list[str]) -> dict:
        res = self.catalog.resolve([query] + [a for a in alternatives if a and a != query])
        out = res.as_dict()
        for c in out["candidates"]:
            avail = self._stock(s, c["sku_id"])
            c["in_stock"] = avail > 0
            c["available_stock"] = avail
            c["unit_price_inr"] = float(self.store.products[c["sku_id"]]["Distributor_Billing_Price_INR"])
            c["mrp_inr"] = float(self.store.products[c["sku_id"]]["MRP_INR"])
        if res.status == "ambiguous":
            out["what_to_do"] = "Ask the retailer which one (read 2-3 options with pack sizes). Do not add any yet."
        elif res.status == "none":
            out["what_to_do"] = ("Ask the retailer to repeat the product name, or tell them it is not a Marico product "
                                 "if they named another company's product.")
        return {"ok": True, **out}

    def t_check_stock(self, s: CallSession, sku_id: str, quantity_wanted: int) -> dict:
        if sku_id not in self.store.products:
            return _err("UNKNOWN_SKU", f"{sku_id} is not in the catalogue", "Use search_products first.")
        st = self.store.stock(s.retailer["Distributor_ID"], sku_id)
        avail = int(st["Available_Stock_Units"])
        p = self.store.products[sku_id]
        out = {"ok": True, "sku_id": sku_id, "product": f"{p['Product_Name']} {p['Pack_Size']}",
               "available_stock": avail, "status": st["Stock_Status"], "snapshot_date": st["Last_Updated"],
               "unit_price_inr": float(p["Distributor_Billing_Price_INR"]), "mrp_inr": float(p["MRP_INR"]),
               "selling_unit": p["Selling_Unit"], "moq_units": int(p["MOQ_Units"])}
        want = quantity_wanted or 0
        if avail == 0 or (want and want > avail):
            out["substitutes"] = self.rec.substitute(s.retailer_id, sku_id, max(want - avail, 1) if avail else max(want, 1),
                                                     {k: l.qty_units for k, l in s.cart.items()})
            out["what_to_do"] = ("Explain it is short at the distributor. Offer the first substitute ONCE, with the "
                                 "price difference; if they decline, move on.")
        return out

    def t_get_recommendations(self, s: CallSession) -> dict:
        in_cart = set(s.cart)
        due = [{k: d[k] for k in ("sku_id", "product", "last_order_qty", "suggested_qty", "available_stock", "why")}
               for d in self.rec.due_skus(s.retailer_id) if d["pitch"] and d["sku_id"] not in in_cart][:4]
        out: dict[str, Any] = {"ok": True, "due_items": due, "cross_sell": None}
        if not s.cart:
            out["cross_sell_note"] = "Capture the main order first; cross-sell becomes available once the cart has items."
        elif s.cross_sell_offered:
            out["cross_sell_note"] = "A cross-sell was already offered on this call - do not offer another."
        else:
            cs = self.rec.cross_sell(s.retailer_id, exclude=in_cart)
            out["cross_sell"] = cs
            if cs:
                s.cross_sell_offered = True
                out["cross_sell_note"] = "Offer this once, in one short sentence, with the reason. Accept a no gracefully."
        return out

    # ------------------------------------------------------------------ cart
    def _validate(self, s: CallSession, sku_id: str, quantity: int, unit: str, phrase: str,
                  replacing: bool) -> tuple[int, list[str]] | dict:
        if sku_id not in self.store.products:
            return _err("UNKNOWN_SKU", f"{sku_id} is not in the catalogue", "Use search_products to find the SKU.")
        p = self.store.products[sku_id]
        notes: list[str] = []
        parsed = parse_quantity(phrase) if phrase else None
        if unit == "box" or (parsed and parsed.status == "needs_unit"):
            return _err("UNIT_UNCLEAR", "The retailer used box/peti/carton. The data has no box-to-piece conversion.",
                        f"Ask: how many pieces of {p['Product_Name']} {p['Pack_Size']} should that be? Do not guess.")
        if parsed and parsed.status == "relative":
            return _err("QUANTITY_UNCLEAR", "Relative quantity ('a few more', 'thoda zyada').",
                        "Ask for an exact number; mention last time's quantity as a reference.")
        if parsed and parsed.status == "range":
            return _err("QUANTITY_AMBIGUOUS", f"Several possible quantities heard: {parsed.numbers}.",
                        "Ask the retailer which exact quantity they want.")
        if parsed and parsed.status == "implausible":
            return _err("QUANTITY_CONFIRM", f"Speech heard '{phrase}': {parsed.note}.",
                        f"Likely a speech-recognition error. Ask: '{parsed.quantity:g} piece?' and add only the "
                        "number they confirm, with retailer_phrase set to their confirming words.")
        if parsed and parsed.status == "same_as_last":
            hist = next((h for h in self.store.history(s.retailer_id) if h["SKU_ID"] == sku_id), None)
            if not hist:
                return _err("NO_HISTORY", "No previous order of this SKU.", "Ask for an exact quantity.")
            if quantity != hist["Last_Order_Quantity_Units"]:
                return _err("QUANTITY_MISMATCH", f"'Same as last time' = {hist['Last_Order_Quantity_Units']} units.",
                            f"Use quantity {hist['Last_Order_Quantity_Units']}.")
        packs = quantity
        if unit in ("litre", "kg"):
            conv, msg = volume_to_packs(quantity, unit, p["Pack_Size"])
            if conv is None:
                return _err("UNIT_CONVERSION", msg, "Confirm the pack size and number of packs with the retailer.")
            packs = conv
            notes.append(f"{msg}; say the pack count back to the retailer")
        if parsed and parsed.status == "ok" and parsed.quantity is not None:
            expected = parsed.quantity
            if parsed.unit in ("litre", "kg"):
                expected, _ = volume_to_packs(parsed.quantity, parsed.unit, p["Pack_Size"])
            if expected is not None and int(expected) != packs:
                return _err("QUANTITY_MISMATCH", f"The retailer's words imply {int(expected)} units, but {packs} was passed.",
                            "Use the quantity the retailer said, or confirm the change with them first.")
        if packs <= 0:
            return _err("BAD_QUANTITY", "Quantity must be at least 1.", "Ask for the quantity.")
        if packs < int(p["MOQ_Units"]):
            return _err("BELOW_MOQ", f"Minimum order is {p['MOQ_Units']} units.", "Tell the retailer the minimum.")
        # Outlier guard: a number far above this retailer's usual is more often a mis-hearing than a real order.
        hist = next((h for h in self.store.history(s.retailer_id) if h["SKU_ID"] == sku_id), None)
        usual = int(hist["Last_Order_Quantity_Units"]) if hist else 0
        if packs > max(config.MAX_PLAUSIBLE_QTY, 5 * usual) and (sku_id, packs) not in s.confirmed_large:
            s.confirmed_large.add((sku_id, packs))
            return _err("QUANTITY_CONFIRM",
                        f"{packs} units is far above this retailer's usual ({usual or 'no previous order'}).",
                        f"Read the number back clearly ('{packs} piece, sahi hai?'). If they confirm, call add_item "
                        "again with the same quantity; otherwise use the number they correct to.")
        avail = self._stock(s, sku_id)
        if avail <= 0:
            return _err("OUT_OF_STOCK", f"{p['Product_Name']} {p['Pack_Size']} is out of stock at the distributor.",
                        "Say so and offer the first substitute once, with its price; do not add the unavailable SKU.",
                        substitutes=self.rec.substitute(s.retailer_id, sku_id, packs,
                                                        {k: l.qty_units for k, l in s.cart.items()}))
        if packs > avail:
            return _err("STOCK_LIMIT", f"Only {avail} units available; {packs} requested.",
                        f"Tell the retailer only {avail} are available. Ask whether to take {avail} now "
                        "(remainder as a follow-up) or take a substitute for the rest.", available_stock=avail,
                        substitutes=self.rec.substitute(s.retailer_id, sku_id, packs - avail,
                                                        {k: l.qty_units for k, l in s.cart.items()}))
        if avail - packs < 10:
            notes.append(f"stock is low ({avail} left) - order is subject to distributor confirmation")
        return packs, notes

    def t_add_item(self, s: CallSession, sku_id: str, quantity: int, unit: str, retailer_phrase: str,
                   source: str, product_text: str = "", speech_alternatives: list[str] | None = None) -> dict:
        if not sku_id or sku_id not in self.store.products:
            if not product_text:
                return _err("UNKNOWN_SKU", f"'{sku_id}' is not a SKU_ID.", "Pass the product words in product_text.")
            found = self.t_search_products(s, product_text, speech_alternatives or [])
            if found["status"] != "exact":
                return _err("PRODUCT_UNCLEAR" if found["status"] == "ambiguous" else "PRODUCT_NOT_FOUND",
                            found.get("note") or "Could not identify the product.",
                            found.get("what_to_do", "Ask the retailer which product they mean."),
                            candidates=found["candidates"][:4])
            sku_id = found["candidates"][0]["sku_id"]
        if sku_id in s.cart:
            return _err("ALREADY_IN_CART", f"{sku_id} is already in the cart ({s.cart[sku_id].qty_units}).",
                        "Use update_item to change the quantity.")
        v = self._validate(s, sku_id, quantity, unit, retailer_phrase, replacing=False)
        if isinstance(v, dict):
            return v
        packs, notes = v
        p = self.store.products[sku_id]
        s.cart[sku_id] = CartLine(sku_id, f"{p['Product_Name']} {p['Pack_Size']}", packs, p["Selling_Unit"],
                                  float(p["Distributor_Billing_Price_INR"]), source, retailer_phrase)
        s.cart_changed()
        out = {"ok": True, "added": s.cart[sku_id].as_dict(), "notes": notes, "cart_total_inr": s.cart_total()}
        if not s.cross_sell_offered and source != "cross_sell":
            cs = self.rec.cross_sell(s.retailer_id, exclude=set(s.cart))
            s.cross_sell_offered = True  # offered at most once per call, whether or not one exists
            if cs:
                out["cross_sell"] = cs
                out["cross_sell_note"] = ("Once the retailer has finished their own items, offer this ONCE in one "
                                          "short sentence with the reason. Accept a no.")
        return out

    def t_update_item(self, s: CallSession, sku_id: str, quantity: int, unit: str, retailer_phrase: str) -> dict:
        if sku_id not in s.cart:
            return _err("NOT_IN_CART", f"{sku_id} is not in the cart.", "Use add_item instead.")
        v = self._validate(s, sku_id, quantity, unit, retailer_phrase, replacing=True)
        if isinstance(v, dict):
            return v
        packs, notes = v
        old = s.cart[sku_id].qty_units
        s.cart[sku_id].qty_units = packs
        s.cart[sku_id].retailer_phrase = retailer_phrase
        s.cart_changed()
        return {"ok": True, "updated": s.cart[sku_id].as_dict(), "previous_qty": old, "notes": notes,
                "cart_total_inr": s.cart_total()}

    def t_remove_item(self, s: CallSession, sku_id: str) -> dict:
        if sku_id not in s.cart:
            return _err("NOT_IN_CART", f"{sku_id} is not in the cart.", "Nothing to remove.")
        line = s.cart.pop(sku_id)
        s.cart_changed()
        return {"ok": True, "removed": line.as_dict(), "cart_total_inr": s.cart_total()}

    def t_read_back_order(self, s: CallSession) -> dict:
        if not s.cart:
            return _err("EMPTY_CART", "The cart is empty.", "Nothing to read back; ask what they need or close politely.")
        lines = [f"{l.product} - {l.qty_units} {l.unit}{'s' if l.qty_units > 1 and l.unit == 'piece' else ''}"
                 f" (₹{l.value:g})" for l in s.cart.values()]
        total = s.cart_total()
        flags = []
        typical = float(s.retailer["Typical_Order_Value_INR"])
        if typical and total > config.HIGH_VALUE_MULTIPLE * typical:
            flags.append("HIGH_VALUE")
        s.readback_valid = True
        s.readback_snapshot = {k: l.qty_units for k, l in s.cart.items()}
        s.state = State.READ_BACK
        out = {"ok": True, "lines": lines, "total_inr": total, "price_basis": "distributor billing price",
               "what_to_do": "Read every line and the total aloud in the retailer's language, then ask for an explicit "
                             "yes. If they change anything, update the cart and read back again."}
        if flags:
            out["flags"] = flags
            out["what_to_do"] += (f" This order is more than {config.HIGH_VALUE_MULTIPLE:g}x their typical order "
                                  f"(₹{typical:g}) - double-check the quantities explicitly.")
        return out

    def t_confirm_order(self, s: CallSession, retailer_confirmation: str) -> dict:
        if not s.readback_valid or {k: l.qty_units for k, l in s.cart.items()} != s.readback_snapshot:
            s.readback_valid = False
            return _err("READBACK_REQUIRED", "The cart changed after the last read-back.",
                        "Call read_back_order, read it aloud and get a fresh yes.")
        for sku, line in s.cart.items():  # stock may have moved during the call
            if line.qty_units > self._stock(s, sku):
                return _err("STOCK_CHANGED", f"Stock for {line.product} changed.", "Check stock and revise the order.")
        r = s.retailer
        n = self.store.count_orders_today(s.retailer_id) + 1
        typical = float(r["Typical_Order_Value_INR"])
        order = {
            "order_id": f"ORD-{datetime.now():%Y%m%d}-{s.retailer_id}-{n:03d}",
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "retailer_id": s.retailer_id, "retailer_name": r["Retailer_Name"],
            "distributor_id": r["Distributor_ID"], "channel": "AI_TELECALL",
            "language": config.CODE_TO_LANG.get(s.language, s.language),
            "lines": [l.as_dict() | {"stock_at_order": self._stock(s, k)} for k, l in s.cart.items()],
            "order_value_inr": s.cart_total(), "currency": "INR", "price_basis": "Distributor_Billing_Price_INR",
            "confirmation_status": "CONFIRMED", "confirmation_utterance": retailer_confirmation,
            "call_id": s.call_id,
            "flags": ["HIGH_VALUE"] if typical and s.cart_total() > config.HIGH_VALUE_MULTIPLE * typical else [],
        }
        self.store.save_order(order)
        s.order = order
        s.state = State.CONFIRMED
        self._event(s, "order_confirmed", {"order_id": order["order_id"], "value_inr": order["order_value_inr"]})
        return {"ok": True, "order_id": order["order_id"], "order_value_inr": order["order_value_inr"],
                "what_to_do": "In this same reply: thank the retailer, confirm the order is placed, mention delivery via "
                              "their distributor, and call end_call."}

    # ------------------------------------------------------------------ exceptions
    def t_schedule_callback(self, s: CallSession, when: str, reason: str, with_human: bool) -> dict:
        slot = when or f"preferred window {s.retailer['Preferred_Calling_Window']}"
        self._event(s, "callback", {"when": slot, "reason": reason, "with_human": with_human,
                                    "preferred_window": s.retailer["Preferred_Calling_Window"]})
        return {"ok": True, "scheduled_for": slot,
                "what_to_do": "Confirm the time back to the retailer in one sentence and close politely. Do not push an order."}

    def t_escalate_to_human(self, s: CallSession, reason: str, category: str, priority: str) -> dict:
        self._event(s, "escalation", {"reason": reason, "category": category, "priority": priority})
        promise = {"discount_request": "A sales representative will call back about schemes - promise no discount yourself.",
                   "human_request": "A sales representative will call them back; offer to note a convenient time."}
        return {"ok": True, "ticket": f"ESC-{s.call_id[-4:]}-{len(s.events)}",
                "what_to_do": promise.get(category, "Tell them a sales representative will follow up.")}

    def t_log_complaint(self, s: CallSession, description: str, related_to: str) -> dict:
        self._event(s, "complaint", {"description": description, "related_to": related_to})
        self._event(s, "escalation", {"reason": f"complaint: {description}", "category": "complaint", "priority": "high"})
        return {"ok": True, "ticket": f"CMP-{s.call_id[-4:]}-{len(s.events)}",
                "what_to_do": "Apologise sincerely, give the ticket number, say the distributor/sales rep will resolve it, "
                              "then ask (without pressure) whether they still want to place today's order."}

    def t_record_market_insight(self, s: CallSession, insight: str, competitor: str, category: str) -> dict:
        self._event(s, "market_insight", {"insight": insight, "competitor": competitor, "category": category})
        return {"ok": True, "what_to_do": "Thank them for the information. Do not force an order."}

    def t_set_do_not_call(self, s: CallSession, reason: str) -> dict:
        self.store.set_do_not_call(s.retailer_id)
        self._event(s, "do_not_call", {"reason": reason})
        return {"ok": True, "what_to_do": "Apologise for the disturbance, confirm they will not be called again, end_call."}

    def t_end_call(self, s: CallSession, outcome: str, summary: str) -> dict:
        discarded = [] if s.order else s.cart_view()
        if s.order:
            outcome = "order_placed"
        s.outcome = outcome
        s.state = State.CLOSED
        self._event(s, "call_log", {"outcome": outcome, "summary": summary,
                                    "unconfirmed_cart_discarded": discarded})
        return {"ok": True, "outcome": outcome}


def tool_result_block(tool_use_id: str, result: dict) -> dict:
    return {"type": "tool_result", "tool_use_id": tool_use_id,
            "content": json.dumps(result, ensure_ascii=False, default=str),
            **({"is_error": True} if result.get("ok") is False else {})}
