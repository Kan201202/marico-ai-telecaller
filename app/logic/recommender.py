"""What to recommend, how much, when to cross-sell, and what to offer when a SKU is short.

All of it is deterministic and explainable: every recommendation carries a `why`
string that the agent can say aloud and the dashboard can show.
"""
from __future__ import annotations

import math

from app import config
from app.db import Store
from app.logic.units import pack_volume

# Cross_Sell_Opportunity text (from Retailer_Preferences) -> candidate SKUs, in order of preference
CROSS_SELL_MAP = {
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Saffola Gold replenishment": ["P006", "P007"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P013", "P014", "P015"],
    "Saffola Oats cross-sell": ["P009", "P010", "P011"],
}


def suggested_quantity(last_qty: int, avg_monthly: float, freq_days: float, moq: int, available: int) -> int:
    """Half last order + half the expected need for one buying cycle, capped by stock (plan §7.3)."""
    cycle_qty = avg_monthly * freq_days / 30.0
    q = round(0.5 * last_qty + 0.5 * cycle_qty)
    q = max(q, moq, 1)
    return int(min(q, available))


class Recommender:
    def __init__(self, store: Store):
        self.store = store

    def due_skus(self, rid: str) -> list[dict]:
        """SKUs the retailer is due to reorder, ranked by rupee importance, filtered by stock."""
        r = self.store.retailer(rid)
        if not r:
            return []
        freq = float(r["Purchase_Frequency_Days"])
        out = []
        for h in self.store.history(rid):
            p = self.store.products[h["SKU_ID"]]
            due_ratio = h["Days_Since_Last_Order"] / freq if freq else 0
            st = self.store.stock(r["Distributor_ID"], h["SKU_ID"])
            available = int(st["Available_Stock_Units"])
            item = {
                "sku_id": h["SKU_ID"], "product": f"{p['Product_Name']} {p['Pack_Size']}",
                "last_order_qty": int(h["Last_Order_Quantity_Units"]),
                "previous_order_qty": int(h["Previous_Order_Quantity_Units"]),
                "avg_monthly_qty": float(h["Average_Monthly_Quantity_Units"]),
                "days_since_last_order": int(h["Days_Since_Last_Order"]),
                "due_ratio": round(due_ratio, 2), "available_stock": available,
                "stock_status": st["Stock_Status"], "unit_price_inr": float(p["Distributor_Billing_Price_INR"]),
                "selling_unit": p["Selling_Unit"],
            }
            if due_ratio < config.DUE_THRESHOLD:
                continue
            if available <= 0:
                item["suggested_qty"] = 0
                item["why"] = "due, but out of stock at your distributor - do not pitch; offer a substitute only if asked"
                item["pitch"] = False
            else:
                uncapped = suggested_quantity(item["last_order_qty"], item["avg_monthly_qty"], freq,
                                              int(p["MOQ_Units"]), 10**9)
                item["suggested_qty"] = min(uncapped, available)
                item["why"] = (f"last ordered {item['days_since_last_order']} days ago (usual cycle {int(freq)} days); "
                               f"last time {item['last_order_qty']} units")
                if available < uncapped:
                    item["why"] += f"; capped - only {available} in stock"
                item["pitch"] = True
            item["priority_value"] = item["avg_monthly_qty"] * item["unit_price_inr"]
            out.append(item)
        out.sort(key=lambda x: (not x["pitch"], -x["priority_value"]))
        return out

    def cross_sell(self, rid: str, exclude: set[str]) -> dict | None:
        """One relevant, in-stock cross-sell / trade-up, or None (plan §7.4)."""
        r = self.store.retailer(rid)
        if not r:
            return None
        opp = r["Cross_Sell_Opportunity"]
        candidates = CROSS_SELL_MAP.get(opp, [])
        if not candidates:
            return None
        bought = {h["SKU_ID"] for h in self.store.history(rid)}
        preferred = {b.strip().lower() for b in str(r["Preferred_Brands"]).split(",")}
        # Preferred brands first; among them, SKUs the retailer has bought before (replenishment), then new ones
        ranked = sorted(candidates, key=lambda s: (self.store.products[s]["Brand"].lower() not in preferred,
                                                   s not in bought if opp == "Saffola Gold replenishment" else s in bought))
        for sku in ranked:
            if sku in exclude:
                continue
            st = self.store.stock(r["Distributor_ID"], sku)
            if int(st["Available_Stock_Units"]) <= 0:
                continue
            p = self.store.products[sku]
            hist = next((h for h in self.store.history(rid) if h["SKU_ID"] == sku), None)
            qty = (suggested_quantity(int(hist["Last_Order_Quantity_Units"]), float(hist["Average_Monthly_Quantity_Units"]),
                                      float(r["Purchase_Frequency_Days"]), int(p["MOQ_Units"]), int(st["Available_Stock_Units"]))
                   if hist else min(max(int(p["MOQ_Units"]), 3), int(st["Available_Stock_Units"])))
            return {"sku_id": sku, "product": f"{p['Product_Name']} {p['Pack_Size']}", "opportunity": opp,
                    "suggested_qty": qty, "unit_price_inr": float(p["Distributor_Billing_Price_INR"]),
                    "available_stock": int(st["Available_Stock_Units"]),
                    "why": (f"you already buy it - last {hist['Last_Order_Quantity_Units']} units" if hist
                            else "new for your shop; small trial quantity") + f" ({opp})"}
        return None

    def substitute(self, rid: str, sku_id: str, qty: int, exclude_qty_in_cart: dict[str, int] | None = None) -> list[dict]:
        """In-stock alternatives for a short SKU, volume-equivalent first (plan §7.2a)."""
        r = self.store.retailer(rid)
        if not r:
            return []
        cart = exclude_qty_in_cart or {}
        src = self.store.products[sku_id]
        src_vol = pack_volume(src["Pack_Size"])
        src_value = qty * float(src["Distributor_Billing_Price_INR"])
        options = []
        for sku, p in self.store.products.items():
            if sku == sku_id or p["Category"] != src["Category"]:
                continue
            avail = int(self.store.stock(r["Distributor_ID"], sku)["Available_Stock_Units"]) - cart.get(sku, 0)
            if avail <= 0:
                continue
            vol = pack_volume(p["Pack_Size"])
            if src_vol and vol and src_vol[1] == vol[1]:
                eq_qty = max(1, round(qty * src_vol[0] / vol[0]))
            else:
                eq_qty = qty
            fits = eq_qty <= avail
            offer_qty = eq_qty if fits else avail
            same_product = p["Product_Name"] == src["Product_Name"]
            same_brand = p["Brand"] == src["Brand"]
            tier = 1 if same_product else (2 if same_brand else 3)
            price = float(p["Distributor_Billing_Price_INR"])
            vol_txt = ""
            if src_vol and vol and src_vol[1] == vol[1]:
                vol_txt = _vol(offer_qty * vol[0], vol[1])
            options.append({
                "sku_id": sku, "product": f"{p['Product_Name']} {p['Pack_Size']}", "qty": offer_qty,
                "fits_in_stock": fits, "available_stock": avail, "value_inr": round(offer_qty * price, 2),
                "difference_vs_requested_inr": round(offer_qty * price - src_value, 2),
                "same_total_volume": vol_txt, "tier": tier,
                "why": {1: "same product, different pack - same total quantity",
                        2: "same brand, related variant", 3: "sister Marico brand, same category"}[tier],
            })
        # Same product first, then options that cover the full requirement, then smallest price gap
        options.sort(key=lambda o: (o["tier"], not o["fits_in_stock"], abs(o["difference_vs_requested_inr"])))
        return options[:3]


def _vol(amount: float, base: str) -> str:
    if base == "ml":
        return f"{amount / 1000:g} litre" if amount >= 1000 else f"{amount:g} ml"
    return f"{amount / 1000:g} kg" if amount >= 1000 else f"{amount:g} g"
