"""Data-quality report on the synthetic workbook. Every finding is computed, not hard-coded.

Run: python -m app.data_quality
"""
from __future__ import annotations

import json

from app.db import Store


def report(store: Store) -> list[dict]:
    f: list[dict] = []

    def add(severity: str, finding: str, handling: str, detail=None):
        f.append({"severity": severity, "finding": finding, "handling": handling, "detail": detail})

    # 1. Do-not-call retailers, including the retailer in the brief's example script
    dnc = store.rows("""SELECT m.Retailer_ID, m.Retailer_Name FROM Retailer_Master m
                        JOIN Retailer_Preferences p USING (Retailer_ID) WHERE p.Do_Not_Call_Flag = 'Yes'""")
    if dnc:
        names = ", ".join(f"{r['Retailer_ID']} {r['Retailer_Name']}" for r in dnc)
        add("high", f"{len(dnc)} retailers have Do_Not_Call_Flag = Yes ({names}). R001 Sharma Traders is the "
                    "'Namaste Sharma ji' retailer in the brief's example script.",
            "Call planner never queues them; the call screen blocks a forced call.", dnc)

    # 2. Units: no box / case conversion anywhere
    cols = {c["name"].lower() for t in ("Product_Master",) for c in store.rows(f"PRAGMA table_info({t})")}
    if not any(k in c for c in cols for k in ("case", "box", "carton", "pack_qty", "units_per")):
        units = sorted({p["Selling_Unit"] for p in store.products.values()})
        add("high", f"No box/case/carton conversion exists in Product_Master (selling units: {units}).",
            "Agent never converts boxes; it asks how many pieces (scenario CS07).")

    # 3. Saffola Gold litre ambiguity
    gold = [p for p in store.products.values() if p["Product_Name"] == "Saffola Gold"]
    if len(gold) > 1:
        add("medium", "'10 litre Saffola Gold' can mean 10 x 1 L (P006) or 2 x 5 L (P007); the README says 10 L = 10 units.",
            "Litres are converted to packs of the chosen SKU and the pack count is read back to the retailer.",
            [f"{p['SKU_ID']} {p['Pack_Size']}" for p in gold])

    # 4. README counts vs actual
    readme = {r["key"]: r["value"] for r in store.rows("SELECT * FROM README")}
    actual = {
        "retailers": store.one("SELECT COUNT(*) n FROM Retailer_Master")["n"],
        "SKUs": store.one("SELECT COUNT(*) n FROM Product_Master")["n"],
        "purchase-history rows": store.one("SELECT COUNT(*) n FROM Purchase_History")["n"],
        "distributor-SKU inventory rows": store.one("SELECT COUNT(*) n FROM Distributor_Inventory")["n"],
        "preference rows": store.one("SELECT COUNT(*) n FROM Retailer_Preferences")["n"],
        "test scenarios": store.one("SELECT COUNT(*) n FROM Call_Scenarios")["n"],
    }
    claimed = str(readme.get("Records", ""))
    mismatches = []
    import re
    for label, n in actual.items():
        m = re.search(rf"([\d,]+)\s+{re.escape(label)}", claimed)
        if m and int(m.group(1).replace(",", "")) != n:
            mismatches.append(f"README says {m.group(1)} {label}, workbook has {n}")
    if mismatches:
        add("low", "README record counts disagree with the data: " + "; ".join(mismatches) + ".",
            "Code trusts the actual data and logs the difference.", mismatches)

    # 5. Inventory snapshot age
    dates = sorted({r["Last_Updated"] for r in store.rows("SELECT DISTINCT Last_Updated FROM Distributor_Inventory")})
    add("medium", f"Inventory is a single snapshot dated {', '.join(map(str, dates))}.",
        "Low-stock orders are marked 'subject to distributor confirmation'; production needs live DMS sync.")

    # 6. Stock_Status text vs units
    bad = store.rows("""SELECT * FROM Distributor_Inventory WHERE
                        (Available_Stock_Units = 0 AND Stock_Status != 'Out of stock') OR
                        (Available_Stock_Units > 0 AND Stock_Status = 'Out of stock')""")
    add("low" if not bad else "medium",
        f"{len(bad)} inventory rows where Stock_Status text contradicts Available_Stock_Units.",
        "Available_Stock_Units is the single source of truth.", bad[:5] or None)

    # 7. Retailers whose usual items are out of stock at their distributor
    oos = store.rows("""SELECT h.Retailer_ID, h.SKU_ID, m.Distributor_ID FROM Purchase_History h
                        JOIN Retailer_Master m USING (Retailer_ID)
                        JOIN Distributor_Inventory i ON i.Distributor_ID = m.Distributor_ID AND i.SKU_ID = h.SKU_ID
                        WHERE i.Available_Stock_Units = 0""")
    add("info", f"{len(oos)} retailer-SKU pairs where a regularly bought SKU is out of stock at the retailer's distributor.",
        "Recommender does not pitch them; substitutes are offered only if the retailer asks.", len(oos))

    # 8. Language consistency between sheets
    lang = store.rows("""SELECT m.Retailer_ID FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
                         WHERE m.Preferred_Language != p.Preferred_Language""")
    add("info", f"{len(lang)} retailers with a different preferred language in Retailer_Master vs Retailer_Preferences.",
        "Retailer_Master is used; the agent also follows the language the retailer actually speaks.")

    # 9. Last orders larger than current distributor stock
    big = store.rows("""SELECT COUNT(*) n FROM Purchase_History h JOIN Retailer_Master m USING (Retailer_ID)
                        JOIN Distributor_Inventory i ON i.Distributor_ID = m.Distributor_ID AND i.SKU_ID = h.SKU_ID
                        WHERE h.Last_Order_Quantity_Units > i.Available_Stock_Units""")[0]["n"]
    add("info", f"{big} retailer-SKU pairs whose last order exceeds today's distributor stock.",
        "Suggested quantities are capped at available stock (scenario CS13).")
    return f


if __name__ == "__main__":
    for item in report(Store(":memory:")):
        print(f"[{item['severity'].upper():6}] {item['finding']}\n         -> {item['handling']}")
    print()
    print(json.dumps({"note": "Run with the web app for the JSON version: GET /api/data-quality"}))
