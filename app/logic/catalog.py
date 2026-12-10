"""Resolve what a retailer said ("parashoot chhoti bottle") into catalogue SKUs.

Works over every N-best speech-recognition alternative and combines three signals
(plan §8.4a):
  1. a hand-maintained alias dictionary (the most reliable);
  2. rapidfuzz similarity against brand names;
  3. phonetic codes (jellyfish metaphone / NYSIIS) as a tie-breaker.

Then it narrows by variant keywords ("gold", "oats", "gel") and pack size. It returns
`exact` only when one SKU remains. A size word such as "chhoti" or "small" ranks the
options but never picks one by itself (CS12).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import jellyfish
from rapidfuzz import fuzz

from app.logic.units import pack_volume

BRANDS = ["Parachute", "Saffola", "Livon", "Set Wet", "Nihar"]

# Misheard or misspelt brand forms -> canonical brand. Grows with every voice rehearsal.
BRAND_ALIASES = {
    "parachute": "Parachute", "parashoot": "Parachute", "parashut": "Parachute", "parashute": "Parachute",
    "paracute": "Parachute", "parachut": "Parachute", "para shoot": "Parachute", "pera shoot": "Parachute",
    "parachoot": "Parachute", "parachyut": "Parachute", "parasuit": "Parachute", "parashoote": "Parachute",
    "पैराशूट": "Parachute",
    "saffola": "Saffola", "safola": "Saffola", "safula": "Saffola", "saffolla": "Saffola", "sapola": "Saffola",
    "safflower": "Saffola", "saffula": "Saffola", "sofola": "Saffola", "सफोला": "Saffola",
    "livon": "Livon", "livan": "Livon", "liwon": "Livon", "leevon": "Livon", "lee von": "Livon", "lyvon": "Livon",
    "set wet": "Set Wet", "setwet": "Set Wet", "set vet": "Set Wet", "sat wet": "Set Wet", "set what": "Set Wet",
    "nihar": "Nihar", "nehar": "Nihar", "nihaar": "Nihar", "neehar": "Nihar", "nihar naturals": "Nihar",
}
# Variant words a retailer might say -> keyword used in SKU keyword sets
VARIANT_ALIASES = {
    "gold": "gold", "golden": "gold", "active": "active", "oats": "oats", "oat": "oats", "ots": "oats",
    "masala": "masala", "honey": "honey", "shahad": "honey", "shehad": "honey", "peanut": "peanut",
    "butter": "peanut", "serum": "serum", "siram": "serum", "gel": "gel", "jel": "gel",
    "deo": "deodorant", "deodorant": "deodorant", "spray": "deodorant", "cream": "cream", "creme": "cream",
    "jasmine": "jasmine", "chameli": "jasmine", "aloe": "aloe", "aloevera": "aloe", "vera": "aloe",
    "advansed": "advansed", "advanced": "advansed", "naturals": "naturals", "natural": "naturals",
}
SMALL_WORDS = {"small", "chhota", "chhoti", "chota", "choti", "chhote", "chote", "mini", "chhotu"}
LARGE_WORDS = {"big", "bada", "badi", "bade", "large", "family", "jumbo"}
OIL_WORDS = {"oil", "tel", "tail"}
BOTTLE_WORDS = {"bottle", "bottles", "botal", "shishi"}
GENERIC_WORDS = {"coconut", "oil", "hair", "edible"}

SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|g|gm|gram|grams|litre|liter|ltr|l|kg|kilo)\b")


@dataclass
class Candidate:
    sku_id: str
    name: str
    pack_size: str
    score: float
    why: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Resolution:
    status: str                      # exact | ambiguous | none
    candidates: list[Candidate] = field(default_factory=list)
    brand: str | None = None
    heard_as: str | None = None      # which alternative / alias produced the brand
    note: str = ""

    def as_dict(self) -> dict:
        return {"status": self.status, "brand": self.brand, "heard_as": self.heard_as, "note": self.note,
                "candidates": [c.as_dict() for c in self.candidates]}


class Catalog:
    def __init__(self, products: dict[str, dict]):
        self.products = products
        self.keywords: dict[str, set[str]] = {}
        for sku, p in products.items():
            words = re.findall(r"[a-z]+", p["Product_Name"].lower())
            brand_words = set(p["Brand"].lower().split())
            self.keywords[sku] = {VARIANT_ALIASES.get(w, w) for w in words if w not in brand_words | GENERIC_WORDS}
        self._brand_phonetic = {b: (jellyfish.metaphone(b.replace(" ", "")), jellyfish.nysiis(b.replace(" ", "")))
                                for b in BRANDS}

    # ----------------------------------------------------------------- brand detection
    def _detect_brand(self, text: str) -> tuple[str | None, str, float]:
        t = text.lower()
        for alias in sorted(BRAND_ALIASES, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", t):
                return BRAND_ALIASES[alias], f"alias '{alias}'", 1.0
        tokens = re.findall(r"[a-z]+", t)
        grams = tokens + [a + b for a, b in zip(tokens, tokens[1:])]  # "para shoot" -> "parashoot"
        best: tuple[str | None, str, float] = (None, "", 0.0)
        for g in grams:
            if len(g) < 4:
                continue
            for b in BRANDS:
                bn = b.lower().replace(" ", "")
                fz = fuzz.ratio(g, bn) / 100
                mp, ny = self._brand_phonetic[b]
                phon = 0.15 if jellyfish.metaphone(g) == mp else 0.0
                phon += 0.1 if jellyfish.nysiis(g) == ny else 0.0
                score = fz + phon
                if score > best[2]:
                    best = (b, f"fuzzy/phonetic '{g}'", score)
        return best if best[2] >= 0.8 else (None, "", best[2])

    # ----------------------------------------------------------------- main entry
    def resolve(self, alternatives: list[str] | str) -> Resolution:
        alts = [alternatives] if isinstance(alternatives, str) else [a for a in alternatives if a]
        if not alts:
            return Resolution("none", note="nothing heard")
        best_res: Resolution | None = None
        for i, alt in enumerate(alts):
            res = self._resolve_one(alt)
            if i > 0 and res.heard_as:
                res.heard_as = f"alternative #{i + 1}: {res.heard_as}"
            rank = {"exact": 2, "ambiguous": 1, "none": 0}[res.status]
            if best_res is None or rank > {"exact": 2, "ambiguous": 1, "none": 0}[best_res.status]:
                best_res = res
            if res.status == "exact":
                break
        return best_res  # type: ignore[return-value]

    def _resolve_one(self, text: str) -> Resolution:
        t = text.lower()
        brand, heard_as, _ = self._detect_brand(t)
        words = set(re.findall(r"[a-z]+", t))
        variants = {VARIANT_ALIASES[w] for w in words if w in VARIANT_ALIASES}
        size = None
        m = SIZE_RE.search(t)
        if m:
            size = pack_volume(f"{m.group(1)} {self._unit(m.group(2))}")
        wants_small, wants_large = bool(words & SMALL_WORDS), bool(words & LARGE_WORDS)

        pool = [s for s, p in self.products.items() if brand is None or p["Brand"] == brand]
        if brand is None and not variants:
            return Resolution("none", note="no brand or product recognised; ask the retailer to repeat the product name")
        if brand is None:  # variant only ("gold 1 litre") - allow, but say how it was matched
            heard_as = "variant keyword only"
        if words & OIL_WORDS:
            oily = [s for s in pool if "oil" in self.products[s]["Category"].lower()]
            pool = oily or pool
        if variants:
            pool = [s for s in pool if variants <= self.keywords[s]] or \
                   [s for s in pool if variants & self.keywords[s]]
        if size:
            sized = [s for s in pool if pack_volume(self.products[s]["Pack_Size"]) == size]
            if not sized:
                return Resolution("none", brand=brand, heard_as=heard_as,
                                  candidates=self._cands(pool, "same brand, other pack sizes"),
                                  note=f"no {brand or ''} SKU in pack size {m.group(0)}; offer the listed sizes")
            pool = sized
        if words & BOTTLE_WORDS:  # a bottle holds liquid: drop gram packs (hair cream, oats…)
            liquid = [s for s in pool if (pack_volume(self.products[s]["Pack_Size"]) or (0, ""))[1] == "ml"]
            pool = liquid or pool
        if not variants and len(pool) > 1:
            # No variant named: prefer the brand's base product (e.g. plain Parachute Coconut Oil)
            base = [s for s in pool if not (self.keywords[s] - {"naturals"})]
            if base:
                pool = base
        if not pool:
            return Resolution("none", brand=brand, heard_as=heard_as, note="no matching SKU")
        if len(pool) == 1:
            return Resolution("exact", self._cands(pool, "unique match"), brand, heard_as)

        cands = self._cands(pool, "possible match")
        if wants_small or wants_large:
            cands.sort(key=lambda c: (pack_volume(c.pack_size) or (0, ""))[0], reverse=wants_large)
            note = ("retailer said 'small'/'chhoti' - several packs fit; ask which size"
                    if wants_small else "retailer said 'big'/'badi' - several packs fit; ask which size")
        else:
            note = "several SKUs match; ask the retailer to choose (pack size or variant)"
        return Resolution("ambiguous", cands, brand, heard_as, note)

    def _cands(self, skus: list[str], why: str) -> list[Candidate]:
        return [Candidate(s, self.products[s]["Product_Name"], self.products[s]["Pack_Size"], 1.0, why) for s in skus]

    @staticmethod
    def _unit(u: str) -> str:
        return {"gm": "g", "gram": "g", "grams": "g", "liter": "litre", "ltr": "litre", "l": "litre",
                "kilo": "kg"}.get(u, u)
