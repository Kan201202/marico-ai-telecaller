"""Quantity and unit understanding for retailer speech (Hindi, Hinglish, English).

The parser never guesses. It returns a status, and anything other than "ok" or
"same_as_last" means the agent must ask a clarifying question:

  ok                  exact quantity found, e.g. "500 ml ke pandrah" -> 15 piece
  same_as_last        "pichhli baar jitna" -> resolved later from purchase history
  needs_unit          box / peti / carton: no pack conversion exists in the data (CS07)
  relative            "thoda zyada", "few more than last time" (CS11)
  range               "15-20", "15 se 20" -> ask which
  no_quantity         no number heard
  implausible         "10 lakh", "10,00,000": almost always a mis-heard "10 pack/piece" -> confirm

Pack sizes such as "500 ml" or "200 g" are stripped first, so they are never read as
quantities. A volume in litres or kg becomes a "litre"/"kg" unit, which the caller
converts into packs and confirms with the retailer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NUMBER_WORDS: dict[str, float] = {
    # English
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "twenty five": 25, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "hundred": 100,
    "a dozen": 12, "dozen": 12, "half dozen": 6, "half a dozen": 6,
    # Hindi / Hinglish (common romanisations)
    "ek": 1, "do": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "paach": 5,
    "chhe": 6, "che": 6, "chheh": 6, "chah": 6, "saat": 7, "sat": 7, "aath": 8, "aat": 8, "nau": 9,
    "das": 10, "dus": 10, "gyarah": 11, "gyara": 11, "barah": 12, "bara": 12, "baarah": 12,
    "terah": 13, "tera": 13, "chaudah": 14, "chauda": 14, "pandrah": 15, "pandra": 15, "pandhra": 15,
    "solah": 16, "sola": 16, "satrah": 17, "satra": 17, "atharah": 18, "athara": 18,
    "unnis": 19, "unees": 19, "bees": 20, "bis": 20, "pachees": 25, "pachchis": 25, "pachis": 25,
    "tees": 30, "tis": 30, "chalis": 40, "chaalis": 40, "pachas": 50, "pachaas": 50,
    "saath": 60, "sau": 100, "darjan": 12, "ek darjan": 12, "aadha darjan": 6, "adha darjan": 6,
    "ek dozen": 12, "aadha dozen": 6, "adha dozen": 6, "dedh": 1.5, "dhai": 2.5, "dhaai": 2.5,
    "dedh dozen": 18, "dedh darjan": 18, "do dozen": 24, "do darjan": 24,
}
# Words that are numbers but also common Hindi words ("do" = give, "sat"...). They count
# only when next to a unit word, so "de do" or "bhej do" is not read as 2.
AMBIGUOUS_NUMBER_WORDS = {"do", "sat", "tin", "bis", "tis", "che", "aat", "bara", "tera", "sola", "saath"}

PIECE_UNITS = {
    "piece": "piece", "pieces": "piece", "pc": "piece", "pcs": "piece", "peace": "piece", "peeces": "piece",
    "nag": "piece", "bottle": "piece", "bottles": "piece", "botal": "piece", "unit": "piece", "units": "piece",
    "packet": "pack", "packets": "pack", "pack": "pack", "packs": "pack", "pouch": "pack", "jar": "piece",
    "sachet": "sachet", "sachets": "sachet", "pudiya": "sachet", "tube": "piece", "can": "piece",
}
VOLUME_UNITS = {"litre": "litre", "liter": "litre", "litres": "litre", "liters": "litre", "ltr": "litre",
                "ltrs": "litre", "l": "litre", "kg": "kg", "kilo": "kg", "kgs": "kg"}
CASE_UNITS = {"box", "boxes", "peti", "petti", "carton", "cartons", "case", "cases", "dabba", "dabbe",
              "dibba", "crate", "crates", "patti", "outer"}
PACK_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|mls|g|gm|gms|gram|grams)\b")
LITRE_PACK_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(litre|liter|ltr|l|kg)\b")

RELATIVE_PATTERNS = [
    r"\bthoda\s+(zyada|jyada|kam|aur|more)\b", r"\b(few|some|little)\s+(more|less|extra)\b",
    r"\b(zyada|jyada|kam)\s+(bhejo|bhej|dena|de)\b", r"\bpichhli\s+baar\s+se\s+(zyada|jyada|kam)\b",
    r"\bmore than last\b", r"\bless than last\b", r"\bkuch\s+(zyada|jyada|aur)\b", r"\bjitna\s+theek\s+lage\b",
    r"\bas (many|much) as you (think|want)\b", r"\bsome\b(?!\s*\d)", r"\bkuchh?\b(?!\s*\d)",
]
SAME_AS_LAST_PATTERNS = [r"\b(pichhli|pichli|last)\s+(baar|bar|time)\s+(jitna|jitne|wala|jaisa|same)\b",
                         r"\bsame as (last|before|previous)\b", r"\bwahi\s+(quantity|matra)\b"]
CORRECTION_WORDS = r"\b(nahi|nahin|no|sorry|actually|matlab|i mean|rather|balki|badal|change)\b"
# Speech recognisers often turn "das pack" into "10 lakh" (pack ~ lakh) or write 10,00,000.
# No kirana orders lakhs of pieces, so these are confirmed, never accepted.
BIG_MULTIPLIERS = {"lakh": 100000, "lakhs": 100000, "lac": 100000, "lacs": 100000, "lack": 100000,
                   "laakh": 100000, "hazaar": 1000, "hazar": 1000, "hajar": 1000, "thousand": 1000,
                   "crore": 10000000, "karod": 10000000, "million": 1000000}
IMPLAUSIBLE_QTY = 1000
RANGE_RE = re.compile(r"\b(\d+)\s*(?:-|to|se|ya|or|/)\s*(\d+)\b")


@dataclass
class QuantityParse:
    status: str
    quantity: float | None = None
    unit: str | None = None           # piece | pack | sachet | litre | kg | case
    pack_hint: str | None = None      # "500 ml" if the phrase named a pack size
    note: str = ""
    numbers: list[float] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "same_as_last")

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "", [])}


def _normalise(text: str) -> str:
    t = re.sub(r"(?<=\d),(?=\d)", "", text.lower())   # 10,00,000 -> 1000000
    t = t.replace(",", " ").replace("’", "'")
    t = re.sub(r"[।.!?;:\"]", " ", t)
    t = re.sub(r"(\d)([a-z])", r"\1 \2", t)      # "500ml" -> "500 ml"
    return re.sub(r"\s+", " ", t).strip()


def _words_to_numbers(t: str) -> str:
    """Replace number words with digits, longest phrases first ("aadha dozen" before "dozen")."""
    for phrase in sorted(NUMBER_WORDS, key=len, reverse=True):
        if phrase in AMBIGUOUS_NUMBER_WORDS:
            continue
        val = NUMBER_WORDS[phrase]
        txt = str(int(val)) if float(val).is_integer() else str(val)
        t = re.sub(rf"\b{re.escape(phrase)}\b", f" {txt} ", t)
    unit_words = "|".join(sorted(set(PIECE_UNITS) | set(VOLUME_UNITS) | CASE_UNITS, key=len, reverse=True))
    for w in AMBIGUOUS_NUMBER_WORDS:  # count only when directly followed by a unit word
        val = int(NUMBER_WORDS[w])
        t = re.sub(rf"\b{w}\s+(?=({unit_words})\b)", f"{val} ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_quantity(text: str) -> QuantityParse:
    if not text or not text.strip():
        return QuantityParse("no_quantity", note="empty phrase")
    t = _normalise(text)

    for pat in SAME_AS_LAST_PATTERNS:
        if re.search(pat, t):
            return QuantityParse("same_as_last", note="retailer asked for the same quantity as last order")

    t = _words_to_numbers(t)

    big = re.search(rf"\b(\d+(?:\.\d+)?)\s*({'|'.join(BIG_MULTIPLIERS)})\b", t)
    if big:
        n = float(big.group(1))
        return QuantityParse("implausible", quantity=n, numbers=[n, n * BIG_MULTIPLIERS[big.group(2)]],
                             note=f"heard '{big.group(0)}' - probably a mis-heard '{_fmt(n)} pack/piece'; "
                                  f"confirm '{_fmt(n)} piece?'")
    huge = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", PACK_SIZE_RE.sub(" ", t))]
    if huge and max(huge) >= IMPLAUSIBLE_QTY:
        return QuantityParse("implausible", quantity=max(huge), numbers=huge,
                             note=f"{_fmt(max(huge))} units is not a plausible kirana order; confirm the number")

    # Pack sizes (ml / g) are product descriptors, never quantities.
    pack_hint = None
    m = PACK_SIZE_RE.search(t)
    if m:
        pack_hint = f"{m.group(1)} {m.group(2)}"
    t_wo_pack = PACK_SIZE_RE.sub(" ", t)

    # Box / carton: the data has no conversion, so never guess (CS07).
    case_hit = re.search(rf"\b({'|'.join(CASE_UNITS)})\b", t_wo_pack)
    if case_hit:
        nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", t_wo_pack)]
        return QuantityParse("needs_unit", quantity=nums[-1] if nums else None, unit="case", pack_hint=pack_hint,
                             note=f"'{case_hit.group(1)}' has no piece conversion in the data; ask how many pieces",
                             numbers=nums)

    for pat in RELATIVE_PATTERNS:
        if re.search(pat, t_wo_pack) and not re.search(r"\b\d+\b", t_wo_pack):
            return QuantityParse("relative", pack_hint=pack_hint, note="relative quantity; ask for an exact number")
    if re.search(r"\b(zyada|jyada|more|extra)\b", t_wo_pack) and re.search(r"\b(last|pichhli|pichli)\b", t_wo_pack):
        return QuantityParse("relative", pack_hint=pack_hint, note="relative to last order; ask for an exact number")

    rng = RANGE_RE.search(t_wo_pack)
    if rng and not re.search(CORRECTION_WORDS, t_wo_pack):
        a, b = int(rng.group(1)), int(rng.group(2))
        if a < b:
            return QuantityParse("range", numbers=[a, b], pack_hint=pack_hint, note=f"range {a}-{b}; ask which")

    # A litre/kg amount: either the pack size ("1 litre ke 10") or a volume ("10 litre bhejo").
    litre_matches = list(LITRE_PACK_RE.finditer(t_wo_pack))
    other = LITRE_PACK_RE.sub(" ", t_wo_pack)
    other_nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", other)]
    if litre_matches and other_nums:
        lm = litre_matches[0]
        pack_hint = pack_hint or f"{lm.group(1)} {VOLUME_UNITS.get(lm.group(2), lm.group(2))}"
        t_wo_pack = other
    elif litre_matches:
        lm = litre_matches[-1]
        if len(litre_matches) > 1 and re.search(CORRECTION_WORDS, t_wo_pack) is None:
            return QuantityParse("range", numbers=[float(x.group(1)) for x in litre_matches], note="several volumes heard")
        unit = VOLUME_UNITS.get(lm.group(2), "litre")
        return QuantityParse("ok", quantity=float(lm.group(1)), unit=unit, pack_hint=pack_hint,
                             note=f"volume in {unit}; convert to packs and confirm the pack size")

    nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", t_wo_pack)]
    # Multipliers: "2 12" came from "2 dozen" -> 24
    if re.search(r"\b(\d+(?:\.\d+)?)\s+(dozen|darjan)\b", _normalise(text)):
        mm = re.search(r"\b(\d+(?:\.\d+)?)\s+(dozen|darjan)\b", _normalise(text))
        nums = [float(mm.group(1)) * 12]
    if not nums:
        return QuantityParse("no_quantity", pack_hint=pack_hint, note="no quantity heard")
    instead = re.search(r"\b(\d+)\s+instead\s+of\s+(\d+)\b", t_wo_pack)
    jagah = re.search(r"\b(\d+)\s+(?:ki|ke|kee)\s+jagah\s+(\d+)\b", t_wo_pack)
    if instead or jagah:
        qty = float(instead.group(1)) if instead else float(jagah.group(2))
        nums, t_wo_pack = [qty], t_wo_pack
        note = f"replacement: using {_fmt(qty)}"
    elif len(nums) > 1:
        if re.search(CORRECTION_WORDS, t_wo_pack):
            qty = nums[-1]
            note = f"self-correction: using the last number ({_fmt(qty)})"
        else:
            return QuantityParse("range", numbers=nums, pack_hint=pack_hint, note="several numbers heard; confirm which")
    else:
        qty, note = nums[0], ""

    unit = "piece"
    for w in re.findall(r"[a-z]+", t_wo_pack):
        if w in PIECE_UNITS:
            unit = PIECE_UNITS[w]
            break
    if not float(qty).is_integer():
        return QuantityParse("range", numbers=[qty], pack_hint=pack_hint, note="fractional quantity; confirm whole units")
    return QuantityParse("ok", quantity=qty, unit=unit, pack_hint=pack_hint, note=note, numbers=nums)


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def pack_volume(pack_size: str) -> tuple[float, str] | None:
    """'500 ml' -> (500, 'ml'); '1 litre' -> (1000, 'ml'); '1 kg' -> (1000, 'g'); '40 g' -> (40, 'g')."""
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(ml|g|litre|liter|l|kg)\b", pack_size.lower())
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2)
    if u in ("litre", "liter", "l"):
        return v * 1000, "ml"
    if u == "kg":
        return v * 1000, "g"
    return v, u


def volume_to_packs(amount: float, unit: str, pack_size: str) -> tuple[int | None, str]:
    """Convert '10 litre' into a whole number of packs of `pack_size`, or explain why not."""
    pv = pack_volume(pack_size)
    if pv is None:
        return None, f"cannot convert {unit} for pack '{pack_size}'"
    per_pack, base = pv
    total = amount * 1000
    if (unit == "litre" and base != "ml") or (unit == "kg" and base != "g"):
        return None, f"{unit} does not apply to a {pack_size} pack"
    packs = total / per_pack
    if not float(packs).is_integer():
        return None, f"{_fmt(amount)} {unit} is not a whole number of {pack_size} packs ({packs:.2f})"
    return int(packs), f"{_fmt(amount)} {unit} = {int(packs)} x {pack_size}"
