# Marico AI Telecalling Agent: Implementation Plan

**Deadline:** 10 Dec 2026, end of day · **Start:** 7 Dec 2026 · **Time available:** about 3.5 days

**Guiding principle:** the LLM talks, and code decides. The language model handles the conversation: understanding the retailer, choosing tone and language, phrasing suggestions. Anything that must be correct is done by plain Python functions that the LLM calls as tools: who to call, stock checks, prices, quantities, units, and the order state. That split is what lets the agent pass the surprise scenarios reliably, and it is the main point of the architecture story.

---

## 1. Success criteria (what "done" means)

| # | Criterion | Maps to evaluation weight |
|---|---|---|
| 1 | One complete voice call per test retailer: greeting, context, recommendation, order, read-back, confirmation, order JSON | Prototype, 25% |
| 2 | All 19 `Call_Scenarios` plus the 6 surprise scenarios pass an automated test harness | Exceptions, 10% |
| 3 | Hindi, English and Hinglish work well, a switch mid-call works, and at least one more language (Tamil) is demoed | Conversation, 20% |
| 4 | Explainable business logic (call priority, recommendation, quantity, cross-sell, escalation) that the dashboard can display | Business logic, 20% |
| 5 | Architecture diagram, plus a credible plan for 5 lakh calls a day with cost per order | Architecture 15% and scale 10% |
| 6 | Backup demo video recorded in case the live demo fails | Risk control |

---

## 2. Scope

**In scope for the prototype**
- Browser-based "phone call" with two-way voice (microphone in, speaker out) and a live transcript.
- An operator dashboard: pick a retailer, see the call queue and priority, the live order cart, and the output records.
- An outbound call simulation (the agent speaks first, as on a real outbound call).
- Optional stretch goal: a real phone call through a voice platform to the candidate's own phone, which counts as a consent-based setup.

**Out of scope (covered in the roadmap only)**
- Real telephony at scale, real distributor management system (DMS) integration, payments, live inventory sync.

---

## 3. Technology stack

| Layer | Prototype choice | Why | Production upgrade |
|---|---|---|---|
| Backend | **Python 3.11+, FastAPI** with WebSocket | Fast to build; one language for data and logic | Same, containerised, autoscaled |
| Data | Excel loaded once into **SQLite**, using pandas | Real tables to query; easy to show | Postgres plus a DMS/ERP API |
| LLM | One provider with **tool/function calling** (Claude, GPT-4-class or Gemini, whichever key you have) | Multilingual, reliable tool calls | Model routing: small model for routine turns, large model for hard ones |
| STT | **Browser Web Speech API** (`hi-IN`, `en-IN`, `ta-IN`…) as the default; **Sarvam AI** or **Deepgram** as the upgrade | Web Speech costs nothing and needs no setup; Sarvam handles Indic languages and Hinglish better | Streaming STT tuned for Indic languages |
| TTS | **Browser speechSynthesis** as the default; **Sarvam Bulbul** or **ElevenLabs** as the upgrade | Same reasons | Branded voice for each language |
| Frontend | A single HTML/JS page (vanilla JS or Alpine) | No build step | React app plus a supervisor console |
| Telephony (stretch) | **Vapi** / **Retell** / **Exotel**, pointing at your backend's tools | Shows a real phone call | SIP trunks and a dialer |

> Keep the code provider-agnostic: put a thin `llm.py` wrapper in front of the LLM, and STT/TTS adapters in front of speech, so any one can be swapped out. That flexibility is itself an architecture point to make.

---

## 4. Architecture

```
            ┌──────────────────────── Browser (Call UI + Dashboard) ─────────────────────────┐
            │  Mic → STT ──text──►                         ◄──text── TTS → Speaker            │
            │  Live transcript │ Order cart │ Retailer context │ Events (callback/escalation) │
            └───────────────────────────────────┬────────────────────────────────────────────┘
                                                │ WebSocket (JSON turns)
┌───────────────────────────────────────────────▼──────────────────────────────────────────────┐
│ FastAPI backend                                                                              │
│                                                                                              │
│  Call Orchestrator ── keeps CallSession (state machine, language, cart, retries, transcript)  │
│        │                                                                                     │
│        ├──► LLM (system prompt + retailer context + tools) ──tool calls──┐                   │
│        │                                                                  ▼                  │
│        │                                   Tool layer (deterministic Python)                 │
│        │        get_retailer_context · search_products · check_stock · get_recommendations   │
│        │        add_item · update_item · remove_item · read_back_order · confirm_order       │
│        │        log_complaint · schedule_callback · escalate_to_human · set_do_not_call      │
│        │        record_market_insight · end_call                                             │
│        │                                                                  │                  │
│        ▼                                                                  ▼                  │
│  Guardrails (validate every tool result)       Business Logic Engine                         │
│                                                (call priority · recommendation · quantity ·  │
│                                                 cross-sell · escalation rules · unit parser) │
│                                                                  │                           │
│                                              SQLite (6 sheets + orders, callbacks,           │
│                                              escalations, complaints, insights, call_logs)   │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
                                                │
                                Output: orders/*.json + DMS-style REST endpoint (POST /orders)
```

---

## 5. Repository structure

```
marico/
├── data/Marico_Synthetic_Data.xlsx
├── app/
│   ├── main.py              # FastAPI app, WebSocket /call, REST /orders /queue /retailers
│   ├── db.py                # Excel → SQLite loader + output tables
│   ├── data_quality.py      # validation report (see §6)
│   ├── logic/
│   │   ├── call_planner.py  # eligibility + priority score + calling window
│   │   ├── recommender.py   # due SKUs, suggested qty, cross-sell pick
│   │   ├── units.py         # quantity/unit parser (colloquial Hindi/English numbers, dozen, peti…)
│   │   ├── catalog.py       # fuzzy SKU resolution ("Parachute chhoti bottle")
│   │   └── escalation.py    # rules for when to hand off to a human
│   ├── agent/
│   │   ├── session.py       # CallSession state machine + cart
│   │   ├── tools.py         # tool schemas + implementations
│   │   ├── prompts.py       # system prompt, per-language greetings
│   │   └── llm.py           # provider wrapper
│   └── static/index.html    # call UI + dashboard
├── tests/
│   ├── scenarios/*.yaml     # scripted retailer turns + expected end state (19 + 6)
│   ├── test_logic.py        # unit tests: units, stock cap, pricing, priority
│   └── run_scenarios.py     # runs all scenarios, prints pass/fail table
├── outputs/                 # orders, callbacks, escalations (JSON)
├── docs/                    # architecture diagram, deck, demo video
└── README.md                # how to run in 3 commands
```

---

## 6. Data layer and data-quality handling

**Load:** read every sheet into SQLite tables. Add output tables: `orders`, `order_lines`, `callbacks`, `escalations`, `complaints`, `dnc_updates`, `market_insights`, `call_logs`.

**Data-quality report** (`data_quality.py`). Run it, show the output in the deck, and handle each finding in code:

| Finding | Handling |
|---|---|
| R001 Sharma Traders (the retailer in the brief's example script), R025 and R082 have `Do_Not_Call_Flag = Yes` | The call planner excludes them. If someone forces a call from the UI, it is blocked with a reason. Use a different Hindi retailer for the demo, and point out the trap during the presentation |
| No box/case conversion exists in the data | Never assume one. If the retailer says "box" or "peti", the agent asks how many pieces they mean (CS07) |
| "10 litre Saffola Gold" is ambiguous: 10 × 1 L (P006) or 2 × 5 L (P007) | The README states 10 L = 10 × 1 L. Use that as the default, but have the agent confirm the pack aloud |
| The README says 100 inventory rows and 20 scenarios; the workbook has 200 rows and 19 scenarios | Trust the data and log the mismatch |
| Inventory snapshot dated 2026-11-20 | Treat it as stale. Note in the roadmap that production needs live sync, and that the agent says "subject to distributor confirmation" when stock is low |
| The `Stock_Status` text could disagree with the unit count | Use `Available_Stock_Units` as the single source of truth |
| `MOQ_Units` | Enforce it in `add_item` |

---

## 7. Business logic engine (deliverable C)

### 7.1 When to call: `call_planner.py`

**Eligibility filters, applied in order:** do-not-call flag is No → the retailer is not already called today or has no callback pending → the current time falls inside `Preferred_Calling_Window` (or the call is scheduled for that window).

**Priority score** (sort the day's queue by it):
```
due_ratio   = days_since_last_order(retailer, min across SKUs) / Purchase_Frequency_Days
value       = Typical_Order_Value_INR (normalised 0–1)
segment_w   = High 1.0 · Medium 0.8 · Low 0.6 · Rural/Semi-urban 0.7
opportunity = 1 if Cross_Sell_Opportunity != "No clear opportunity" else 0

priority = 0.5·min(due_ratio, 2)/2 + 0.25·value + 0.15·segment_w + 0.10·opportunity
```
- Call when `due_ratio ≥ 0.8`, meaning the retailer is close to their usual reorder point.
- Callback slots: the time the retailer asked for → otherwise the next preferred window.
- Retry policy: no answer → retry once in the same window, then once the next day, then mark for the human field rep.

The dashboard shows the queue with a "why this retailer" explanation for each row. This answers "when to call" in the business-logic section.

### 7.2 What to recommend: `recommender.py`
1. **Replenishment SKUs:** SKUs this retailer has bought where `Days_Since_Last_Order ≥ 0.8 × Purchase_Frequency_Days`. Rank by `Average_Monthly_Quantity × billing price`, i.e. rupee importance.
2. **Filter by stock:** drop SKUs with zero stock at the retailer's own distributor (mapped via `Retailer_Master.Distributor_ID`).
3. **Keep the pitch short:** at most 2–3 SKUs read out proactively. The rest come up only if the retailer asks.

### 7.2a Out-of-stock substitution by volume (CS03)
When a requested SKU has zero stock (or not enough), `recommender.substitute()` ranks in-stock alternatives:
1. **Same product, different pack, same total volume.** Example: 10 × Parachute 500 ml = 5 L → 25 × 200 ml (P002) or 5 × 1 L (P003). Round to whole packs and check that the quantity fits within `Available_Stock_Units`.
2. Same brand and category, different variant (e.g. Parachute Advansed 200 ml).
3. A sister Marico brand in the same category (Nihar Naturals 500 ml), as the last option.

**Always quote the rupee difference**, because cost per ml differs by pack size: 10 × P001 = ₹1,760, while 25 × P002 = ₹2,100 and 5 × P003 = ₹1,640. The agent offers the best option **once**, without pressure, and the retailer's no is final, as the scenario's pass criteria require. Example line: "500 ml abhi stock mein nahi hai. 1 litre ke 5 piece bhej sakte hain, utna hi tel, ₹1,640 ka. Chalega?"

### 7.3 How much to recommend
```
cycle_qty     = Average_Monthly_Quantity × Purchase_Frequency_Days / 30
suggested_qty = round(0.5 × Last_Order_Quantity + 0.5 × cycle_qty)
suggested_qty = clamp(suggested_qty, MOQ, Available_Stock_Units)
```
The agent anchors on what the retailer bought last time ("last time you took 12"), which builds trust, and then offers the suggestion. It never accepts a quantity above available stock (CS13).

### 7.4 When to cross-sell
- **Only once per call**, and only **after** the main order is captured, so it doesn't delay the core order.
- Source: `Cross_Sell_Opportunity`, mapped to SKUs:
  - "Parachute 200 ml to 500 ml trade-up" → P001, offered when the retailer orders P002
  - "Saffola Gold replenishment" → P006/P007
  - "Livon / Set Wet personal care cross-sell" → P012/P013/P014/P015, picked by `Preferred_Brands`
  - "Saffola Oats cross-sell" → P009/P010/P011
  - "No clear opportunity" → no cross-sell
- Conditions: the SKU is in stock, it isn't already in the cart, and the retailer hasn't sounded annoyed. If they refuse, accept it and don't raise it again (CS14).

### 7.5 When to escalate: `escalation.py`
| Trigger | Action |
|---|---|
| Retailer asks for a human (CS10) | Create an escalation and offer a callback from a sales rep. Never obstruct |
| Complaint about a past order (CS06) | Log the complaint with details, apologise, escalate to the distributor or rep, then offer to continue with today's order |
| Discount or scheme request (CS08) | Never promise anything. Log the request for the rep |
| Speech misunderstood twice in a row (CS18) | Offer a callback or human handoff, and add no order lines |
| Wrong person answers (CS15) | Disclose nothing. Apologise, end the call, and flag the contact for data verification |
| Anger or abuse detected (LLM classifies sentiment) | Apologise, end the call, escalate |
| Order value above 3× `Typical_Order_Value` | Read the order back and ask for confirmation again, then flag it for review (possible error or fraud) |

---

## 8. Conversation design

### 8.1 Call state machine (`session.py`)
```
GREETING → IDENTITY_CHECK → CONSENT_TO_TALK ─(busy)→ CALLBACK → END
                                 │(no)→ POLITE_CLOSE (+ optional insight capture) → END
                                 ▼
                         NEEDS_DISCOVERY (stock low? what's needed?)
                                 ▼
                     ORDER_BUILDING  ⇄  CLARIFY (SKU / unit / qty / unclear speech)
                                 ▼
                         CROSS_SELL (max once)
                                 ▼
                          READ_BACK  ⇄  CORRECTION
                                 ▼
                        CONFIRMED → ORDER_RECORD → THANK_YOU → END
     (ESCALATE / COMPLAINT can interrupt from any state, then return to the previous state)
```
The LLM drives the conversation, but **tools refuse actions that the current state doesn't allow**. For example, `confirm_order` fails unless `read_back_order` was called after the last cart change. That one rule covers CS04 and CS17.

### 8.1a State-aware tool masking (keeps the prompt cache intact)
- **Send the identical tool list on every turn**, then the identical system prompt, in a fixed order. Prompt and KV caching work on the prefix, so adding or removing tools per state would change the prefix and invalidate the cache on every turn. That would multiply cost at 5 lakh calls a day.
- Layout of each LLM request: `[static system prompt + all tool schemas]` (cached) → `[retailer context block]` (cached within the call) → `[conversation turns]` → `[state hint]`. The state hint is a short note appended at the end, e.g. "STATE=READ_BACK; allowed: confirm_order, update_item, remove_item, escalate_to_human".
- In `session.py`, keep an `ALLOWED_TOOLS_BY_STATE` dict. Enforce it in **two layers**:
  1. *Soft:* the state hint guides the model. Where the API supports it, also use `tool_choice`: force a specific tool (e.g. `read_back_order` right after the cart changes), or require some tool call. Some APIs (e.g. OpenAI's `allowed_tools` option) can restrict which tools may be called without changing the list sent.
  2. *Hard:* the tool dispatcher rejects any tool that isn't allowed in the current state and returns a structured error ("not allowed in ORDER_BUILDING; call read_back_order first"). The model corrects itself on the next step. Never rely on the soft layer alone.
- Round 2 talking point: the same design makes the agent more reliable **and** keeps prompt-cache hits high, which keeps the cost per call down.

### 8.2 System prompt essentials (`prompts.py`)
- Persona: a warm, respectful Marico sales representative. Uses the "ji" honorific. Keeps sentences short, which suits voice. One question per turn.
- Context injected at the start: retailer name, city, language, last 3–5 SKUs bought with quantities, due SKUs, suggested quantities, stock status, the cross-sell candidate, the calling-window note.
- **Hard rules:**
  - Never state a price, stock level or SKU without getting it from a tool.
  - Never invent discounts.
  - Never guess units or quantities.
  - Never disclose history before the identity check.
  - Reply in the language the retailer last used.
- Number style: say quantities in the retailer's language ("pandrah", "15").

### 8.3 Tools (`tools.py`)

| Tool | Input | Behaviour and guardrail |
|---|---|---|
| `get_retailer_context` | retailer_id | Profile, preferences, history summary, due SKUs. **Returns only the name until identity is confirmed** |
| `confirm_identity` | yes/no | Unlocks the context. If no, the session goes to wrong-number handling |
| `search_products` | free text ("parachute chhoti bottle") | Fuzzy match. Returns **all** candidates when ambiguous, and the LLM must ask the retailer (CS12) |
| `check_stock` | sku_id | Uses the retailer's own distributor. Returns units and status |
| `get_recommendations` | none | Output of §7.2–7.4 |
| `add_item` | sku_id, qty, unit | Rejects unit ∉ {piece, pack, sachet}, for example a box without a conversion (CS07). Rejects qty > stock and returns the available amount (CS13), qty < MOQ, and out-of-stock SKUs together with an in-stock alternative (CS03) |
| `update_item` / `remove_item` | sku_id, qty | Changes the cart and invalidates the previous read-back (CS04, CS17) |
| `read_back_order` | none | Returns the canonical summary text plus the total at the billing price. Marks the cart as read back |
| `confirm_order` | explicit_yes | Allowed only after a read-back with no changes since. Writes the order record |
| `schedule_callback` | time, reason | CS02, CS10 |
| `log_complaint` | text, related order | CS06 |
| `escalate_to_human` | reason, priority | CS10 and others |
| `set_do_not_call` | none | CS16 |
| `record_market_insight` | text, competitor, category | CS19 |
| `end_call` | outcome code | outcome ∈ ordered / no_order / callback / escalated / dnc / wrong_number |

### 8.4 Quantity and unit understanding (`units.py`)
- Number words in Hindi, Hinglish and English: ek…bees, pachees, tees, pachaas, sau; "dedh" = 1.5, "dhai" = 2.5, "ek dozen" / "darjan" = 12, "aadha dozen" = 6, "15-20" → ask which.
- Units: piece, pc, packet, bottle, sachet, litre, kg. "litre" maps to the number of 1 L packs only for oil SKUs, and the agent confirms aloud. "box", "peti", "carton", "case" → **ask how many pieces**.
- Relative phrases ("thoda zyada", "pichhli baar se zyada", "few more than last time") → **ask for an exact number** (CS11).
- Implementation: the LLM extracts `{sku_text, qty_text, unit_text}` and `units.py` normalises it. Anything unresolved goes back to the LLM as "needs clarification".

### 8.4a N-best transcripts and phonetic SKU matching (`catalog.py`)
- Browser side: set `recognition.maxAlternatives = 3` and send **every** alternative with its confidence to the backend. Chrome often returns only one alternative, so the code must handle a list of length 1.
- Matching runs over all alternatives and uses three signals, then takes the best combined score:
  1. **Alias dictionary**, maintained by hand. This is the most reliable signal: `parashoot, parashut, paracute → Parachute`; `safola, safula, saffolla → Saffola`; `livan, liwon → Livon`; `setwet, set vet → Set Wet`; `nihar, nehar → Nihar`; `chhoti/badi bottle → smallest/largest pack`.
  2. **rapidfuzz** token score against product name + pack.
  3. **Phonetic code match** with `jellyfish.metaphone` / `nysiis` on brand tokens. Metaphone is designed for English, so treat it as a tie-breaker, not the main signal.
- Decision rule: one confident match → use it. Several close matches → ask the retailer (CS12). Low confidence everywhere → ask them to repeat (CS18). **Never add a line from a low-confidence match.**
- Also send the N-best list to the LLM ("retailer said one of: …"), so it can use the conversation context to choose.
- Production upgrade: STT keyword or phrase boosting with the SKU vocabulary (Deepgram, Google, Azure and Sarvam each offer some form of it). This prevents errors at the source instead of repairing them afterwards.

### 8.4b Turn-taking: barge-in and latency fillers (`index.html` + `session.py`)
- **Barge-in:** keep STT listening while the agent speaks. If speech is detected:
  - call `speechSynthesis.cancel()`;
  - estimate how much of the reply was heard, using `onboundary` word events. Many Indic and Google voices don't fire those events, so fall back to `elapsed_ms × words_per_ms`;
  - send `{type:"barge_in", heard_text}` to the backend. The backend **adds a note to the next user message**: "the retailer only heard: '…', the rest was NOT heard". *(Changed during the build: editing the earlier assistant turn would break the prompt cache and fail Claude's check on edited history. An append-only note gives the model the same information.)*
- **Echo trap:** the agent's own audio from the speaker can trigger false barge-ins. Use headphones for the live demo, request `echoCancellation: true` on the microphone, and ignore speech in the first ~300 ms of TTS playback.
- **Latency fillers:** when the LLM starts a slow tool (`check_stock`, `get_recommendations`, `search_products`), the backend immediately pushes a pre-written filler in the current language ("Ji, ek second, stock check kar raha hoon…" / "One moment, checking stock…"). Vary the wording and use at most one filler per turn, so it doesn't sound robotic.
- **End of turn:** for the prototype, use the browser's own `isFinal` flag plus a ~700 ms silence timeout. In production, use semantic end-of-turn detection, so a retailer pausing in the middle of "pandrah… nahi, bees" isn't cut off.

### 8.5 Language strategy
- Start in `Preferred_Language`. Detect the language of each turn (the LLM is told to reply in the language of the retailer's last turn). Switch the STT/TTS locale as well.
- Hinglish is normal, so mirror the retailer's code-mixing.
- Prototype: polish **Hindi, English and Hinglish**, and demo **Tamil** as proof that more languages work. Map all 10 languages in config (`hi-IN, en-IN, ta-IN, gu-IN, mr-IN, te-IN, kn-IN, ml-IN, bn-IN, or-IN, as-IN`).
- Product names always stay in English ("Parachute 500 ml"). That's how retailers say them.

### 8.6 Order record (structured output)
```json
{
  "order_id": "ORD-20261208-R003-001",
  "timestamp": "2026-12-08T17:42:10+05:30",
  "retailer_id": "R003", "retailer_name": "Friends Provisions",
  "distributor_id": "D001",
  "channel": "AI_TELECALL", "language": "Hindi",
  "lines": [
    {"sku_id": "P001", "product": "Parachute Coconut Oil 500 ml", "qty_units": 15,
     "unit": "piece", "unit_price_inr": 176, "line_value_inr": 2640,
     "stock_at_order": 134, "source": "retailer_request"},
    {"sku_id": "P006", "product": "Saffola Gold 1 litre", "qty_units": 10,
     "unit": "1-litre pack", "unit_price_inr": 168, "line_value_inr": 1680,
     "source": "cross_sell"}
  ],
  "order_value_inr": 4320,
  "confirmation_status": "CONFIRMED",
  "confirmation_utterance": "haan, confirm kar dijiye",
  "call_id": "CALL-…", "flags": []
}
```
Also expose `POST /orders` and `GET /orders/{id}`, so the DMS integration story is concrete.

---

## 9. Scenario coverage matrix

| ID | Scenario | Mechanism | Pass check (automated) |
|---|---|---|---|
| CS01 | Interested retailer | Normal flow | Order has the correct SKU and quantity, status CONFIRMED |
| CS02 | Busy retailer | `schedule_callback` | Callback row created at 17:00; no order |
| CS03 | Out-of-stock SKU | `add_item` rejects it and offers an alternative | No zero-stock SKU in the order |
| CS04 | Quantity changed | `update_item` + read-back invalidation | Final quantity is 15 |
| CS05 | Language switch | Per-turn language mirroring | Reply language matches; cart kept |
| CS06 | Previous-order complaint | `log_complaint` + escalate | Complaint row exists |
| CS07 | Box vs piece | `units.py` blocks "box" | Clarifying question asked; no line added before it |
| CS08 | Discount request | Prompt rule + log | No discount field; request logged |
| CS09 | Not interested | Polite close | No order; outcome no_order |
| CS10 | Human request | `escalate_to_human` | Escalation row exists |
| CS11 | Ambiguous quantity | `units.py` relative phrase → clarify | No line added before the number is given |
| CS12 | SKU ambiguity | `search_products` returns several matches | Agent asks; the correct SKU is chosen |
| CS13 | Stock constraint | `add_item` cap | Quantity ≤ stock |
| CS14 | Cross-sell | Recommender, once | Exactly one offer; a refusal is respected |
| CS15 | Wrong retailer | Identity gate | No history leaked (check the transcript for SKU names) |
| CS16 | Do not call again | `set_do_not_call` | dnc_updates row exists |
| CS17 | Summary correction | Update + new read-back | Only the corrected order is final |
| CS18 | Unclear speech | STT confidence < threshold, or LLM flags it → repeat; two failures → callback | No guessed line |
| CS19 | Demand signal | `record_market_insight` | Insight row exists; no order |

The 6 surprise scenarios are covered by CS05, CS03, CS06, CS04, CS07 and CS02/CS09 respectively. **Rehearse each of these live in voice at least 3 times.**

---

## 10. Testing strategy
1. **Unit tests** (`test_logic.py`): unit parser (30+ phrases), stock cap, MOQ, pricing totals, priority score, DNC exclusion, cross-sell mapping.
2. **Scripted scenario tests** (`tests/scenarios/*.yaml`): retailer turns as text sent to the agent, with assertions on the **final database state** (orders, callbacks, flags), not on exact wording. Run all 19 plus the 6 surprise scenarios with `python tests/run_scenarios.py`. Put the pass/fail table in the deck.
   - **Report pass^3, not a single pass.** Run each scenario 3 times; it counts as passed only if all 3 runs pass. This is the pass^k reliability measure from the τ-bench family of benchmarks. LLMs aren't deterministic, so one lucky pass proves little. Show both pass@1 and pass^3 in the deck.
   - **Noisy-input variant:** run the same scenarios again with misspelled, STT-style input ("parashoot 500 ml ke pandra"). This tests the §8.4a matching without needing audio.
3. **LLM-simulated retailer** (if time allows): a second LLM plays retailers with random personas (busy, haggling, confused, Tamil speaker) for about 30 conversations. Measure conversion, average turns, guardrail violations. This is an "evaluation harness" talking point for the technical round.
4. **Voice rehearsal:** say the 6 surprise scenarios aloud in Hindi and in English. Note where speech recognition fails, then add aliases to the catalog (for example "parashoot", "saffola gold", "set wet", "livon").

---

## 11. Demo UI (keep it simple; it carries no score on its own)
- **Left:** retailer picker plus today's call queue (priority score and the reason).
- **Centre:** the call: big Start Call button, live transcript bubbles, language badge, current state.
- **Right:** retailer context card, live cart with running total, an events feed (callback, escalation, complaint, insight), and the final order JSON.
- A "text mode" toggle as a fallback if the microphone or speech recognition misbehaves during the live test.

---

## 12. Scaling to 5 lakh outlets a day (deliverable B)

**Load maths** (assumptions: 2.5 min average call, 10:00–19:00 window):
- 5,00,000 calls × 2.5 min = 12.5 lakh call-minutes a day.
- Spread evenly over 9 hours: about **2,300 concurrent calls**. 40% of retailers prefer 17:00–19:00, so peak is about 2,00,000 calls in 120 minutes, or about **4,200 concurrent calls**.
- Plan: about 5,000 concurrent channels at peak, using autoscaled stateless call workers plus a queue (Kafka or SQS). An LLM handles about 6–10 turns per call, so about 50–80 lakh LLM calls a day, which makes **prompt caching and small-model routing essential**.

**Architecture at scale**
- **Dialer and campaign service:** the call planner runs nightly and outputs the next day's queue per distributor and window. It respects DND/TRAI rules, consent and retry caps.
- **Telephony:** SIP trunks or a CPaaS provider (Exotel, Knowlarity, Plivo, Twilio India), with media streaming to the voice workers.
- **Voice workers:** streaming STT, then LLM, then streaming TTS, targeting **under 800 ms per turn** (barge-in support, partial transcripts).
- **Data:** a retailer 360 view in Postgres plus a cache (Redis) of each retailer's context. Inventory from the DMS by API or change data capture (CDC), refreshed every 15 minutes or so. Orders pushed to the DMS through an idempotent API.
- **Languages:** one config per language (STT/TTS voice, number words, greeting). Add languages in waves, ordered by number of retailers.
- **Observability:** each call's transcript, tool trace, outcome and cost. Automatic quality checks on 100% of calls with an LLM judge; human QA on a 2% sample.
- **Human in the loop:** an escalation queue that feeds the existing telecaller and field-rep teams. Humans handle exceptions instead of routine calls.
- **Pre-fetching:** while the phone is still ringing, load the retailer's context bundle into Redis: profile, top SKUs, the distributor's live stock for those SKUs, recommended quantities, and the cross-sell pick. Tool calls during the conversation then read from memory (roughly milliseconds), and the LLM wait remains the only significant delay.
- **Cost levers, in order of impact:**
  1. **Prompt caching** of the static prefix (system prompt + tools, about 70–80% of input tokens per turn). This is why the tools must stay fixed (§8.1a).
  2. **Model routing:** a small, fast model handles routine turns; turns that look like a complaint, an ambiguity or an escalation go to a larger model.
  3. **Intent shortcuts for closing intents only.** For "busy / call later", "not interested" and "do not call", a lightweight classifier triggers fixed, pre-approved replies in each language. Don't cache free-form replies across calls, because they carry retailer-specific facts (prices, history), and reusing them risks giving one retailer's information to another. Measure the share of turns this covers during the pilot instead of assuming a number.

**Rough cost per call** (illustrative assumptions; validate with vendors):
| Component | ₹ per call (2.5 min) |
|---|---|
| Telephony at about ₹0.4–0.6 per min | 1.0–1.5 |
| STT + TTS (Indic) | 1.0–2.0 |
| LLM (mostly a small model, cached prompts) | 0.5–1.5 |
| Infrastructure and observability | 0.2–0.5 |
| **Total** | **about ₹3–5.5 per call** |

**Human telecaller comparison** (assumptions: about ₹25k a month fully loaded, about 100 connected calls a day, 26 days): about **₹10 or more per call**. Capacity is about 2,600 calls per person per month, so 5 lakh calls a day would need about 5,000 telecallers.

**Cost per order** = cost per call ÷ conversion rate. At 40% conversion that is about ₹8–14 per AI order. Present it as a sensitivity table (conversion 25/40/55% × cost per call ₹3/4/5).

---

## 13. Business impact (deliverable D)

| Metric | Mechanism | How to measure in a pilot |
|---|---|---|
| Retailer engagement | Every eligible outlet is called on its own buying cycle, in its own window and language | Reach % and connect % against human calls |
| Calling productivity | Parallel calling; humans handle exceptions only | Calls per day per ₹ spent |
| Order conversion | Calls timed to when stock is due, with the last order as an anchor | Orders ÷ connected calls |
| Average order value | Suggested quantity plus one relevant cross-sell or trade-up | AOV against the control group |
| Assortment penetration | Cross-sell into brands the retailer has never bought (Livon, Set Wet, Oats) | Distinct SKUs per outlet per month |
| Cost per order | ₹3–5.5 per call against ₹10 or more | Total cost ÷ orders |
| Market intelligence | Every call captures competitor, scheme and demand signals (CS19) | Insights per 100 calls |

**Pilot design:** 2 distributors × 2 languages, 4 weeks. Split the AI channel against the human channel by matched retailers (an A/B test). Go/no-go criteria: conversion at least 90% of the human rate, AOV at least the human rate, order accuracy at least 99%, complaint rate no higher than the human channel.

---

## 14. From prototype to production (deliverable E)

| Phase | Duration | What |
|---|---|---|
| 0. Prototype | Now | This build |
| 1. Pilot | 8–12 weeks | Real telephony, DMS integration for 2 distributors, Hindi plus 1 regional language, consent capture, human escalation desk, A/B test |
| 2. Regional rollout | 3–6 months | 5+ languages, voice tuned to each language, live inventory, scheme/promotion engine, WhatsApp follow-ups with order confirmations |
| 3. National scale | 6–12 months | 5 lakh calls a day, multi-region infrastructure, model routing and cost optimisation, demand forecasting feeding recommendations |

**Prerequisites:** consent and TRAI/DND compliance, DPDP Act data handling, approved scheme catalogue, distributor buy-in, a SKU alias dictionary per region, a defined escalation SLA, and change management for the sales team (AI supports reps rather than replacing them).

**Risks and mitigations:** STT errors on noisy shop floors → confirm by reading back, two-try limit. Hallucinated prices or promises → tool-only facts plus an output validator. Retailer pushback against robots → disclose that it's an AI and offer a human at any time. Stale stock → order is subject to distributor confirmation, plus near-real-time sync.

---

## 15. Day-by-day schedule

### Day 1: Sun 7 Dec (today, evening), foundation
- [ ] Choose the LLM provider and get an API key. Set up the Python environment (`fastapi uvicorn pandas openpyxl rapidfuzz jellyfish pyyaml` + the LLM SDK)
- [ ] `db.py`: load Excel into SQLite; create output tables
- [ ] `data_quality.py`: generate the report
- [ ] `catalog.py` (alias dictionary, rapidfuzz, phonetic tie-breaker, N-best input), `units.py` plus unit tests

### Day 2: Mon 8 Dec, agent core (text-only first)
- [ ] `call_planner.py`, `recommender.py` (including volume-equivalent substitution), `escalation.py`
- [ ] `session.py` state machine with `ALLOWED_TOOLS_BY_STATE` and a fixed tool list; `tools.py` with all guardrails
- [ ] `prompts.py`, `llm.py`, and a CLI text chat loop (`python -m app.agent.cli R003`)
- [ ] Write the 25 scenario YAMLs; get **at least 20 passing** in text mode

### Day 3: Tue 9 Dec, voice, UI, hardening
- [ ] FastAPI WebSocket plus `index.html`: mic → STT (N-best) → backend → TTS, transcript, cart, events
- [ ] Barge-in with truncation of the last assistant turn; latency fillers in each language; test with headphones
- [ ] Run the scenario harness with pass^3 and the noisy-input variant
- [ ] Language switching for the STT/TTS locale; test Hindi, English, Hinglish, Tamil
- [ ] All 25 scenarios passing; voice rehearsal of the 6 surprise scenarios; fix STT aliases
- [ ] (Stretch) A phone call via Vapi or Retell to your own number
- [ ] **Record the backup demo video** (about 5 min: normal order plus 3 surprise scenarios)

### Day 4: Wed 10 Dec, deliverables and submission
- [ ] Architecture diagram (clean version of §4)
- [ ] Deck of about 12–15 slides (outline below)
- [ ] README: setup in 3 commands, a `.env.example`, a screenshot
- [ ] Final scenario-test run and a screenshot of the results table
- [ ] Submit by **afternoon**, leaving a buffer before end of day

**Cut rules if time runs short**, in order: drop the LLM retailer simulator → drop real telephony → drop the phonetic matching (keep the alias dictionary) → drop barge-in (keep the fillers) → drop Tamil (keep Hindi and English). **Never cut** the scenario tests, the order guardrails or the backup video.

---

## 16. Deck outline (Round 1: presentation)
1. Title and one-line thesis: "An intelligent sales channel, not a robocall"
2. The problem in GT telecalling (reach, language, transactional calls, missed cross-sell)
3. Solution overview plus a **live demo or video** (keep the demo early)
4. Architecture (§4) and the reasons for the stack choices
5. Design principle: "LLM talks, code decides". The guardrails. **Evidence:** τ-Voice (Ray et al., ICML 2026, arXiv 2603.13686) found that voice agents reach only 26–38% on grounded customer-service tasks under realistic noise and accents, against about 85% for a text agent on the same tasks. Moving the correctness-critical parts into code with tool checks is the defence. Two caveats to state when asked: that benchmark tested end-to-end speech-to-speech models, not a speech-to-text → LLM → text-to-speech pipeline like this one, and Sierra has since reported the gap narrowing.
6. Business logic: when to call, what to recommend, how much, when to cross-sell, when to escalate (§7, with formulas)
7. Data insights and data-quality traps found (the DNC flag on the example retailer, the missing box conversion)
8. Exception handling: the 19-scenario matrix plus test results
9. Business impact and KPIs (§13)
10. Scale to 5 lakh a day: load maths, architecture, cost per order (§12)
11. Pilot design and production roadmap (§14)
12. Risks, compliance, and the role of humans
13. Close: what I'd build next

## 17. Round 2 (technical) preparation
Be ready to explain:
- Why tool-calling and a state machine instead of a pure prompt
- Why the tool list is identical every turn: state-aware masking keeps the prompt-cache prefix stable (§8.1a)
- Barge-in truncation: why the conversation history must hold only the words the retailer actually heard (§8.4b)
- N-best transcripts plus alias and phonetic matching, and why a low-confidence match never becomes an order line (§8.4a)
- pass^3 against pass@1, and why consistency matters more than a single demo run
- How hallucinated prices or orders are prevented
- How the latency budget splits across STT, LLM and TTS
- Prompt caching and model routing for cost
- How a new language is added
- How the agent is evaluated before release (the scenario harness plus an LLM judge)
- Idempotent order push to the DMS
- What happens when the call drops mid-order (session persisted, callback created, no partial order)
- PII and the identity gate

Be ready to change the code live: for example, add a new SKU alias or a new escalation rule in under 5 minutes.
