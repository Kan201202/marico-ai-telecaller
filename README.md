# Marico AI Telecaller: General Trade replenishment agent

A working prototype of an AI voice agent that calls a General Trade retailer, confirms
who it is speaking to, recommends products from purchase history, checks distributor
stock, captures and confirms an order, and writes a structured order record. All data is
the synthetic workbook in `data/`.

**Submission documents:** [Solution Presentation](docs/Solution_Presentation.pdf) (architecture, stack,
integrations) and [Scalability Approach](docs/Scalability_Approach.pdf) (pilot to 5 lakh retailers). Editable
`.pptx` versions are in `docs/`.

**Design principle: the LLM talks, code decides.** The LLM (Gemini by default, Claude optional) runs the conversation. Every
rule that must hold (stock caps, minimum order quantity, unit clarification, pricing,
read-back before confirmation, the identity check) is plain Python that the model calls
as tools and cannot bypass.

## Run it

```powershell
pip install -r requirements.txt
copy .env.example .env              # then paste your free keys into .env (see below)
uvicorn app.main:app --reload       # open http://localhost:8000 in Chrome or Edge
```

Keys (both free, no card): `GEMINI_API_KEY` from https://aistudio.google.com/apikey runs the agent;
`GROQ_API_KEY` from https://console.groq.com/keys runs Whisper speech recognition in under 1.5 s.
Without a Groq key the app falls back to a local Whisper model on the CPU (slower), and the
**Mic engine** dropdown can always be switched to Chrome's built-in recogniser. `.env` is git-ignored.

- **Voice:** pick a retailer, press **Start call**, then **Mic on**. **Mic engine** = Whisper (Marico vocabulary) or Chrome. Use headphones; the agent's voice coming from speakers can be picked up by the mic as an interruption.
- **Text mode:** type as the retailer in the box under the transcript. It is the backup if the mic or speech recognition fails during a live demo.
- **Terminal:** `python -m app.cli R003 --debug` runs the same agent in the terminal, with a tool trace.

Other commands:

| Command | What it does |
|---|---|
| `python -m pytest -q` | 55 deterministic tests (no API calls): units, SKU matching, business rules, state machine, agent loop with a scripted model |
| `python -m tests.run_scenarios --runs 3` | All 19 workbook scenarios plus the surprise case, with an LLM playing the retailer. Reports pass@1 and pass^3 to `outputs/scenario_results.md` |
| `python -m tests.run_scenarios --noisy` | The same scenarios with misspelt, speech-recognition-style input |
| `python -m tests.run_scenarios --only CS07 --verbose` | One scenario with its full transcript |
| `python -m app.data_quality` | Data-quality findings on the workbook |
| `python -m app.db` | Reset the demo database (clears orders and events) |

| `python -m app.agent.backends --speed` | Latency of the available Gemini models with your key |
| `python -m app.stt clip.wav hi-IN` | Transcribe an audio file with the Marico-tuned Whisper |

Settings (environment variables or `.env`): `MARICO_PROVIDER` (`gemini` / `anthropic`),
`MARICO_GEMINI_MODEL` (default `gemini-3.1-flash-lite`), `MARICO_GEMINI_FALLBACK_MODEL` (used when the
main model is overloaded), `MARICO_STT_ENGINE` (`groq` / `local`), `MARICO_WHISPER=off` to skip loading
Whisper, `MARICO_MODEL` / `MARICO_EFFORT` for the Claude backend.

## Where each requirement is handled

| Brief requirement | Where |
|---|---|
| Voice interaction | `app/stt.py`: Whisper primed with the Marico catalogue + brand-name correction ("Liven" -> Livon); `app/static/index.html`: voice activity detection, text-to-speech, barge-in, status line |
| Retailer identification | `confirm_identity` tool. Purchase history is released only after a "yes" (identity check, CS15) |
| Language adaptation | Starts in `Preferred_Language`; each reply carries a language tag, and the agent follows the retailer's latest language (CS05) |
| Personalisation / recommendations | `app/logic/recommender.py`: due SKUs, suggested quantity = ½ last order + ½ cycle need, capped by stock |
| Inventory awareness | Every add or update checks the retailer's own distributor; volume-equivalent substitutes when short (CS03, CS13) |
| Order capture and validation | `app/logic/units.py` (Hindi/English number words, dozen, self-corrections, boxes → clarify, mis-heard "10 lakh" → confirm; outliers vs the retailer's usual order are read back) and `app/logic/catalog.py` (aliases, fuzzy and phonetic matching, ambiguity → clarify) |
| Order confirmation | `confirm_order` works only right after `read_back_order`, with no change since (CS04, CS17) |
| Structured output | `outputs/orders/*.json`, `GET /api/orders`, and the `orders`/`order_lines` tables |
| Exception handling | Callback, escalation, complaint, do-not-call, market-insight and wrong-number events (`GET /api/events`) |
| When to call | `app/logic/call_planner.py`: do-not-call filter, due ratio, priority score, calling window (`GET /api/queue?at=17:30`) |

## Layout

```
docs/                submission decks (PDF + PPTX)
```


```
app/
  config.py          settings, language codes, latency fillers
  db.py              workbook -> SQLite; orders, events
  data_quality.py    computed data-quality findings
  logic/             units, catalog, recommender, call_planner (deterministic, no LLM)
  agent/
    session.py       call state machine, cart, allowed tools per state
    tools.py         15 tool schemas + implementations (all business rules)
    prompts.py       frozen system prompt (cache-friendly)
    llm.py           provider-neutral agent loop: tool execution + voice events
    backends.py      Gemini (default) and Claude backends; retries, backup model
  stt.py             Whisper speech-to-text with Marico vocabulary biasing (Groq or local)
  main.py            FastAPI: WebSocket /ws/call + REST API
  cli.py             text-mode call
  static/index.html  call screen + operator dashboard
tests/
  test_logic.py      deterministic tests
  run_scenarios.py   LLM-simulated scenario harness (pass^k)
  scenarios/scenarios.yaml
```

## Engineering notes for the technical round

- **The tool list never changes.** The same sorted 15-tool list is sent on every request, and the dispatcher enforces which tools are allowed in the current state. The current state is appended to the end of each user message, not added to the system prompt, so the cached prompt prefix stays valid.
- **History is append-only.** A barge-in is reported in the *next* user message ("they only heard: …"), rather than by editing the earlier assistant turn. Editing it would break the cache and fail the model's history check.
- **Overload fallback.** On Gemini 503 the backend retries once, then switches to a backup model for 5 minutes; the call screen shows the status. The Claude backend uses server-side `fallbacks: "default"`.
- **Speech errors never reach the bill.** Whisper is primed with the catalogue, near-miss brand names are snapped to the catalogue, implausible quantities ("10 lakh") are confirmed, and every order is read back before `confirm_order` is allowed.
- **Clean failures.** A dropped connection logs the call and discards any unconfirmed cart, so no partial order is created. A missing API key gives a clear error instead of a crash.
