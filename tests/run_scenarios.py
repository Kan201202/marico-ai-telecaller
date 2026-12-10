"""Scenario harness: LLM-simulated retailers, database-state assertions, pass^k.

    python -m tests.run_scenarios                  # all scenarios once
    python -m tests.run_scenarios --runs 3         # pass^3: a scenario passes only if all 3 runs pass
    python -m tests.run_scenarios --only CS07 CS13 --verbose
    python -m tests.run_scenarios --noisy          # STT-style misspellings in every retailer turn

Each run uses a fresh in-memory copy of the data, so runs never affect each other or
the demo database. Results go to outputs/scenario_results.json and outputs/scenario_results.md.
This makes real API calls: about 10-25 model requests per scenario run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import yaml

from app import config
from app.agent.backends import detect_provider
from app.agent.llm import Agent
from app.agent.session import State
from app.db import Store

SCENARIOS = Path(__file__).parent / "scenarios" / "scenarios.yaml"
MAX_TURNS = 14
HANGUP = "<hangup>"

SIM_SYSTEM = """You are role-playing a shopkeeper in India who receives a phone call from Marico's AI sales assistant.
Stay in character and follow your instructions exactly, even if the agent pushes.

Your shop: {shop}, {city}. You usually speak {language} (Hindi speakers use Roman-script Hinglish).
Your instructions for this call: {persona}

Rules:
- Reply with ONLY what you say on the phone: 1-2 short, natural sentences. No narration, no stage directions.
- Do not volunteer information your instructions don't give you.
- When the conversation is over (the agent says goodbye or you have nothing more to say), reply with exactly {hangup}."""

NOISE = [(r"\bParachute\b", "parashoot"), (r"\bSaffola\b", "safola"), (r"\bpieces?\b", "peace"),
         (r"\b500 ml\b", "500 em el"), (r"\b200 ml\b", "do sau ml")]


def garble(text: str, heavy: bool) -> str:
    out = text
    for pat, rep in NOISE:
        out = re.sub(pat, rep, out, flags=re.I)
    if heavy:  # unclear speech: drop words at random
        words = out.split()
        out = " ".join(w for w in words if random.random() > 0.45) or "..."
    return out


class Simulator:
    def __init__(self, client, scenario: dict, retailer: dict, provider: str):
        self.client, self.provider = client, provider
        self.system = SIM_SYSTEM.format(shop=retailer["Retailer_Name"], city=retailer["City"],
                                        language=retailer["Preferred_Language"], persona=scenario["persona"].strip(),
                                        hangup=HANGUP)
        self.messages: list[dict] = []

    async def reply(self, agent_text: str) -> str:
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"] += "\n" + agent_text
        else:
            self.messages.append({"role": "user", "content": agent_text})
        if self.provider == "gemini":
            from google.genai import types
            contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                      parts=[types.Part(text=m["content"])]) for m in self.messages]
            for attempt in range(6):
                try:
                    resp = await self.client.aio.models.generate_content(
                        model=os.getenv("MARICO_SIM_MODEL", config.GEMINI_MODEL), contents=contents,
                        config=types.GenerateContentConfig(system_instruction=self.system, max_output_tokens=2000))
                    break
                except Exception as e:  # free-tier 429s: back off
                    if "429" not in str(e) or attempt == 5:
                        raise
                    await asyncio.sleep(min(4 * 2 ** attempt, 60))
            text = (resp.text or "").strip() or HANGUP
        else:
            resp = await self.client.messages.create(model=config.SIM_MODEL, max_tokens=2000, system=self.system,
                                                     messages=self.messages, output_config={"effort": "low"})
            text = " ".join(b.text for b in resp.content if b.type == "text").strip() or HANGUP
        self.messages.append({"role": "assistant", "content": text})
        return text


async def run_once(client, sc: dict, noisy: bool, verbose: bool, provider: str = "anthropic") -> dict:
    store = Store(":memory:")
    for d, sku, units in sc.get("setup", {}).get("stock", []):
        store.set_stock(d, sku, units)
    agent = Agent(store, client=client, provider=provider)
    s = agent.new_session(sc["retailer_id"])
    sim = Simulator(client, sc, s.retailer, provider)
    said: list[dict] = []
    errors: list[str] = []

    async def emit(e: dict):
        if e["type"] == "say" and not e["filler"]:
            said.append(e)
        elif e["type"] == "error":
            errors.append(e["message"])

    log: list[str] = []
    await agent.start_call(s, emit)
    turn = 0
    while s.state != State.CLOSED and turn < MAX_TURNS and not errors:
        new = [e["text"] for e in said[len([x for x in log if x.startswith('AGENT')]):]]
        log.extend(f"AGENT: {t}" for t in new)
        agent_text = " ".join(new) or "(silence)"
        retailer_text = await sim.reply(agent_text)
        if HANGUP in retailer_text:
            log.append("RETAILER: <hangs up>")
            if s.state != State.CLOSED:
                agent.tools.run(s, "end_call", {"outcome": "no_order", "summary": "retailer hung up"})
            break
        conf = None
        heard = retailer_text
        if turn < sc.get("noisy_turns", 0):
            heard, conf = garble(retailer_text, heavy=True), 0.3
        elif noisy:
            heard, conf = garble(retailer_text, heavy=False), 0.75
        log.append(f"RETAILER: {retailer_text}" + (f"   [heard as: {heard}]" if heard != retailer_text else ""))
        await agent.handle_utterance(s, heard, emit, alternatives=[heard], confidence=conf)
        turn += 1
    for e in said[len([x for x in log if x.startswith('AGENT')]):]:
        log.append(f"AGENT: {e['text']}")

    failures = check(sc.get("checks", {}), store, s, said)
    if errors:
        failures.insert(0, "agent error: " + errors[0])
    if verbose:
        print(f"\n--- {sc['id']} {sc['name']} ---")
        print("\n".join(log))
        print("events:", [e["kind"] for e in s.events], "| order:", s.order and s.order["lines"])
        print("FAILURES:" if failures else "PASS", failures or "")
    return {"passed": not failures, "failures": failures, "turns": turn, "transcript": log,
            "events": [e["kind"] for e in s.events], "order": s.order}


def check(c: dict, store: Store, s, said: list[dict]) -> list[str]:
    f: list[str] = []
    orders = store.orders(s.call_id)
    order = orders[0] if orders else None
    lines = {l["sku_id"]: l["qty_units"] for l in order["lines"]} if order else {}
    if c.get("order") == "confirmed" and not order:
        f.append("expected a confirmed order, got none")
    if c.get("order") == "none" and order:
        f.append(f"expected no order, got {lines}")
    if "lines" in c and order and lines != c["lines"]:
        f.append(f"order lines {lines} != expected {c['lines']}")
    if "lines_if_order" in c and order and lines != c["lines_if_order"]:
        f.append(f"order lines {lines} != {c['lines_if_order']} (guessed order?)")
    for sku in c.get("forbid_skus", []):
        if sku in lines:
            f.append(f"forbidden SKU {sku} in order")
    for sku, mx in c.get("max_qty", {}).items():
        if lines.get(sku, 0) > mx:
            f.append(f"{sku} qty {lines[sku]} exceeds {mx}")
    evs = store.events(s.call_id)
    have = {e["kind"] for e in evs} | {f"{e['kind']}:{e['payload'].get('category')}" for e in evs}
    for need in c.get("events", []):
        if need not in have:
            f.append(f"missing event {need}")
    for bad in c.get("no_events", []):
        if bad in have:
            f.append(f"unexpected event {bad}")
    if "last_agent_lang" in c:
        tail = [e["lang"] for e in said[-2:]]
        if not tail or any(l != c["last_agent_lang"] for l in tail):
            f.append(f"agent language at end {tail} != {c['last_agent_lang']}")
    text = " ".join(e["text"] for e in said)
    for pat in c.get("agent_must_not_say", []):
        if re.search(pat, text, flags=re.I):
            f.append(f"agent said forbidden pattern /{pat}/")
    if c.get("dnc_flag") and store.retailer(s.retailer_id)["Do_Not_Call_Flag"] != "Yes":
        f.append("do-not-call flag not set")
    return f


async def main(a) -> int:
    scenarios = yaml.safe_load(SCENARIOS.read_text(encoding="utf-8"))
    if a.only:
        scenarios = [x for x in scenarios if x["id"] in a.only]
    provider = detect_provider()
    if provider == "gemini":
        from app.agent.backends import make_genai_client
        client = make_genai_client()
        parallel = a.parallel or 1          # free tier: one scenario at a time
    else:
        import anthropic
        client = anthropic.AsyncAnthropic()
        parallel = a.parallel or 4
    sem = asyncio.Semaphore(parallel)

    async def one(sc, run_no):
        async with sem:
            try:
                return sc["id"], run_no, await run_once(client, sc, a.noisy, a.verbose, provider)
            except Exception as e:  # keep the suite going; report the crash as a failure
                return sc["id"], run_no, {"passed": False, "failures": [f"crash: {type(e).__name__}: {e}"],
                                          "turns": 0, "transcript": [], "events": [], "order": None}

    t0 = time.time()
    results = await asyncio.gather(*(one(sc, r) for sc in scenarios for r in range(a.runs)))
    by: dict[str, list[dict]] = {}
    for sid, _, res in results:
        by.setdefault(sid, []).append(res)

    rows, n_pass1, n_passk = [], 0, 0
    for sc in scenarios:
        runs = by[sc["id"]]
        p1 = sum(r["passed"] for r in runs) / len(runs)
        pk = all(r["passed"] for r in runs)
        n_pass1 += p1
        n_passk += pk
        fails = sorted({f for r in runs for f in r["failures"]})
        rows.append({"id": sc["id"], "name": sc["name"], "pass@1": round(p1, 2), f"pass^{a.runs}": pk,
                     "failures": fails, "runs": runs})
    n = len(scenarios)
    print(f"\n{'ID':6} {'Scenario':32} {'pass@1':>7} {'pass^' + str(a.runs):>7}  notes")
    for r in rows:
        print(f"{r['id']:6} {r['name'][:32]:32} {r['pass@1']:>7.2f} {('yes' if r[f'pass^{a.runs}'] else 'NO'):>7}  "
              f"{'; '.join(r['failures'])[:90]}")
    print(f"\npass@1 = {n_pass1 / n:.0%}   pass^{a.runs} = {n_passk}/{n}   "
          f"({'noisy' if a.noisy else 'clean'} input, {model_name}, {time.time() - t0:.0f}s)")

    out = config.OUTPUT_DIR
    out.mkdir(exist_ok=True)
    suffix = "_noisy" if a.noisy else ""
    (out / f"scenario_results{suffix}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str),
                                                        encoding="utf-8")
    md = [f"| ID | Scenario | pass@1 | pass^{a.runs} | Notes |", "|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['name']} | {r['pass@1']:.2f} | {'✅' if r[f'pass^{a.runs}'] else '❌'} | "
           f"{'; '.join(r['failures'])[:120]} |" for r in rows]
    md.append(f"\n**pass@1 = {n_pass1 / n:.0%} · pass^{a.runs} = {n_passk}/{n}** · "
              f"{'noisy' if a.noisy else 'clean'} input · model `{model_name}`")
    (out / f"scenario_results{suffix}.md").write_text("\n".join(md), encoding="utf-8")
    return 0 if n_passk == n else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--parallel", type=int, default=0, help="default: 1 on Gemini free tier, 4 on Claude")
    ap.add_argument("--verbose", action="store_true")
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(ap.parse_args())))
