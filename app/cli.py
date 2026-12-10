"""Text-mode call in the terminal - the fastest way to test the agent without voice.

    python -m app.cli R003            # you play the retailer
    python -m app.cli R003 --debug    # also print tool calls and results
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from app.agent.llm import Agent
from app.db import Store


async def main(rid: str, debug: bool) -> None:
    store = Store()
    agent = Agent(store)
    s = agent.new_session(rid)
    blocked = agent.call_blocked_reason(s)
    if blocked:
        print(f"BLOCKED: {blocked}")
        return

    async def emit(e: dict) -> None:
        if e["type"] == "say":
            tag = "…" if e["filler"] else ""
            print(f"\n  AGENT [{e['lang']}] {tag}{e['text']}")
        elif e["type"] == "tool" and debug:
            print(f"    · {e['name']}({json.dumps(e['input'], ensure_ascii=False)}) -> "
                  f"{json.dumps(e['result'], ensure_ascii=False)[:300]}")
        elif e["type"] == "usage" and debug:
            print(f"    · model call {e.get('ms', 0)} ms  (tokens in={e['input']} cached={e['cache_read']} out={e['output']})")
        elif e["type"] == "error":
            print(f"\n  ERROR: {e['message']}")
        elif e["type"] == "ended":
            print(f"\n=== call ended: {e['outcome']} ===")
            if e.get("order"):
                print(json.dumps(e["order"], indent=2, ensure_ascii=False))

    print(f"[AI provider: {agent.backend.name} / {getattr(agent.backend, 'model', '')}]")
    print(f"Calling {s.retailer['Retailer_Name']} ({rid}) - {s.retailer['Preferred_Language']}. "
          "You are the retailer. Type 'quit' to hang up.")
    await agent.start_call(s, emit)
    while s.state.value != "CLOSED":
        try:
            text = input("\nRETAILER> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if text:
            await agent.handle_utterance(s, text, emit)
    print("\nEvents:", json.dumps([{k: v for k, v in ev.items() if k != 'created_at'} for ev in s.events],
                                  indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("retailer_id", nargs="?", default="R003")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(a.retailer_id, a.debug))
