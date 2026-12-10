"""The agent loop: one retailer utterance in -> spoken replies, tool calls and state out.

Provider-neutral: the LLM call and history format live in backends.py (Claude or
Gemini). This loop owns the voice behaviour: language tags, latency fillers, tool
execution against the state machine, and barge-in notes. Design notes:
- A manual tool loop, because the dispatcher must check every tool call against the
  call state before it runs, and speech is emitted between tool calls.
- History is append-only. A barge-in is reported in the next user message ("they only
  heard …") instead of editing the earlier agent turn.
"""
from __future__ import annotations

import random
import re
import time
from typing import Any, Awaitable, Callable

from app import config
from app.agent.backends import BackendError, make_backend
from app.agent.prompts import call_start_message
from app.agent.session import CallSession, State
from app.agent.tools import ToolExecutor
from app.db import Store
from app.logic.catalog import Catalog
from app.logic.recommender import Recommender

Emit = Callable[[dict], Awaitable[None]]
LANG_TAG = re.compile(r"^\s*\[([a-z]{2}-IN)\]\s*")


async def _noop(_: dict) -> None:
    return None


class Agent:
    def __init__(self, store: Store, client: Any | None = None, provider: str | None = None, backend=None):
        self.store = store
        self.catalog = Catalog(store.products)
        self.recommender = Recommender(store)
        self.tools = ToolExecutor(store, self.catalog, self.recommender)
        self.backend = backend or make_backend(provider, client)

    # ---------------------------------------------------------------- public API
    def new_session(self, retailer_id: str) -> CallSession:
        r = self.store.retailer(retailer_id)
        if r is None:
            raise ValueError(f"Unknown retailer {retailer_id}")
        lang = config.LANG_CODES.get(r["Preferred_Language"], "hi-IN")
        return CallSession(retailer_id=retailer_id, retailer=r, language=lang)

    def call_blocked_reason(self, s: CallSession) -> str | None:
        if str(s.retailer["Do_Not_Call_Flag"]).strip().lower() == "yes":
            return f"{s.retailer['Retailer_Name']} ({s.retailer_id}) has the do-not-call flag set. The agent will not call."
        return None

    async def start_call(self, s: CallSession, emit: Emit = _noop) -> None:
        s.transcript.append({"role": "system", "text": "call connected"})
        self.backend.add_user_text(s, [call_start_message(s.retailer, s.language)])
        await self._run(s, emit)

    async def handle_utterance(self, s: CallSession, text: str, emit: Emit = _noop,
                               alternatives: list[str] | None = None, confidence: float | None = None,
                               heard_text: str | None = None) -> None:
        if s.state == State.CLOSED:
            return
        s.transcript.append({"role": "retailer", "text": text})
        lines = []
        if heard_text is not None:
            lines.append(f"[The retailer interrupted you. They only heard: \"{heard_text.strip()}\" - "
                         "the rest of your last reply was NOT heard.]")
        lines.append(f"Retailer: {text}")
        alts = [a for a in (alternatives or []) if a and a.strip() and a.strip() != text.strip()]
        if alts:
            lines.append(f"[Speech recognition alternatives: {' | '.join(alts)}]")
        if confidence is not None and confidence < config.STT_LOW_CONFIDENCE:
            s.unclear_turns += 1
            lines.append(f"[Low speech-recognition confidence ({confidence:.2f}). Confirm any product or quantity "
                         "before acting on it.]")
        elif confidence is not None:
            s.unclear_turns = 0
        self.backend.add_user_text(s, ["\n".join(lines)])
        await self._run(s, emit)

    # ---------------------------------------------------------------- internals
    async def _say(self, s: CallSession, emit: Emit, raw: str, filler: bool = False) -> None:
        text = raw.strip()
        m = LANG_TAG.match(text)
        if m:
            s.language = m.group(1)
            text = text[m.end():].strip()
        text = re.sub(r"</?call_state>.*", "", text, flags=re.S).strip()  # never voice system notes
        if not text:
            return
        if not filler:
            s.transcript.append({"role": "agent", "text": text, "lang": s.language})
        await emit({"type": "say", "text": text, "lang": s.language, "filler": filler})

    async def _run(self, s: CallSession, emit: Emit) -> None:
        filler_sent = False

        async def status(msg: str) -> None:
            await emit({"type": "status", "message": msg})
        s.status_cb = status
        for _ in range(config.MAX_TOOL_ROUNDS):
            t0 = time.perf_counter()
            try:
                turn = await self.backend.generate(s)
            except BackendError as e:
                await emit({"type": "error", "message": str(e)})
                return
            await emit({"type": "usage", **(turn.usage or {"input": 0, "cache_read": 0, "output": 0}),
                        "ms": round((time.perf_counter() - t0) * 1000)})
            if turn.text:
                await self._say(s, emit, turn.text)
            if turn.refused:
                self.tools._event(s, "escalation", {"reason": "model declined to continue", "category": "other",
                                                    "priority": "normal"})
                await self._say(s, emit, "[en-IN] I'm sorry, let me have a colleague call you back shortly.")
                return
            if turn.paused:
                continue
            if not turn.tool_calls:
                break

            if not turn.text and not filler_sent and s.state != State.GREETING \
                    and any(tc.name in config.SLOW_TOOLS for tc in turn.tool_calls):
                pool = config.FILLERS.get(s.language) or config.FILLERS["en-IN"]
                await self._say(s, emit, random.choice(pool), filler=True)
                filler_sent = True

            results = []
            for tc in turn.tool_calls:
                result = self.tools.run(s, tc.name, tc.args)
                await emit({"type": "tool", "name": tc.name, "input": tc.args, "result": result})
                results.append((tc, result))
            await emit({"type": "state", **s.snapshot()})

            if s.state == State.CLOSED:
                if not turn.text:  # the model hung up silently - never leave the retailer without a goodbye
                    g = config.GOODBYES.get(s.language) or config.GOODBYES["en-IN"]
                    await self._say(s, emit, g["order" if s.order else "none"])
                self.backend.add_tool_results(s, results, final=True)
                await emit({"type": "ended", "outcome": s.outcome, "order": s.order})
                return
            self.backend.add_tool_results(s, results)
        await emit({"type": "state", **s.snapshot()})
