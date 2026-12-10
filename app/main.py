"""FastAPI app: the voice call over WebSocket, plus REST endpoints for the dashboard and
a DMS-style order API.

    uvicorn app.main:app --reload      then open http://localhost:8000
"""
from __future__ import annotations

import asyncio
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.agent.llm import Agent
from app.agent.session import State
from app.data_quality import report as dq_report
from app.db import Store
from app.logic.call_planner import CallPlanner
from app.logic.recommender import Recommender

store = Store()
agent = Agent(store)
planner = CallPlanner(store)
recommender = Recommender(store)
app = FastAPI(title="Marico AI Telecalling Agent")
STATIC = config.ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/queue")
def queue(at: str | None = None, all: bool = False):
    """Today's call queue. `at=17:30` simulates the time of day (calling windows)."""
    now = datetime.strptime(at, "%H:%M").time() if at else None
    return planner.queue(now, include_all=all)


@app.get("/api/retailer/{rid}")
def retailer(rid: str):
    r = store.retailer(rid)
    if not r:
        raise HTTPException(404, "unknown retailer")
    return {"retailer": r, "history": store.history(rid), "due": recommender.due_skus(rid),
            "cross_sell": recommender.cross_sell(rid, set()), "assessment": planner.assess(r)}


@app.get("/api/data-quality")
def data_quality():
    return dq_report(store)


@app.get("/api/orders")
def orders():
    return store.orders()


@app.get("/api/orders/{order_id}")
def order(order_id: str):
    for o in store.orders():
        if o["order_id"] == order_id:
            return o
    raise HTTPException(404, "unknown order")


_stt_state = {"status": "not loaded", "error": None}


def _load_stt():
    try:
        _stt_state["status"] = "loading"
        from app import stt
        stt.warm_up()
        _stt_state["status"] = "ready"
    except Exception as e:  # missing package / download failure: the browser falls back to Chrome's recogniser
        _stt_state.update(status="unavailable", error=f"{type(e).__name__}: {e}"[:300])


@app.on_event("startup")
def _start_stt():
    import os
    import threading
    if os.getenv("MARICO_WHISPER", "on").lower() in ("off", "0", "no"):
        _stt_state["status"] = "disabled (MARICO_WHISPER=off)"
        return
    threading.Thread(target=_load_stt, daemon=True).start()   # loads Whisper while the UI is used


@app.get("/api/stt/status")
def stt_status():
    from app.stt import engine_name
    return {**_stt_state, "model": engine_name()}


@app.post("/api/stt")
async def stt_transcribe(request: Request, lang: str = "hi-IN"):
    """Body: 16 kHz mono 16-bit WAV of one retailer utterance. Returns {"text", "confidence", "ms", ...}."""
    if _stt_state["status"] != "ready":
        raise HTTPException(503, f"Whisper is {_stt_state['status']}" +
                            (f": {_stt_state['error']}" if _stt_state["error"] else ""))
    from app import stt
    data = await request.body()
    return await asyncio.to_thread(stt.transcribe_wav, data, lang)


@app.get("/api/events")
def events(kind: str | None = None):
    return store.events(kind=kind)


@app.websocket("/ws/call")
async def call_ws(ws: WebSocket):
    """Protocol (JSON messages):
    client -> {"type":"start","retailer_id":"R003"}
              {"type":"user","text":..., "alternatives":[...], "confidence":0.83}
              {"type":"barge_in","heard_text":"..."}       (the next "user" message carries it)
              {"type":"hangup"}
    server -> {"type":"say","text","lang","filler"} | {"type":"state",...} | {"type":"tool",...}
              {"type":"usage",...} | {"type":"ended",...} | {"type":"blocked","reason"} | {"type":"error","message"}
    """
    await ws.accept()
    session = None
    heard_text: str | None = None
    lock = asyncio.Lock()  # one turn at a time per call

    async def emit(e: dict):
        await ws.send_json(e)

    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "start":
                session = agent.new_session(msg["retailer_id"])
                reason = agent.call_blocked_reason(session)
                if reason:
                    await emit({"type": "blocked", "reason": reason})
                    session = None
                    continue
                await emit({"type": "state", **session.snapshot()})
                async with lock:
                    await agent.start_call(session, emit)
            elif kind == "barge_in" and session:
                heard_text = msg.get("heard_text", "")
            elif kind == "user" and session and session.state != State.CLOSED:
                async with lock:
                    await agent.handle_utterance(session, msg.get("text", ""), emit,
                                                 alternatives=msg.get("alternatives"),
                                                 confidence=msg.get("confidence"), heard_text=heard_text)
                heard_text = None
            elif kind == "hangup" and session:
                if session.state != State.CLOSED:
                    agent.tools.run(session, "end_call", {"outcome": "no_order",
                                                          "summary": "retailer hung up / call dropped"})
                    await emit({"type": "ended", "outcome": session.outcome, "order": session.order})
                    await emit({"type": "state", **session.snapshot()})
                session = None
    except WebSocketDisconnect:
        if session and session.state != State.CLOSED:  # dropped mid-call: no partial order, log it
            agent.tools.run(session, "end_call", {"outcome": "no_order", "summary": "connection dropped mid-call"})
