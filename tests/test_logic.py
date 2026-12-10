"""Deterministic tests: no LLM, no network. Run with `python -m pytest -q`."""
from __future__ import annotations

import asyncio
from datetime import time
from types import SimpleNamespace

import pytest

from app import config
from app.agent.llm import Agent
from app.agent.session import State
from app.agent.tools import TOOLS
from app.db import Store
from app.logic.call_planner import CallPlanner
from app.logic.catalog import Catalog
from app.logic.recommender import Recommender, suggested_quantity
from app.logic.units import parse_quantity, volume_to_packs

RID = "R003"  # Friends Provisions, Delhi, Hindi, distributor D001


@pytest.fixture()
def store():
    return Store(":memory:")


@pytest.fixture()
def agent(store):
    return Agent(store, client=object(), provider="anthropic")


@pytest.fixture()
def call(agent):
    s = agent.new_session(RID)
    agent.tools.run(s, "confirm_identity", {"is_named_retailer": True, "spoke_to": "owner"})
    return agent, s


def run(agent, s, name, **args):
    return agent.tools.run(s, name, args)


# ---------------------------------------------------------------- units (CS07, CS11, CS04)
@pytest.mark.parametrize("phrase,status,qty,unit", [
    ("500 ml ke 15", "ok", 15, "piece"),
    ("pandrah de dijiye", "ok", 15, "piece"),
    ("ek dozen", "ok", 12, "piece"),
    ("aadha dozen", "ok", 6, "piece"),
    ("2 dozen", "ok", 24, "piece"),
    ("10 litre bhej dena", "ok", 10, "litre"),
    ("Saffola Gold 1 litre ke 10", "ok", 10, "piece"),
    ("pandrah... nahi, bees", "ok", 20, "piece"),
    ("make it 15 instead of 10", "ok", 15, "piece"),
    ("10 ki jagah 15", "ok", 15, "piece"),
    ("2 boxes bhej do", "needs_unit", None, None),
    ("do peti", "needs_unit", None, None),
    ("send a few more than last time", "relative", None, None),
    ("thoda zyada bhej dena", "relative", None, None),
    ("15-20 bhej do", "range", None, None),
    ("bhej do", "no_quantity", None, None),
    ("pichhli baar jitna", "same_as_last", None, None),
])
def test_parse_quantity(phrase, status, qty, unit):
    p = parse_quantity(phrase)
    assert p.status == status, p
    if qty is not None:
        assert p.quantity == qty and p.unit == unit


def test_volume_to_packs():
    assert volume_to_packs(10, "litre", "1 litre")[0] == 10
    assert volume_to_packs(10, "litre", "5 litre")[0] == 2
    assert volume_to_packs(3, "litre", "5 litre")[0] is None
    assert volume_to_packs(1, "kg", "500 g")[0] == 2


# ---------------------------------------------------------------- catalogue (CS12, CS18)
@pytest.mark.parametrize("query,status,first", [
    ("Parachute 500 ml", "exact", "P001"),
    ("parashoot 500ml", "exact", "P001"),
    ("para shoot 200 ml", "exact", "P002"),
    ("Parachute small bottle", "ambiguous", "P002"),
    ("safula gold 5 litre", "exact", "P007"),
    ("Saffola Gold", "ambiguous", None),
    ("set wet gel", "exact", "P014"),
    ("Parachute hair cream", "exact", "P016"),
    ("Dabur amla", "none", None),
])
def test_catalog(store, query, status, first):
    r = Catalog(store.products).resolve(query)
    assert r.status == status, r.as_dict()
    if first:
        assert r.candidates[0].sku_id == first


def test_catalog_uses_n_best(store):
    r = Catalog(store.products).resolve(["para shut five hundred", "parachute 500 ml"])
    assert r.status == "exact" and r.candidates[0].sku_id == "P001"


# ---------------------------------------------------------------- business logic
def test_dnc_retailers_never_queued(store):
    q = CallPlanner(store).queue(time(17, 30), include_all=True)
    blocked = {x["retailer_id"] for x in q if x["blocked_reason"]}
    assert {"R001", "R025", "R082"} <= blocked
    assert not any(x["eligible"] for x in q if x["retailer_id"] in {"R001", "R025", "R082"})


def test_suggested_quantity_capped_by_stock():
    assert suggested_quantity(10, 10, 30, 1, 4) == 4
    assert suggested_quantity(10, 10, 30, 1, 100) == 10


def test_substitute_is_volume_equivalent(store):
    subs = Recommender(store).substitute(RID, "P001", 10)   # 10 x 500 ml = 5 L
    assert subs[0]["sku_id"] in {"P002", "P003"}
    by = {s["sku_id"]: s for s in subs}
    assert by["P003"]["qty"] == 5 and by["P003"]["value_inr"] == 1640
    assert by["P002"]["qty"] == 25 and by["P002"]["value_inr"] == 2100


def test_cross_sell_in_stock_and_relevant(store):
    cs = Recommender(store).cross_sell(RID, set())
    assert cs is None or cs["available_stock"] > 0


# ---------------------------------------------------------------- tools + state machine
def test_identity_gate(agent):
    s = agent.new_session(RID)
    r = run(agent, s, "get_recommendations")
    assert r["error"] == "NOT_ALLOWED_IN_STATE"
    r = run(agent, s, "confirm_identity", is_named_retailer=False, spoke_to="neighbour")
    assert s.state == State.WRONG_PERSON and "recent_purchases" not in r
    assert run(agent, s, "search_products", query="parachute", alternatives=[])["error"] == "NOT_ALLOWED_IN_STATE"


def test_cs01_happy_path_and_order_record(call):
    agent, s = call
    assert run(agent, s, "add_item", sku_id="P001", quantity=15, unit="piece",
               retailer_phrase="500 ml ke 15", source="retailer_request")["ok"]
    assert run(agent, s, "confirm_order", retailer_confirmation="haan")["error"] == "NOT_ALLOWED_IN_STATE"
    rb = run(agent, s, "read_back_order")
    assert rb["total_inr"] == 15 * 176
    r = run(agent, s, "confirm_order", retailer_confirmation="haan confirm kar dijiye")
    assert r["ok"]
    o = agent.store.orders(s.call_id)[0]
    assert o["retailer_id"] == RID and o["distributor_id"] == "D001"
    assert o["lines"][0]["sku_id"] == "P001" and o["lines"][0]["qty_units"] == 15
    assert o["order_value_inr"] == 2640 and o["confirmation_status"] == "CONFIRMED"


def test_cs03_out_of_stock(agent, store):
    store.set_stock("D001", "P001", 0)
    s = agent.new_session(RID)
    run(agent, s, "confirm_identity", is_named_retailer=True, spoke_to="")
    r = run(agent, s, "add_item", sku_id="P001", quantity=10, unit="piece", retailer_phrase="10", source="retailer_request")
    assert r["error"] == "OUT_OF_STOCK" and r["substitutes"]
    assert "P001" not in s.cart


def test_cs04_cs17_change_after_readback_requires_new_readback(call):
    agent, s = call
    run(agent, s, "add_item", sku_id="P001", quantity=10, unit="piece", retailer_phrase="10", source="retailer_request")
    run(agent, s, "read_back_order")
    assert run(agent, s, "update_item", sku_id="P001", quantity=15, unit="piece", retailer_phrase="nahi 15 kar do")["ok"]
    assert s.state == State.ORDERING and not s.readback_valid
    assert run(agent, s, "confirm_order", retailer_confirmation="haan")["error"] == "NOT_ALLOWED_IN_STATE"
    run(agent, s, "read_back_order")
    assert run(agent, s, "confirm_order", retailer_confirmation="haan")["ok"]
    assert agent.store.orders(s.call_id)[0]["lines"][0]["qty_units"] == 15


def test_cs07_box_is_never_guessed(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="P001", quantity=2, unit="piece", retailer_phrase="2 boxes", source="retailer_request")
    assert r["error"] == "UNIT_UNCLEAR" and not s.cart
    r = run(agent, s, "add_item", sku_id="P001", quantity=2, unit="box", retailer_phrase="", source="retailer_request")
    assert r["error"] == "UNIT_UNCLEAR"


def test_cs11_relative_quantity_rejected(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="P001", quantity=8, unit="piece",
            retailer_phrase="few more than last time", source="retailer_request")
    assert r["error"] == "QUANTITY_UNCLEAR"


def test_quantity_mismatch_caught(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="P001", quantity=12, unit="piece", retailer_phrase="pandrah", source="retailer_request")
    assert r["error"] == "QUANTITY_MISMATCH"


def test_litres_converted_to_packs(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="P006", quantity=10, unit="litre", retailer_phrase="10 litre",
            source="cross_sell")
    if r["ok"]:
        assert s.cart["P006"].qty_units == 10
    else:  # P006 stock at D001 may be below 10 - then the stock cap must be what stopped it
        assert r["error"] == "STOCK_LIMIT"


def test_cs13_stock_cap(call):
    agent, s = call
    avail = int(agent.store.stock("D001", "P001")["Available_Stock_Units"])
    args = dict(sku_id="P001", quantity=avail + 5, unit="piece", retailer_phrase=str(avail + 5),
                source="retailer_request")
    r = run(agent, s, "add_item", **args)
    if r.get("error") == "QUANTITY_CONFIRM":   # large numbers are read back first; the retailer confirms
        r = run(agent, s, "add_item", **args)
    assert r["error"] == "STOCK_LIMIT" and r["available_stock"] == avail


def test_misheard_lakh_is_never_added(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="P001", quantity=10, unit="piece",
            retailer_phrase="Parachute 10 lakh bhej do", source="retailer_request")
    assert r["error"] == "QUANTITY_CONFIRM" and "P001" not in s.cart
    r = run(agent, s, "add_item", sku_id="P001", quantity=1000000, unit="piece",
            retailer_phrase="10,00,000", source="retailer_request")
    assert r["error"] == "QUANTITY_CONFIRM" and "P001" not in s.cart


def test_outlier_quantity_needs_one_read_back(call):
    agent, s = call
    usual = next(h for h in agent.store.history(s.retailer_id) if h["SKU_ID"] == "P001")["Last_Order_Quantity_Units"] \
        if any(h["SKU_ID"] == "P001" for h in agent.store.history(s.retailer_id)) else 0
    big = max(config.MAX_PLAUSIBLE_QTY, 5 * int(usual)) + 1
    agent.store.set_stock("D001", "P001", big + 100)
    args = dict(sku_id="P001", quantity=big, unit="piece", retailer_phrase=f"{big} piece", source="retailer_request")
    assert run(agent, s, "add_item", **args)["error"] == "QUANTITY_CONFIRM"
    assert run(agent, s, "add_item", **args)["ok"]          # retailer said "haan, sahi hai"
    assert s.cart["P001"].qty_units == big


def test_cross_sell_offered_once(call):
    agent, s = call
    run(agent, s, "add_item", sku_id="P001", quantity=5, unit="piece", retailer_phrase="5", source="retailer_request")
    first = run(agent, s, "get_recommendations")
    second = run(agent, s, "get_recommendations")
    assert second["cross_sell"] is None
    if first["cross_sell"]:
        assert "already offered" in second["cross_sell_note"]


def test_cs16_do_not_call(call):
    agent, s = call
    run(agent, s, "set_do_not_call", reason="retailer asked")
    assert agent.store.retailer(RID)["Do_Not_Call_Flag"] == "Yes"
    assert not CallPlanner(agent.store).assess(agent.store.retailer(RID))["eligible"]


def test_end_call_discards_unconfirmed_cart(call):
    agent, s = call
    run(agent, s, "add_item", sku_id="P001", quantity=5, unit="piece", retailer_phrase="5", source="retailer_request")
    run(agent, s, "end_call", outcome="no_order", summary="dropped")
    assert s.state == State.CLOSED and not agent.store.orders(s.call_id)
    assert agent.store.events(s.call_id, "call_log")[0]["payload"]["unconfirmed_cart_discarded"]


def test_tools_are_stable_and_strict():
    names = [t["name"] for t in TOOLS]
    assert names == sorted(names) and len(names) == 15
    for t in TOOLS:
        sch = t["input_schema"]
        assert t["strict"] and sch["additionalProperties"] is False
        assert sorted(sch["required"]) == sorted(sch["properties"])


# ---------------------------------------------------------------- agent loop with a scripted fake model
def _resp(*blocks, stop="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=0, output_tokens=5))


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _tool(i, name, inp):
    return SimpleNamespace(type="tool_use", id=i, name=name, input=inp)


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def test_agent_loop_end_to_end(store):
    script = [
        _resp(_text("[hi-IN] Namaste! Kya main Friends Provisions se baat kar raha hoon?")),
        _resp(_tool("t1", "confirm_identity", {"is_named_retailer": True, "spoke_to": "owner"}), stop="tool_use"),
        _resp(_text("[hi-IN] Dhanyavaad ji. Parachute 500 ml ka stock kaisa hai?")),
        _resp(_tool("t2a", "check_stock", {"sku_id": "P001", "quantity_wanted": 15}),
              _tool("t2", "add_item", {"sku_id": "P001", "quantity": 15, "unit": "piece",
                                       "retailer_phrase": "500 ml ke 15", "source": "retailer_request"}),
              _tool("t3", "read_back_order", {}), stop="tool_use"),
        _resp(_text("[hi-IN] Parachute 500 ml ke 15 piece, kul 2640 rupaye. Confirm kar doon?")),
        _resp(_tool("t4", "confirm_order", {"retailer_confirmation": "haan"}), stop="tool_use"),
        _resp(_text("[en-IN] Thank you! Your order is placed."),
              _tool("t5", "end_call", {"outcome": "order_placed", "summary": "15 x P001"}), stop="tool_use"),
    ]
    fake = FakeClient(script)
    agent = Agent(store, client=fake, provider="anthropic")
    s = agent.new_session(RID)
    events = []

    async def emit(e):
        events.append(e)

    async def go():
        await agent.start_call(s, emit)
        await agent.handle_utterance(s, "haan ji bol raha hoon", emit, alternatives=["haan ji bol raha hu"], confidence=0.9)
        await agent.handle_utterance(s, "500 ml ke 15 bhej do", emit)
        await agent.handle_utterance(s, "haan", emit)
    asyncio.run(go())

    says = [e for e in events if e["type"] == "say" and not e["filler"]]
    assert says[0]["lang"] == "hi-IN" and not says[0]["text"].startswith("[")
    assert says[-1]["lang"] == "en-IN"                       # language switch followed
    assert s.state == State.CLOSED and s.outcome == "order_placed"
    assert store.orders(s.call_id)[0]["order_value_inr"] == 2640
    # cache-friendliness: identical system + tools on every request, history append-only
    first = fake.calls[0]
    for c in fake.calls[1:]:
        assert c["system"] == first["system"] and c["tools"] == first["tools"]
    roles = [m["role"] for m in s.messages]
    assert all(a != b for a, b in zip(roles, roles[1:]))     # strict alternation
    assert any(e["type"] == "say" and e["filler"] for e in events)  # filler before slow tool


def test_barge_in_is_appended_not_edited(store):
    fake = FakeClient([_resp(_text("[hi-IN] Namaste ji, main Marico se bol raha hoon, kya aap...")),
                       _resp(_text("[hi-IN] Ji, main Marico ka AI sales assistant hoon."))])
    agent = Agent(store, client=fake, provider="anthropic")
    s = agent.new_session(RID)
    asyncio.run(agent.start_call(s))
    before = repr(s.messages[1])
    asyncio.run(agent.handle_utterance(s, "kaun bol raha hai?", heard_text="Namaste ji, main Marico"))
    assert repr(s.messages[1]) == before
    assert "only heard" in s.messages[2]["content"][0]["text"]


# ---------------------------------------------------------------- Gemini backend with real google-genai types
def test_gemini_backend_end_to_end(store):
    from google.genai import types as gt

    def resp(*parts):
        return gt.GenerateContentResponse(
            candidates=[gt.Candidate(content=gt.Content(role="model", parts=list(parts)), finish_reason="STOP")],
            usage_metadata=gt.GenerateContentResponseUsageMetadata(prompt_token_count=100, candidates_token_count=10))

    def call(name, args):
        return gt.Part(function_call=gt.FunctionCall(name=name, args=args))

    script = [
        resp(gt.Part(text="[hi-IN] Namaste! Kya main Friends Provisions se baat kar raha hoon?")),
        resp(call("confirm_identity", {"is_named_retailer": True, "spoke_to": "owner"})),
        resp(gt.Part(text="[hi-IN] Dhanyavaad ji, kya chahiye?")),
        resp(call("add_item", {"sku_id": "P001", "quantity": 15, "unit": "piece",
                               "retailer_phrase": "500 ml ke 15", "source": "retailer_request"}),
             call("read_back_order", {})),
        resp(gt.Part(text="[hi-IN] Parachute 500 ml ke 15 piece, 2640 rupaye. Confirm karun?")),
        resp(call("confirm_order", {"retailer_confirmation": "haan"})),
        resp(gt.Part(text="[hi-IN] Dhanyavaad!"), call("end_call", {"outcome": "order_placed", "summary": "ok"})),
    ]
    seen = []

    async def generate_content(model, contents, config):
        seen.append((list(contents), config))
        return script.pop(0)

    fake = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    agent = Agent(store, client=fake, provider="gemini")
    s = agent.new_session(RID)

    async def go():
        await agent.start_call(s)
        await agent.handle_utterance(s, "haan ji")
        await agent.handle_utterance(s, "500 ml ke 15")
        await agent.handle_utterance(s, "haan")
    asyncio.run(go())

    assert s.state == State.CLOSED and store.orders(s.call_id)[0]["order_value_inr"] == 2640
    cfg = seen[0][1]
    assert len(cfg.tools[0].function_declarations) == 15 and cfg.automatic_function_calling.disable
    assert all(c[1] is cfg for c in seen)                          # identical config every request
    fr = [p for c in s.gemini_contents for p in c.parts if p.function_response]
    assert fr and "call_state" in fr[0].function_response.response  # state hint rides in the tool result


# ---------------------------------------------------------------- latency changes: fewer round trips
def test_add_item_resolves_product_text(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="", product_text="parashoot 500 ml", speech_alternatives=[],
            quantity=15, unit="piece", retailer_phrase="500 ml ke 15", source="retailer_request")
    assert r["ok"] and r["added"]["sku_id"] == "P001"


def test_add_item_ambiguous_text_asks(call):
    agent, s = call
    r = run(agent, s, "add_item", sku_id="", product_text="Parachute chhoti bottle", speech_alternatives=[],
            quantity=8, unit="piece", retailer_phrase="8 piece", source="retailer_request")
    assert r["error"] == "PRODUCT_UNCLEAR" and len(r["candidates"]) > 1 and not s.cart


def test_first_add_carries_cross_sell_once(call):
    agent, s = call
    r1 = run(agent, s, "add_item", sku_id="P001", product_text="", speech_alternatives=[], quantity=5,
             unit="piece", retailer_phrase="5", source="retailer_request")
    r2 = run(agent, s, "add_item", sku_id="P002", product_text="", speech_alternatives=[], quantity=5,
             unit="piece", retailer_phrase="5", source="retailer_request")
    assert "cross_sell" not in r2 and s.cross_sell_offered
    assert run(agent, s, "get_recommendations")["cross_sell"] is None


def test_silent_hangup_gets_spoken_goodbye(store):
    fake = FakeClient([_resp(_tool("t1", "end_call", {"outcome": "no_order", "summary": "x"}), stop="tool_use")])
    agent = Agent(store, client=fake, provider="anthropic")
    s = agent.new_session(RID)
    said = []

    async def emit(e):
        if e["type"] == "say":
            said.append(e["text"])
    asyncio.run(agent.start_call(s, emit))
    assert said and "Dhanyavaad" in said[-1]


def test_speech_post_correction_snaps_brand_names():
    from app.stt import snap_vocab
    assert snap_vocab("Liven Serum 50 ml") == "Livon Serum 50 ml"
    assert snap_vocab("Parchute coconut oil") == "Parachute coconut oil"
    assert snap_vocab("Sett wet hair gel") == "Set Wet hair gel"
    assert snap_vocab("I never said that") == "I never said that"      # ordinary words untouched
    assert snap_vocab("set it to ten") == "set it to ten"
