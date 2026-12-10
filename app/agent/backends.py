"""LLM provider backends. The agent loop (llm.py) is provider-neutral; each backend
owns its own message history format and translates to and from it.

  AnthropicBackend - Claude via the Messages API (prompt caching, refusal fallbacks)
  GeminiBackend    - Google Gemini via google-genai (works on the free AI Studio tier)

Both keep history append-only and send an identical system prompt + tool list on every
request (state-aware masking happens in the tool dispatcher, see session.py).
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

from app import config
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.session import CallSession
from app.agent.tools import TOOLS, tool_result_block


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    refused: bool = False
    paused: bool = False
    usage: dict = field(default_factory=dict)


class BackendError(Exception):
    """A provider failure with a message fit to show the operator."""


def detect_provider() -> str:
    explicit = os.getenv("MARICO_PROVIDER", "").strip().lower()
    if explicit in ("anthropic", "claude"):
        return "anthropic"
    if explicit in ("gemini", "google"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return "anthropic"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "anthropic"  # may still work via `ant auth login`


# ======================================================================== Anthropic
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, client: Any | None = None, model: str = config.MODEL, effort: str = config.EFFORT):
        self._client, self.model, self.effort = client, model, effort

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic()
        return self._client

    def add_user_text(self, s: CallSession, texts: list[str]) -> None:
        self._append_user(s, [{"type": "text", "text": t} for t in texts] + [{"type": "text", "text": s.state_hint()}])

    def add_tool_results(self, s: CallSession, results: list[tuple[ToolCall, dict]], final: bool = False) -> None:
        blocks = [tool_result_block(tc.id, r) for tc, r in results]
        if not final:
            blocks.append({"type": "text", "text": s.state_hint()})
        self._append_user(s, blocks)

    def _append_user(self, s: CallSession, blocks: list[dict]) -> None:
        if s.messages and s.messages[-1]["role"] == "user":  # keep strict user/assistant alternation
            s.messages[-1]["content"].extend(blocks)
        else:
            s.messages.append({"role": "user", "content": blocks})

    async def generate(self, s: CallSession) -> Turn:
        import anthropic
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=config.MAX_TOKENS,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS, messages=s.messages, thinking={"type": "adaptive"},
            output_config={"effort": self.effort}, cache_control={"type": "ephemeral"},
        )
        if self.model in FALLBACK_MODELS:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        try:
            resp = await self.client.beta.messages.create(**kwargs)
        except anthropic.APIConnectionError:
            raise BackendError("Network error reaching the Claude API.")
        except anthropic.AuthenticationError:
            raise BackendError("Claude credentials rejected. Run `ant auth login` or set ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            raise BackendError("Rate limited by the Claude API after retries; try again shortly.")
        except anthropic.APIStatusError as e:
            raise BackendError(f"Claude API error {e.status_code}: {e.message}")
        except TypeError as e:  # raised by the SDK when no credentials are configured at all
            if "authentication" not in str(e).lower():
                raise
            raise BackendError("No credentials found. Set GEMINI_API_KEY (free) or ANTHROPIC_API_KEY, "
                               "then restart.")
        s.messages.append({"role": "assistant", "content": resp.content})
        u = getattr(resp, "usage", None)
        return Turn(
            text=" ".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip(),
            tool_calls=[ToolCall(b.id, b.name, b.input if isinstance(b.input, dict) else json.loads(b.input or "{}"))
                        for b in resp.content if getattr(b, "type", None) == "tool_use"],
            refused=resp.stop_reason == "refusal", paused=resp.stop_reason == "pause_turn",
            usage={"input": getattr(u, "input_tokens", 0) or 0, "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                   "output": getattr(u, "output_tokens", 0) or 0} if u else {})


# ======================================================================== Gemini
def _gemini_declarations():
    from google.genai import types
    decls = []
    for t in TOOLS:
        schema = {k: v for k, v in t["input_schema"].items()}
        if schema.get("properties"):
            decls.append(types.FunctionDeclaration(name=t["name"], description=t["description"],
                                                   parameters_json_schema=schema))
        else:
            decls.append(types.FunctionDeclaration(name=t["name"], description=t["description"]))
    return decls


REQUEST_TIMEOUT = 40  # seconds per model request


def make_genai_client():
    """Gemini client with the SDK's silent built-in retries turned OFF (it otherwise retries 429s for minutes
    without telling anyone) and a hard per-request timeout. Our own loop retries visibly instead."""
    from google import genai
    from google.genai import types
    return genai.Client(http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT * 1000, retry_options=types.HttpRetryOptions(attempts=1)))


def _retry_delay(msg: str, default: float) -> float:
    """Google puts the wait it wants in the 429 body, e.g. 'retryDelay': '23s'."""
    import re
    m = re.search(r"retry\w*delay\W+(\d+(?:\.\d+)?)s", msg, flags=re.I) or         re.search(r"retry in (\d+(?:\.\d+)?)\s*s", msg, flags=re.I)
    return min(float(m.group(1)) + 1, 65) if m else default


def _warn(msg: str) -> None:
    import sys
    print(f"    [gemini] {msg}", file=sys.stderr, flush=True)


class GeminiBackend:
    name = "gemini"

    _busy_until: dict[str, float] = {}   # model -> monotonic time until which we skip it (it answered 503)

    def __init__(self, client: Any | None = None, model: str = config.GEMINI_MODEL):
        self._client, self.model = client, model
        self._config = None
        self.use_thinking_level = config.GEMINI_THINKING not in ("", "DEFAULT")

    @property
    def client(self):
        if self._client is None:
            self._client = make_genai_client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
        return self._client

    @property
    def gen_config(self):
        if self._config is None:
            from google.genai import types
            self._config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[types.Tool(function_declarations=_gemini_declarations())],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                max_output_tokens=config.MAX_TOKENS,
                thinking_config=(types.ThinkingConfig(thinking_level=config.GEMINI_THINKING)
                                 if self.use_thinking_level else None),
            )
        return self._config

    def add_user_text(self, s: CallSession, texts: list[str]) -> None:
        from google.genai import types
        parts = [types.Part(text=t) for t in texts] + [types.Part(text=s.state_hint())]
        last = s.gemini_contents[-1] if s.gemini_contents else None
        if last is not None and last.role == "user" and all(p.text is not None for p in last.parts):
            last.parts.extend(parts)
        else:
            s.gemini_contents.append(types.Content(role="user", parts=parts))

    def add_tool_results(self, s: CallSession, results: list[tuple[ToolCall, dict]], final: bool = False) -> None:
        from google.genai import types
        hint = None if final else s.state_hint()
        parts = []
        for tc, r in results:
            payload = {"result": json.loads(json.dumps(r, default=str))}
            if hint:
                payload["call_state"] = hint
            parts.append(types.Part.from_function_response(name=tc.name, response=payload, id=tc.id))
        s.gemini_contents.append(types.Content(role="user", parts=parts))

    async def generate(self, s: CallSession) -> Turn:
        from google.genai import errors
        delays = [5, 15, 30]  # free-tier per-minute limits usually clear within this
        import time
        fallback = config.GEMINI_FALLBACK_MODEL
        # After the main model was overloaded, stay on the backup for a while instead of paying the retries every turn.
        sticky = fallback and time.monotonic() < GeminiBackend._busy_until.get(self.model, 0)
        model, busy = (fallback, 2) if sticky else (self.model, 0)

        async def notice(msg: str) -> None:
            _warn(msg)
            cb = getattr(s, "status_cb", None)
            if cb:
                try:
                    await cb(msg)
                except Exception:  # the UI going away must not break the call
                    pass

        for attempt in range(len(delays) + 2):
            try:
                resp = await asyncio.wait_for(self.client.aio.models.generate_content(
                    model=model, contents=s.gemini_contents, config=self.gen_config), timeout=REQUEST_TIMEOUT)
                break
            except (asyncio.TimeoutError, TimeoutError):
                if attempt < 1:
                    _warn(f"Gemini took over {REQUEST_TIMEOUT}s - retrying once")
                    continue
                raise BackendError(f"Gemini did not answer within {REQUEST_TIMEOUT}s twice. Check your internet "
                                   "connection or try again in a minute.")
            except errors.ClientError as e:
                code, msg = getattr(e, "code", None), str(e)
                if code == 400 and self.use_thinking_level and "think" in msg.lower():
                    _warn("this model does not accept thinking_level - retrying without it")
                    self.use_thinking_level, self._config = False, None
                    continue
                if code == 429:
                    if "perday" in msg.lower().replace(" ", "").replace("_", "") or "daily" in msg.lower():
                        raise BackendError("Gemini free-tier DAILY quota is used up for this model. Switch model "
                                           "($env:MARICO_GEMINI_MODEL = another one from --probe) or wait until "
                                           "the quota resets (midnight Pacific time).")
                    if attempt < len(delays):
                        wait = _retry_delay(msg, delays[attempt])
                        _warn(f"Gemini rate limit (free tier, per minute) - waiting {wait:.0f}s and retrying")
                        await asyncio.sleep(wait)
                        continue
                    raise BackendError("Gemini free-tier rate limit still hit after retries. Wait a minute and "
                                       f"try again. Details: {msg[:200]}")
                if code in (400, 401, 403) and "key" in msg.lower():
                    raise BackendError("Gemini API key rejected. Check GEMINI_API_KEY.")
                if code == 404:
                    raise BackendError(f"Gemini model '{self.model}' is not usable with this key ({msg[:200]}). "
                                       "Run `python -m app.agent.backends --probe` and set MARICO_GEMINI_MODEL "
                                       "to a model it marks OK.")
                raise BackendError(f"Gemini API error {code}: {msg[:300]}")
            except errors.ServerError as e:
                busy += 1
                code = getattr(e, "code", "")
                if busy == 1:
                    await notice(f"Gemini {model} busy ({code}) - retrying in 2s")
                    await asyncio.sleep(2)
                    continue
                if busy == 2 and fallback and fallback != model:
                    await notice(f"Gemini {model} still busy - switching to backup model {fallback}")
                    model = fallback
                    GeminiBackend._busy_until[self.model] = time.monotonic() + 300
                    continue
                if busy <= 3:
                    await notice(f"Gemini {model} busy ({code}) - last retry in 3s")
                    await asyncio.sleep(3)
                    continue
                raise BackendError("Gemini servers are overloaded right now (503) for both the main and backup "
                                   "model. Wait a minute and press Start call again.")
        else:  # pragma: no cover
            raise BackendError("Gemini did not respond.")

        cand = resp.candidates[0] if resp.candidates else None
        if cand is None or cand.content is None or not cand.content.parts:
            reason = str(getattr(cand, "finish_reason", "") or getattr(resp, "prompt_feedback", "") or "")
            if "SAFETY" in reason.upper() or "BLOCK" in reason.upper():
                return Turn(text="", refused=True)
            return Turn(text="")  # empty reply - treat as end of turn
        s.gemini_contents.append(cand.content)  # unchanged: keeps thought signatures valid
        texts, calls = [], []
        for p in cand.content.parts:
            if p.function_call is not None:
                calls.append(ToolCall(p.function_call.id or f"call_{uuid.uuid4().hex[:8]}",
                                      p.function_call.name, dict(p.function_call.args or {})))
            elif p.text and not p.thought:
                texts.append(p.text)
        um = resp.usage_metadata
        return Turn(text=" ".join(texts).strip(), tool_calls=calls,
                    usage={"input": um.prompt_token_count or 0, "cache_read": um.cached_content_token_count or 0,
                           "output": um.candidates_token_count or 0} if um else {})


def make_backend(provider: str | None = None, client: Any | None = None):
    provider = provider or detect_provider()
    return GeminiBackend(client) if provider == "gemini" else AnthropicBackend(client)


if __name__ == "__main__":  # python -m app.agent.backends --list  -> Gemini models your key can use
    import sys
    if "--list" in sys.argv:
        from google import genai
        client = genai.Client()  # keep a reference: the pager fetches lazily and needs the client open
        names = []
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                names.append(m.name.replace("models/", ""))
        print("\n".join(sorted(names)))
        print(f"\nCurrently configured: {config.GEMINI_MODEL}"
              f" ({'listed' if config.GEMINI_MODEL in names else 'NOT in this list - set MARICO_GEMINI_MODEL'})")
    elif "--speed" in sys.argv:
        # python -m app.agent.backends --speed [model ...]  -> 2 timed agent-sized requests per model, no retries
        import time as _t
        from google.genai import types
        models = [a for a in sys.argv[sys.argv.index("--speed") + 1:] if not a.startswith("-")] or \
            ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
        client = make_genai_client()
        msg = [types.Content(role="user", parts=[types.Part(text="<call_start>Outbound call connected. Shop on record: "
                                                                  "Friends Provisions, Delhi. Preferred language: Hindi "
                                                                  "(hi-IN).</call_start>")])]
        for thinking in ("LOW", "MINIMAL"):
            for m in models:
                times = []
                for _ in range(2):
                    cfg = types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=[types.Tool(function_declarations=_gemini_declarations())],
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                        thinking_config=types.ThinkingConfig(thinking_level=thinking))
                    t0 = _t.perf_counter()
                    try:
                        client.models.generate_content(model=m, contents=msg, config=cfg)
                        times.append(f"{(_t.perf_counter() - t0) * 1000:6.0f} ms")
                    except Exception as e:
                        times.append(f"FAIL {getattr(e, 'code', '')} {str(e)[:60]}")
                        break
                print(f"{m:26} thinking={thinking:8} " + " | ".join(times), flush=True)
        print("\nPick the fastest model/thinking pair that did not FAIL, e.g.\n"
              '  $env:MARICO_GEMINI_MODEL = "gemini-3.5-flash-lite"\n  $env:MARICO_GEMINI_THINKING = "MINIMAL"')
    elif "--probe" in sys.argv:
        # Try a tiny tool-calling request on each text "flash"/"pro" model, newest first, and report which work.
        import re as _re
        from google import genai
        from google.genai import types
        client = genai.Client()
        names = [m.name.replace("models/", "") for m in client.models.list()]
        cands = [n for n in names if _re.match(r"gemini-[\d.]+-(flash|pro)(-lite)?$", n)]
        cands.sort(key=lambda n: [float(x) if x.replace(".", "").isdigit() else 0
                                  for x in _re.findall(r"[\d.]+", n)[:1]], reverse=True)
        tool = types.Tool(function_declarations=[types.FunctionDeclaration(
            name="check_stock", description="Check stock for a SKU",
            parameters_json_schema={"type": "object", "properties": {"sku_id": {"type": "string"}},
                                    "required": ["sku_id"]})])
        ok = []
        for n in cands:
            try:
                r = client.models.generate_content(
                    model=n, contents="Check stock for SKU P001.",
                    config=types.GenerateContentConfig(
                        tools=[tool], automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)))
                called = bool(r.function_calls)
                print(f"OK    {n:28} tool call: {'yes' if called else 'no'}")
                if called:
                    ok.append(n)
            except Exception as e:
                code = getattr(e, "code", "")
                print(f"FAIL  {n:28} {code} {str(e)[:110]}")
        if ok:
            print(f"\nRecommended:  $env:MARICO_GEMINI_MODEL = \"{ok[0]}\"")
        else:
            print("\nNo model completed a tool call. Paste this output to Claude.")
    else:
        print(f"provider: {detect_provider()}  (claude model {config.MODEL}, gemini model {config.GEMINI_MODEL})")
