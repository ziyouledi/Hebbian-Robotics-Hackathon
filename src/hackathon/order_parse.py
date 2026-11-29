"""Map a noisy ASR transcript of a kopitiam order to menu candidates with an LLM.

Seed ASR spells Singlish drink names phonetically ("Teh C siew dai" comes back as
"Tessie Soodai", "TC", "see you die"), so exact or fuzzy string matching misses most real
orders. The LLM gets the whole menu and the transcript and returns up to three ranked
candidates; the phone then asks the customer to confirm one (or pick among several).

Provider: Gemini when GEMINI_API_KEY is set (hackathon stack requirement), otherwise
Volcengine Ark (OpenAI-compatible; ARK_API_KEY, optional ARK_BASE and ARK_CHAT_MODEL) for local testing.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import urllib.request

from hackathon.menu import Menu, MenuItem

KEEP_CONFIDENCE = 0.2  # candidates below this are dropped
SOLE_CONFIDENCE = 0.8
# A chat model; ARK_MODEL in some env files points at a translation-only model, so it is not reused.
ARK_DEFAULT_MODEL = "doubao-seed-2-1-turbo-260628"  # top candidate this sure, with no runner-up kept → offer just one


@dataclass(frozen=True)
class Candidate:
    item: MenuItem
    confidence: float


@dataclass(frozen=True)
class ParseResult:
    heard: str
    candidates: tuple[Candidate, ...]
    provider: str

    def public(self) -> dict:
        return {
            "heard": self.heard,
            "candidates": [
                {**c.item.public(), "confidence": round(c.confidence, 2)} for c in self.candidates
            ],
        }


def build_prompt(transcript: str, menu: Menu) -> str:
    lines = []
    for it in menu.items:
        ways = ", ".join(sorted({a for a in it.aliases if a != it.name.lower()})[:8])
        lines.append(f'- id "{it.id}": {it.name} ({it.description}). People may say: {ways}')
    return f"""A customer at a Singapore kopitiam spoke an order to a robot barista. Speech recognition
transcribed it, often spelling Singlish drink words by sound: "teh" may come out as "tea", "tay",
"te", "the"; "Teh C" as "TC", "Tessie", "tazzy", "to see"; "siew dai" (less) as "shoe dye",
"soo dai", "see you die"; "ga dai" / "kah dai" (more) as "guy", "cardi", "good day", "gaga".
"O" means no milk; "C" means with milk.

Menu:
{chr(10).join(lines)}

Transcript: "{transcript}"

Which menu items could the customer mean? Return JSON only:
{{"candidates": [{{"menu_id": "<id>", "confidence": <0..1>}}]}}
List at most 3, most likely first. Use an empty list if they are not ordering one of these drinks."""


def build_audio_prompt(menu: Menu) -> str:
    lines = []
    for it in menu.items:
        ways = ", ".join(sorted({a for a in it.aliases if a != it.name.lower()})[:8])
        lines.append(f'- id "{it.id}": {it.name} ({it.description}). People may say: {ways}')
    return f"""The audio is a customer at a Singapore kopitiam ordering a drink from a robot barista, usually
in Singlish. "O" means no milk, "C" means with milk, "siew dai" means less, "ga dai" / "kah dai" means more.

Menu:
{chr(10).join(lines)}

Which menu items could the customer mean? Return JSON only:
{{"heard": "<what they said, as you heard it>", "candidates": [{{"menu_id": "<id>", "confidence": <0..1>}}]}}
List at most 3 candidates, most likely first. Use an empty list if they are not ordering one of these drinks."""


def _post_json(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _ask_ark(prompt: str, timeout: float) -> str:
    base = os.environ.get("ARK_BASE", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    data = _post_json(
        f"{base}/chat/completions",
        {"Authorization": f"Bearer {os.environ['ARK_API_KEY']}", "Content-Type": "application/json"},
        {
            "model": os.environ.get("ARK_CHAT_MODEL", ARK_DEFAULT_MODEL),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        },
        timeout,
    )
    return data["choices"][0]["message"]["content"]


def _ask_gemini(prompt: str, timeout: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=os.environ.get("GEMINI_PARSE_MODEL", os.environ.get("GEMINI_MODEL", "gemini-4-neon")),
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
        ),
    )
    return resp.text or ""


def provider() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("ARK_API_KEY"):
        return "ark"
    raise RuntimeError("Set GEMINI_API_KEY (or ARK_API_KEY) to parse spoken orders")


def parse_order(transcript: str, menu: Menu, *, timeout: float = 10.0) -> ParseResult:
    transcript = transcript.strip()
    which = provider()
    if not transcript:
        return ParseResult(heard="", candidates=(), provider=which)
    prompt = build_prompt(transcript, menu)
    raw = _ask_gemini(prompt, timeout) if which == "gemini" else _ask_ark(prompt, timeout)
    return ParseResult(heard=transcript, candidates=_candidates(raw, menu), provider=which)


ARK_AUDIO_MODEL = "doubao-seed-2-0-lite-260428"  # 11-28: the Seed chat models on this account that accept input_audio are 2-0-lite and 2-0-mini


def parse_order_audio(audio: bytes, menu: Menu, *, timeout: float = 20.0) -> ParseResult:
    """One step: the model listens to the clip itself (no ASR), so Singlish drink names are not
    first forced into English words ("teh C ga dai" → "J Taiwan") that no later step can undo."""
    import base64
    import subprocess

    wav = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
        input=audio, capture_output=True, timeout=20,
    ).stdout
    if not wav:
        raise RuntimeError("ffmpeg could not decode audio")
    if audio_provider() == "gemini":
        raw = _ask_gemini_audio(wav, build_audio_prompt(menu), timeout)
        return ParseResult(heard=_heard(raw), candidates=_candidates(raw, menu), provider="gemini-audio")
    base = os.environ.get("ARK_BASE", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    data = _post_json(
        f"{base}/chat/completions",
        {"Authorization": f"Bearer {os.environ['ARK_API_KEY']}", "Content-Type": "application/json"},
        {
            "model": os.environ.get("ARK_AUDIO_MODEL", ARK_AUDIO_MODEL),
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}},
                {"type": "text", "text": build_audio_prompt(menu)},
            ]}],
            "temperature": 0,
            "thinking": {"type": "disabled"},
        },
        timeout,
    )
    raw = data["choices"][0]["message"]["content"]
    return ParseResult(heard=_heard(raw), candidates=_candidates(raw, menu), provider="ark-audio")


def audio_provider() -> str:
    """AUDIO_PROVIDER=gemini|ark; default Gemini when GEMINI_API_KEY is set.
    11-28 on synthetic Singlish clips, Ark's audio models were accurate (55/60) but took 6-21 s
    per clip; check Gemini's latency on site with scripts/voice_order_eval.py --only audio:gemini."""
    forced = os.environ.get("AUDIO_PROVIDER")
    if forced:
        return forced
    return "gemini" if os.environ.get("GEMINI_API_KEY") else "ark"


def _ask_gemini_audio(wav: bytes, prompt: str, timeout: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=os.environ.get("GEMINI_AUDIO_MODEL", os.environ.get("GEMINI_MODEL", "gemini-4-neon")),
        contents=[types.Part.from_bytes(data=wav, mime_type="audio/wav"), prompt],
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
        ),
    )
    return resp.text or ""


def _heard(raw: str) -> str:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return str(json.loads(m.group(0) if m else raw).get("heard", ""))
    except (json.JSONDecodeError, AttributeError):
        return ""


def _candidates(raw: str, menu: Menu) -> tuple[Candidate, ...]:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        listed = json.loads(m.group(0) if m else raw).get("candidates", [])
    except (json.JSONDecodeError, AttributeError):
        return ()
    out: list[Candidate] = []
    seen: set[str] = set()
    for c in listed:
        item = menu.get(str(c.get("menu_id", "")))
        try:
            conf = float(c.get("confidence", 0))
        except (TypeError, ValueError):
            conf = 0.0
        if item and item.id not in seen and conf >= KEEP_CONFIDENCE:
            seen.add(item.id)
            out.append(Candidate(item, conf))
    out.sort(key=lambda c: c.confidence, reverse=True)
    if len(out) > 1 and out[0].confidence >= SOLE_CONFIDENCE and out[1].confidence < KEEP_CONFIDENCE:
        out = out[:1]
    return tuple(out[:3])
