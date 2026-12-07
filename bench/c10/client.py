"""C10 client: holds spoken conversations with a full-duplex model server in real time and measures them.

Protocol and measures: plan/c10.md. One conversation = greet phase, prompt, answer phase.
Modes:
  single  every manifest item once, one conversation at a time
  ladder  N conversations at the same time for each N in --levels, --per-client conversations each
Writes <out>/conversations.jsonl (one row per conversation) and <out>/wav/<level>/<client>_<set>_<id>.wav
(prompt and answer on one timeline, the answer placed where a client with a 200 ms jitter buffer would play it).
"""
import argparse, asyncio, base64, json, math, os, ssl, time, wave
from pathlib import Path
import numpy as np

SR = 24000
CHUNK = 1920                      # 80 ms at 24 kHz
SPEECH_RMS = 10 ** (-45 / 20)     # -45 dBFS
JITTER = 0.2                      # playback buffer of the simulated client, seconds
GREET_QUIET = float(os.environ.get("C10_GREET_QUIET", "1.6"))
GREET_NONE = float(os.environ.get("C10_GREET_NONE", "6.0"))
GREET_MAX = float(os.environ.get("C10_GREET_MAX", "10.0"))
ANS_QUIET, ANS_NONE, ANS_MAX = 4.0, 20.0, 30.0


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def write_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


# ---------------------------------------------------------------- adapters
class Base:
    """on_audio(t, pcm24k) and on_text(t, str) are set by the conversation."""
    on_audio = on_text = None

    async def open(self, item): ...
    async def send(self, pcm24k): ...
    async def close(self): ...


class MoshiWire(Base):
    """moshi wire protocol (Moshi, PersonaPlex, Haru): binary frames, first byte the kind, audio as Ogg Opus."""

    def __init__(self, url, query=None, insecure=True, haru=None):
        self.url, self.query, self.insecure, self.haru = url, query or {}, insecure, haru

    async def open(self, item):
        import aiohttp, sphn
        self.sphn = sphn
        self.http = aiohttp.ClientSession()
        q = dict(self.query)
        if self.haru:                                  # Haru: register voice and card first
            base = self.url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/api/", 1)[0]
            if not hasattr(self.haru, "_ref_id"):
                async with self.http.post(base + "/api/reference_audio", data=open(self.haru["reference"], "rb").read()) as r:
                    self.haru["_ref_id"] = (await r.json())["id"]
            body = {"system_prompt": self.haru["cards"][item["lang"]], "reference_audio_id": self.haru["_ref_id"]}
            async with self.http.post(base + "/api/session", json=body) as r:
                j = await r.json()
                if "id" not in j:
                    raise RuntimeError(f"haru session: {j}")
                q["session_id"] = j["id"]
        if callable(q.get("text_prompt")):
            q["text_prompt"] = q["text_prompt"](item)
        sslctx = False if self.insecure else None
        self.ws = await self.http.ws_connect(self.url, params=q, ssl=sslctx, max_msg_size=0, heartbeat=None)
        self.writer = sphn.OpusStreamWriter(SR)
        self.reader = sphn.OpusStreamReader(SR)
        self.handshake = asyncio.Event()
        self.rx = asyncio.create_task(self._recv())
        await asyncio.wait_for(self.handshake.wait(), 120)

    def _enc(self, pcm):
        out = self.writer.append_pcm(pcm)
        if out is None or not isinstance(out, (bytes, bytearray)):
            out = self.writer.read_bytes()
        return bytes(out)

    def _dec(self, b):
        out = self.reader.append_bytes(b)
        if out is None or not hasattr(out, "shape"):
            out = self.reader.read_pcm()
        return np.asarray(out, np.float32).reshape(-1)

    async def _recv(self):
        import aiohttp
        async for msg in self.ws:
            if msg.type != aiohttp.WSMsgType.BINARY or not msg.data:
                continue
            kind, payload, t = msg.data[0], msg.data[1:], time.monotonic()
            if kind == 0:
                self.handshake.set()
            elif kind == 1:
                pcm = self._dec(payload)
                if len(pcm):
                    self.on_audio(t, pcm)
            elif kind == 2:
                self.on_text(t, payload.decode("utf-8", "replace"))

    async def send(self, pcm24k):
        b = self._enc(pcm24k.astype(np.float32))
        if b:
            await self.ws.send_bytes(b"\x01" + b)

    async def close(self):
        self.rx.cancel()
        try:
            await self.ws.close()
        finally:
            await self.http.close()


class RealtimeWire(Base):
    """OpenAI Realtime style JSON over a WebSocket (Sophon-Realtime): input pcm_f32le 16 kHz, output pcm16 24 kHz."""

    def __init__(self, url, instructions, language_map=None):
        self.url, self.instructions, self.language_map = url, instructions, language_map or {}

    async def open(self, item):
        import websockets
        self.ws = await websockets.connect(self.url, max_size=None)
        await self.ws.send(json.dumps({"type": "session.update", "session": {
            "modalities": ["audio", "text"], "input_audio_format": "pcm_f32le", "output_audio_format": "pcm16",
            "turn_detection": {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500,
                               "min_speech_duration_ms": 250, "prefix_padding_ms": 300},
            "extra_body": {"auto_response": True, "language": self.language_map.get(item["lang"], item["lang"])},
            "instructions": self.instructions}}))
        self.rx = asyncio.create_task(self._recv())

    async def _recv(self):
        async for raw in self.ws:
            e = json.loads(raw); t = time.monotonic(); ty = e.get("type", "")
            if ty in ("response.output_audio.delta", "response.audio.delta"):
                self.on_audio(t, np.frombuffer(base64.b64decode(e["delta"]), "<i2").astype(np.float32) / 32768)
            elif ty.endswith(".delta") and ("transcript" in ty or "text" in ty):
                self.on_text(t, e.get("delta") or "")
            elif ty == "error":
                self.on_text(t, f"[error] {e}")

    async def send(self, pcm24k):
        x = resample(pcm24k, SR, 16000)
        await self.ws.send(json.dumps({"type": "input_audio_buffer.append", "format": "pcm_f32le", "sample_rate_hz": 16000,
                                       "audio": base64.b64encode(x.astype("<f4").tobytes()).decode()}))

    async def close(self):
        # end the session explicitly, as Sophon's own client does; a bare socket close leaves the session
        # holding its slot until idle_ttl_s (300 s), and the 4B config admits only 8
        try:
            await self.ws.send(json.dumps({"type": "session.close"}))
            await asyncio.sleep(0.2)
        except Exception:
            pass
        self.rx.cancel()
        await self.ws.close()


# ---------------------------------------------------------------- one conversation
async def converse(adapter, item, prompt):
    rec = {"audio": [], "text": []}
    adapter.on_audio = lambda t, pcm: rec["audio"].append((t, pcm))
    adapter.on_text = lambda t, s: rec["text"].append((t, s))
    sent = []                         # (t, pcm) of what we streamed
    t_open = time.monotonic()
    await adapter.open(item)
    t0 = time.monotonic()
    load_s = t0 - t_open
    zero = np.zeros(CHUNK, np.float32)
    i = 0

    async def tick(pcm):
        nonlocal i
        target = t0 + i * CHUNK / SR
        d = target - time.monotonic()
        if d > 0:
            await asyncio.sleep(d)
        sent.append((time.monotonic(), pcm))
        await adapter.send(pcm)
        i += 1

    def last_speech():
        ts = [t for t, p in rec["audio"] if rms(p) > SPEECH_RMS]
        return ts[-1] if ts else None

    # greet phase
    while True:
        await tick(zero)
        now, ls = time.monotonic(), last_speech()
        el = now - t0
        if (ls and now - ls >= GREET_QUIET) or (not ls and el >= GREET_NONE) or el >= GREET_MAX:
            break
    t_prompt = time.monotonic()
    pad = (-len(prompt)) % CHUNK
    q = np.concatenate([prompt, np.zeros(pad, np.float32)])
    for k in range(0, len(q), CHUNK):
        await tick(q[k:k + CHUNK])
    t_end = time.monotonic()
    # answer phase
    first = None
    while True:
        await tick(zero)
        now = time.monotonic()
        sp = [t for t, p in rec["audio"] if t > t_end and rms(p) > SPEECH_RMS]
        if sp and first is None:
            first = sp[0]
        if first and now - sp[-1] >= ANS_QUIET:
            break
        if not first and now - t_end >= ANS_NONE:
            break
        if now - t_end >= ANS_MAX:
            break
    await asyncio.sleep(0.3)
    await adapter.close()

    talked_during_prompt = any(t_prompt < t <= t_end and rms(p) > SPEECH_RMS for t, p in rec["audio"])
    # playback simulation over the answer turn
    turn = [(t, p) for t, p in rec["audio"] if first and t >= first]
    speech_ts = [t for t, p in turn if rms(p) > SPEECH_RMS]
    under = 0.0
    turn_s = 0.0
    timeline = []
    if turn:
        last_sp = speech_ts[-1]
        turn = [(t, p) for t, p in turn if t <= last_sp + 1e-9]
        play = turn[0][0] + JITTER
        for t, p in turn:
            if t > play:
                under += t - play
                play = t
            timeline.append((play, p))
            play += len(p) / SR
        turn_s = play - (turn[0][0] + JITTER)
    # dialog wav: what we sent at send time, the answer at its playback time
    # (greeting and audio outside the answer turn at arrival time)
    end_t = max([t for t, _ in sent] + [t for t, _ in timeline] + [t_end]) + 1.0
    mix = np.zeros(int((end_t - t0) * SR) + SR, np.float32)

    def put(t, p):
        a = int((t - t0) * SR)
        if a < 0:
            return
        b = min(len(mix), a + len(p))
        mix[a:b] += p[:b - a]
    for t, p in sent:
        put(t, p)
    in_turn = {id(p) for _, p in timeline}
    for t, p in rec["audio"]:
        if id(p) not in in_turn:
            put(t, p)
    for t, p in timeline:
        put(t, p)
    # answer alone at playback time, for ASR
    ans = np.zeros(0, np.float32)
    if timeline:
        a0 = timeline[0][0]
        ans = np.zeros(int((timeline[-1][0] - a0) * SR) + len(timeline[-1][1]) + 1, np.float32)
        for t, p in timeline:
            a = int((t - a0) * SR)
            ans[a:a + len(p)] += p[:len(ans) - a]
    text = "".join(s for t, s in rec["text"] if t > t_prompt).strip()
    greeting = "".join(s for t, s in rec["text"] if t <= t_prompt).strip()
    return {
        "connect_s": round(load_s, 3),
        "greet_s": round(t_prompt - t0, 3),
        "prompt_s": round(t_end - t_prompt, 3),
        "ttfa_s": round(first - t_end, 3) if first else None,
        "answered": first is not None,
        "talked_during_prompt": talked_during_prompt,
        "turn_s": round(turn_s, 3),
        "underrun_s": round(under, 3),
        "underrun_share": round(under / turn_s, 4) if turn_s > 0 else None,
        "send_lag_max_s": round(max(t - (t0 + k * CHUNK / SR) for k, (t, _) in enumerate(sent)), 3),
        "text": text, "greeting": greeting,
    }, mix, ans


# ---------------------------------------------------------------- runner
def make_adapter(arm):
    w = arm["wire"]
    if w == "moshi":
        q = dict(arm.get("query", {}))
        if arm.get("text_prompt_by_lang"):
            tp = arm["text_prompt_by_lang"]
            q["text_prompt"] = lambda item: tp[item["lang"]]
        haru = None
        if arm.get("haru"):
            haru = {"reference": os.path.expandvars(arm["haru"]["reference"]),
                    "cards": json.load(open(os.path.expandvars(arm["haru"]["cards"]), encoding="utf-8"))}
        return lambda: MoshiWire(arm["url"], q, haru=haru)
    if w == "realtime":
        return lambda: RealtimeWire(arm["url"], arm["instructions"], arm.get("language_map"))
    raise ValueError(w)


async def run_one(factory, item, prompt, out, level, client, sink, mode="single"):
    row = {"mode": mode, "set": item["set"], "id": item["id"], "lang": item["lang"], "kind": item["kind"],
           "level": level, "client": client, "t_start": time.time()}
    try:
        r, mix, ans = await converse(factory(), item, prompt)
        row.update(r)
        row["failed"] = False
        stem = out / "wav" / (mode if mode == "single" else f"n{level}") / f"c{client:02d}_{item['set']}_{item['id']}"
        write_wav(stem.with_suffix(".wav"), mix)
        if len(ans):
            write_wav(stem.parent / (stem.name + "_answer.wav"), ans)
        row["wav"] = str(stem.relative_to(out)) + ".wav"
    except Exception as e:
        row.update({"failed": True, "error": f"{type(e).__name__}: {str(e)[:300]}"})
    row["t_end"] = time.time()
    sink.write(json.dumps(row, ensure_ascii=False) + "\n"); sink.flush()
    print(json.dumps({k: row.get(k) for k in ("level", "client", "set", "id", "ttfa_s", "underrun_share", "failed", "text")},
                     ensure_ascii=False)[:300], flush=True)
    return row


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", help="arm JSON file")
    ap.add_argument("mode", choices=["single", "ladder"])
    ap.add_argument("--cases", default="cases/c10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="de,en,de-phone")
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--per-client", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    arm = json.load(open(a.arm, encoding="utf-8"))
    cases = Path(a.cases)
    man = json.load(open(cases / "manifest.json", encoding="utf-8"))
    import hashlib
    items = [it for it in man["items"] if it["set"] in a.sets.split(",")]
    for it in items:
        assert hashlib.sha256((cases / it["wav"]).read_bytes()).hexdigest() == it["sha256"], f"hash mismatch {it['wav']}"
    if a.limit:
        items = items[:a.limit]
    prompts = {(it["set"], it["id"]): read_wav(cases / it["wav"]) for it in items}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    factory = make_adapter(arm)
    with open(out / "conversations.jsonl", "a", encoding="utf-8") as sink:
        if a.mode == "single":
            for it in items:
                await run_one(factory, it, prompts[(it["set"], it["id"])], out, 1, 0, sink)
                await asyncio.sleep(1.0)
        else:
            # fixed rotation: client c takes items c, c+N, c+2N ... of the de+en fact and service prompts
            pool = [it for it in items if it["set"] in ("de", "en")]
            for n in [int(x) for x in a.levels.split(",")]:
                async def client(c):
                    await asyncio.sleep(0.37 * c)   # staggered starts, so turns do not line up
                    for k in range(a.per_client):
                        it = pool[(c + k * n) % len(pool)]
                        await run_one(factory, it, prompts[(it["set"], it["id"])], out, n, c, sink, "ladder")
                print(f"== level {n}", flush=True)
                await asyncio.gather(*(client(c) for c in range(n)))
                await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(main())
