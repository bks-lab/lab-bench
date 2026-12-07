"""Score one C10 run directory: speed, concurrency, fit, energy, and content (ASR of the answers).

usage: score.py <run dir> [--no-asr] [--device cuda]
Writes <run dir>/score.json and <run dir>/score.md. Needs the ASR environment (faster_whisper, nemo) unless --no-asr;
the ASR results are cached in <run dir>/asr.jsonl, so a rerun only transcribes what is new.

Rules (plan/c10.md):
- time to first audio (TTFA) from the end of the prompt; an unanswered turn counts as 20 s (the client's give-up
  time) in the percentiles of the ladder, so an overloaded server cannot look fast by not answering
- capacity: largest N with p95 TTFA <= 1.5 s, underrun share <= 1 %, no failed session, and p95 time until the
  server accepts the session at most 1.5 s above its single-session median (a server that serves one conversation at a time makes the others wait)
- 95 % bootstrap intervals over prompts, 1,000 resamples, numpy default_rng(20261009) (plan/c0-common.md)
- energy: GPU joules from the 1 s nvidia-smi samples over a phase, divided by the conversation minutes in it
"""
import argparse, csv, json, re, sys, tempfile, unicodedata, wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED, B = 20261009, 1000
CAP_TTFA, CAP_UNDER = 1.5, 0.01
NO_ANSWER_S = 20.0


def boot(vals, fn):
    v = np.asarray([x for x in vals if x is not None], float)
    if len(v) == 0:
        return None
    rng = np.random.default_rng(SEED)
    bs = [fn(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return [round(float(fn(v)), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def med(v): return np.median(v)
def p95(v): return np.percentile(v, 95)


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"[^\w]+", " ", s)


def hit(text, keywords):
    """A keyword counts as a whole word; one of 6 letters or more also as the start of a word
    ("Pazifisch" in "Pazifische"), so inflection does not cost a hit while "vier" stays apart from "vierzig"."""
    words = norm(text).split()
    for k in keywords:
        k = norm(k).strip()
        if any(w == k or (len(k) >= 6 and w.startswith(k)) for w in words):
            return True
    return False


def gpu_samples(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for x in r:
            try:
                ts = datetime.strptime(x[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
                rows.append((ts, float(x[1].split()[0]), float(x[2].split()[0])))
            except (ValueError, IndexError):
                pass
    return rows


def energy(samples, t0, t1):
    s = [(t, w) for t, _, w in samples if t0 <= t <= t1]
    if len(s) < 2:
        return None
    return float((getattr(np, 'trapezoid', None) or np.trapz)([w for _, w in s], [t for t, _ in s]))


def to16k(path, tmp):
    """Mono 16 kHz float32 of a 16-bit WAV, and the same written to tmp for NeMo."""
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    if sr != 16000:
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    out = tmp / (path.stem + ".16k.wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return x, out


def asr(run, rows, device, transcribe=True):
    cache = run / "asr.jsonl"
    done = {}
    if cache.exists():
        for line in cache.open(encoding="utf-8"):
            j = json.loads(line); done[j["wav"]] = j
    todo = [r for r in rows if not r.get("failed") and r.get("wav") and r["wav"] not in done
            and (run / r["wav"].replace(".wav", "_answer.wav")).exists()]
    if todo and transcribe:
        from faster_whisper import WhisperModel
        wm = WhisperModel("large-v3-turbo", device=device, compute_type="float16")
        pk = None
        tmp = Path(tempfile.mkdtemp())
        with cache.open("a", encoding="utf-8") as out:
            for r in todo:
                f = run / r["wav"].replace(".wav", "_answer.wav")
                x16, f = to16k(f, tmp)   # faster_whisper gets an array: its file loader breaks with newer PyAV
                segs, info = wm.transcribe(x16, beam_size=1, vad_filter=True)
                wtext = " ".join(s.text.strip() for s in segs).strip()
                text, engine = wtext, "whisper-large-v3-turbo"
                if r["lang"] == "de":
                    if pk is None:
                        import nemo.collections.asr as nemo_asr
                        pk = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
                    o = pk.transcribe([str(f)], verbose=False)[0]
                    text, engine = (o.text if hasattr(o, "text") else str(o)).strip(), "parakeet-tdt-0.6b-v3"
                j = {"wav": r["wav"], "asr": text, "asr_engine": engine, "whisper": wtext,
                     "lang_id": info.language, "lang_p": round(float(info.language_probability), 3)}
                out.write(json.dumps(j, ensure_ascii=False) + "\n"); out.flush()
                done[r["wav"]] = j
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--manifest", default="cases/c10/manifest.json")
    a = ap.parse_args()
    run = Path(a.run)
    rows = [json.loads(l) for l in (run / "conversations.jsonl").open(encoding="utf-8")]
    man = {(i["set"], i["id"]): i for i in json.load(open(a.manifest, encoding="utf-8"))["items"]}
    tr = asr(run, rows, a.device, transcribe=not a.no_asr)   # --no-asr still reads the cached transcripts
    for r in rows:
        t = tr.get(r.get("wav"), {})
        r.update({k: t.get(k) for k in ("asr", "asr_engine", "lang_id", "lang_p")})
        kw = man[(r["set"], r["id"])]["keywords"]
        r["fact"] = r["kind"] == "fact"
        if r["fact"] and not r.get("failed"):
            heard = " ".join(x for x in (r.get("asr"), r.get("text")) if x)
            r["keyword_hit"] = hit(heard, kw) if heard else False
        r["lang_ok"] = (r.get("lang_id") == r["lang"]) if r.get("lang_id") else None

    samples = gpu_samples(run / "gpu.csv") if (run / "gpu.csv").exists() else []
    idle = json.load(open(run / "idle.json"))["idle_vram_mib"] if (run / "idle.json").exists() else None
    load = json.load(open(run / "load.json")) if (run / "load.json").exists() else {}
    arm = json.load(open(run / "arm.json"))["arm"] if (run / "arm.json").exists() else run.parent.name
    res = {"arm": arm, "run": run.name, "load_s": load.get("load_s"), "server_ready": load.get("server_ready"),
           "vram_peak_mib": max((m for _, m, _ in samples), default=None), "vram_idle_mib": idle}
    if res["vram_peak_mib"] is not None and idle is not None:
        res["vram_above_idle_mib"] = res["vram_peak_mib"] - idle

    def phase(rs):
        ok = [r for r in rs if not r.get("failed")]
        t0 = min((r["t_start"] for r in rs), default=None); t1 = max((r["t_end"] for r in rs), default=None)
        conv_min = sum(r["t_end"] - r["t_start"] for r in ok) / 60
        e = energy(samples, t0, t1) if samples and t0 else None
        facts = [r for r in ok if r["fact"]]
        return {
            "n": len(rs), "failed": sum(1 for r in rs if r.get("failed")),
            "errors": sorted({r.get("error", "")[:120] for r in rs if r.get("failed")}),
            "answered": sum(1 for r in ok if r.get("answered")),
            "ttfa_median": boot([r["ttfa_s"] for r in ok], med),
            "ttfa_p95": boot([r["ttfa_s"] for r in ok], p95),
            "ttfa_p95_censored": round(float(p95([r["ttfa_s"] if r.get("answered") else NO_ANSWER_S for r in ok] or [np.nan])), 3) if ok else None,
            "underrun_share": round(sum(r.get("underrun_s") or 0 for r in ok) / max(1e-9, sum(r.get("turn_s") or 0 for r in ok)), 4) if ok else None,
            "connect_p95": round(float(p95([r.get("connect_s") or 0 for r in ok])), 3) if ok else None,
            "underrun_share_worst": max((r.get("underrun_share") or 0 for r in ok), default=None),
            "talked_during_prompt": sum(1 for r in ok if r.get("talked_during_prompt")),
            "keyword_hits": [sum(1 for r in facts if r.get("keyword_hit")), len(facts)],
            "lang_ok": [sum(1 for r in ok if r.get("lang_ok")), sum(1 for r in ok if r.get("lang_ok") is not None)],
            "joules_per_conv_min": round(e / conv_min, 1) if e and conv_min else None,
            "watts_mean": round(e / (t1 - t0), 1) if e and t1 > t0 else None,
        }

    single = [r for r in rows if r.get("mode", "single") == "single"]
    res["single"] = {"all": phase(single)}
    for s in ("de", "en", "de-phone"):
        rs = [r for r in single if r["set"] == s]
        if rs:
            res["single"][s] = phase(rs)
    base_connect = float(np.median([r.get("connect_s") or 0 for r in single if not r.get("failed")] or [0]))
    res["connect_single_median"] = round(base_connect, 3)
    ladder = {}
    for n in sorted({r["level"] for r in rows if r.get("mode") == "ladder"}):
        ladder[n] = phase([r for r in rows if r.get("mode") == "ladder" and r["level"] == n])
        L = ladder[n]
        L["meets"] = (L["failed"] == 0 and L["ttfa_p95_censored"] is not None and L["ttfa_p95_censored"] <= CAP_TTFA
                      and (L["underrun_share"] or 0) <= CAP_UNDER
                      and (L["connect_p95"] or 0) - base_connect <= CAP_TTFA)
    res["ladder"] = ladder
    cap = 0
    for n in sorted(ladder):
        if ladder[n]["meets"]:
            cap = n
        else:
            break
    res["capacity"] = cap if ladder else None
    json.dump(res, open(run / "score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(run / "scored.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def ci(x): return "n/a" if not x else f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    md = [f"# C10 {arm} {run.name}", "",
          f"Load {res['load_s']} s, VRAM peak {res['vram_peak_mib']} MiB (idle {idle}), capacity N = {res['capacity']}", "",
          "| phase | n | failed | answered | TTFA median s | TTFA p95 s | underrun | keyword hits | language ok | J/conv-min |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, p in [(f"single {s}", res["single"][s]) for s in res["single"]] + [(f"N={n}", ladder[n]) for n in ladder]:
        md.append(f"| {k} | {p['n']} | {p['failed']} | {p['answered']} | {ci(p['ttfa_median'])} | {ci(p['ttfa_p95'])} | "
                  f"{p['underrun_share']} | {p['keyword_hits'][0]}/{p['keyword_hits'][1]} | {p['lang_ok'][0]}/{p['lang_ok'][1]} | {p['joules_per_conv_min']} |")
    (run / "score.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
