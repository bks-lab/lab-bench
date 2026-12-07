#!/usr/bin/env python3
"""Build the Hugging Face dataset bks-lab/realtime-voice-c10 from this repository: the C10 listening samples
(audio folder with metadata), one row per single-session turn, and one summary row per arm and phase.

Not wired into hf/publish.sh yet: publishing waits for a decision. To look at it locally:

    python3 hf/c10/build.py --out /tmp/c10-hf
    python3 hf/c10/build.py --out /tmp/c10-hf --commit <sha>
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

REPO = "https://github.com/bks-lab/lab-bench"
ROOT = Path(__file__).resolve().parents[2]
TURN_FIELDS = ["arm", "run", "set", "id", "lang", "kind", "ttfa_s", "answered", "talked_during_prompt", "turn_s",
               "underrun_share", "keyword_hit", "lang_id", "asr", "asr_engine", "text"]


def latest_runs():
    for arm_dir in sorted((ROOT / "results/c10").glob("*/")):
        runs = sorted(p.parent for p in arm_dir.glob("*/score.json"))
        full = [r for r in runs if json.load(open(r / "score.json")).get("ladder")]
        if full or runs:
            yield (full or runs)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit")
    a = ap.parse_args()
    commit = a.commit or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "audio").mkdir()
    meta, turns, summary = [], [], []
    for run in latest_runs():
        arm = run.parent.name
        score = json.load(open(run / "score.json", encoding="utf-8"))
        report = f"{REPO}/tree/{commit}/results/c10/{arm}/{run.name}"
        for r in map(json.loads, (run / "scored.jsonl").open(encoding="utf-8")):
            if r.get("mode", "single") == "single" and not r.get("failed"):
                turns.append({k: r.get(k) for k in TURN_FIELDS} | {"arm": arm, "run": run.name})
        for phase, p in [(f"single-{k}", v) for k, v in score["single"].items()] + \
                        [(f"ladder-{n}", v) for n, v in score.get("ladder", {}).items()]:
            summary.append({
                "arm": arm, "run": run.name, "phase": phase, "n": p["n"], "failed": p["failed"],
                "answered": p["answered"],
                "ttfa_median_s": (p.get("ttfa_median") or [None])[0], "ttfa_median_ci": p.get("ttfa_median"),
                "ttfa_p95_s": (p.get("ttfa_p95") or [None])[0], "ttfa_p95_censored_s": p.get("ttfa_p95_censored"),
                "underrun_share": p.get("underrun_share"), "keyword_hits": p["keyword_hits"][0],
                "facts": p["keyword_hits"][1], "lang_ok": p["lang_ok"][0], "lang_checked": p["lang_ok"][1],
                "joules_per_conv_min": p.get("joules_per_conv_min"), "capacity": score.get("capacity"),
                "vram_above_idle_mib": score.get("vram_above_idle_mib"), "load_s": score.get("load_s"),
                "report_url": report})
        sj = run / "samples.json"
        for s in (json.load(open(sj, encoding="utf-8")) if sj.exists() else []):
            dst = Path("audio") / arm / Path(s["file"]).name
            (out / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / s["file"], out / dst)
            meta.append({"file_name": str(dst), "arm": arm} | {k: v for k, v in s.items() if k != "file"})
    with open(out / "audio/metadata.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    for name, rows in (("turns", turns), ("summary", summary)):
        with open(out / f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    card = (Path(__file__).parent / "CARD.md").read_text(encoding="utf-8").replace("{{COMMIT}}", commit)
    (out / "README.md").write_text(card, encoding="utf-8")
    print(f"{len(meta)} samples, {len(turns)} turns, {len(summary)} summary rows -> {out}")


if __name__ == "__main__":
    sys.exit(main())
