"""Cut the C10 listening samples of one run: the single-session dialog WAVs of a fixed subset, as MP3.

usage: samples.py <run dir>
Writes samples/c10/<arm>/<run>/<set>_<id>.mp3 (mono, 48 kbit/s, at most 40 s) and samples.json. The full WAVs stay out of
git (wav/ is ignored); these MP3s are the part that is kept, for a write-up and the Hugging Face dataset.
Needs ffmpeg with libmp3lame.
"""
import json, subprocess, sys
from pathlib import Path

# plan/c10.md "Listening samples": the same prompts for every arm
SUBSET = [("de", "f01"), ("de", "s01"), ("de", "s04"), ("en", "f01"), ("en", "s01"), ("en", "s04"), ("de-phone", "s04")]


def main():
    run = Path(sys.argv[1])
    rows = {(r["set"], r["id"]): r for r in map(json.loads, (run / "scored.jsonl").open(encoding="utf-8"))
            if r.get("mode", "single") == "single"}
    # binaries never live under results/ (the leak scan cannot check them), so the MP3s go to samples/c10/<arm>/<run>/
    root = Path(__file__).resolve().parents[2]
    out = root / "samples/c10" / run.resolve().parent.name / run.resolve().name
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for set_, id_ in SUBSET:
        r = rows.get((set_, id_))
        w = run / "wav/single" / f"c00_{set_}_{id_}.wav"
        if not r or not w.exists():
            continue
        f = out / f"{set_}_{id_}.mp3"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(w), "-t", "40", "-ac", "1",
                        "-c:a", "libmp3lame", "-b:a", "48k", str(f)], check=True)
        meta.append({"file": str(f.relative_to(root)), "set": set_, "id": id_, "lang": r["lang"], "kind": r["kind"],
                     "ttfa_s": r.get("ttfa_s"), "asr": r.get("asr"), "model_text": r.get("text"),
                     "keyword_hit": r.get("keyword_hit")})
    json.dump(meta, open(run / "samples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(meta), "samples in", out)


if __name__ == "__main__":
    main()
