#!/bin/bash
# Build the C10 prompt WAVs from prompts.tsv with Piper (open voices, see README.md) and sox, and write manifest.json.
# Run once; the WAVs are then frozen and every run checks their SHA-256 against the manifest.
# Needs: uv (uvx), sox, curl. The voice files are downloaded into voices/ (not committed) and checked by hash.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PIPER="uvx --from piper-tts==1.9.0 piper"
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main
mkdir -p voices wav/de wav/en wav/de-phone
get() {  # $1 path under piper-voices, $2 sha256 of the .onnx
  local f=voices/$(basename "$1")
  [ -f "$f.onnx" ] || curl -sfL -o "$f.onnx" "$BASE/$1.onnx"
  [ -f "$f.onnx.json" ] || curl -sfL -o "$f.onnx.json" "$BASE/$1.onnx.json"
  echo "$2  $f.onnx" | shasum -a 256 -c - >/dev/null
}
get de/de_DE/thorsten/medium/de_DE-thorsten-medium fd270eb3d1ebf91d763f8a0f949b1b1bebdfefaea18c3aaf8577dd34536e064f
get en/en_US/ljspeech/high/en_US-ljspeech-high 5d4f08ba6a2a48c44592eed3ce56bf85e9de3dd4e20df90541ae68a8310c029a
while IFS=$'\t' read -r id kind kde ken de en <&3; do
  printf '%s\n' "$de" | $PIPER -m voices/de_DE-thorsten-medium.onnx -f "wav/de/$id.raw.wav" 2>/dev/null
  printf '%s\n' "$en" | $PIPER -m voices/en_US-ljspeech-high.onnx -f "wav/en/$id.raw.wav" 2>/dev/null
  for l in de en; do
    sox "wav/$l/$id.raw.wav" -r 24000 -c 1 -b 16 "wav/$l/$id.wav" norm -3
    rm "wav/$l/$id.raw.wav"
  done
  # telephone band: 8 kHz, 300 to 3400 Hz, back to 24 kHz for the models
  sox "wav/de/$id.wav" -r 8000 -t wav - sinc 300-3400 | sox -t wav - -r 24000 -b 16 "wav/de-phone/$id.wav"
done 3< <(tail -n +2 prompts.tsv)
python3 - <<'PY'
import csv, hashlib, json, wave, pathlib
rows = list(csv.DictReader(open("prompts.tsv", encoding="utf-8"), delimiter="\t"))
items = []
for set_ in ("de", "en", "de-phone"):
    lang = "en" if set_ == "en" else "de"
    for r in rows:
        p = pathlib.Path("wav") / set_ / f"{r['id']}.wav"
        with wave.open(str(p)) as w:
            dur = w.getnframes() / w.getframerate()
        kw = r["keywords_en" if lang == "en" else "keywords_de"]
        items.append({
            "set": set_, "id": r["id"], "kind": r["kind"], "lang": lang,
            "text": r[lang], "keywords": [k for k in kw.split("|") if k and k != "-"],
            "wav": str(p), "seconds": round(dur, 3),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
json.dump({"test": "c10",
           "voices": {"de": "Piper 1.9.0 de_DE-thorsten-medium (data CC0)",
                      "en": "Piper 1.9.0 en_US-ljspeech-high (data public domain)"},
           "format": "24 kHz mono 16-bit PCM WAV", "items": items},
          open("manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(items), "items")
PY
