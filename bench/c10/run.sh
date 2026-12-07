#!/bin/bash
# C10 run for one arm: start the server, wait for it, run the single set and the concurrency ladder, stop it.
# usage: bench/c10/run.sh <arm> [all|single|ladder]   env: C10_HOME (default ~/c10), C10_LIMIT (single: first n items)
set -uo pipefail
ARM=$1; MODE=${2:-all}
export C10_HOME=${C10_HOME:-$HOME/c10}
REPO=$C10_HOME/repo; A=$REPO/bench/c10/arms/$ARM.json; PY=$C10_HOME/.venv-client/bin/python
# C10_OUT: write into an existing run directory (e.g. rerun the ladder only); gpu.csv is then appended to
RUN=$(date -u +%Y%m%dT%H%MZ); OUT=${C10_OUT:-$REPO/results/c10/$ARM/$RUN}; mkdir -p "$OUT"
j() { python3 -c "import json,sys; print(json.load(open('$A')).get('$1',''))"; }
cp "$A" "$OUT/arm.json"
# machine record (C0), written by the runner
python3 - "$OUT/machine.json" "$ARM" <<'PYM'
import json, subprocess, sys, platform, os, glob
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"error {e}"
w = json.load(open(os.path.expandvars("$C10_HOME/repo/bench/c10/arms/" + sys.argv[2] + ".json")))
repo = w["weights"].replace("/", "--")
refs = glob.glob(f"/opt/hf-cache/hub/models--{repo}/refs/main")
rec = {
 "host": platform.node(), "os": sh("lsb_release -ds"), "kernel": platform.release(),
 "cpu": sh("lscpu | grep 'Model name' | cut -d: -f2").strip(), "vcpus": os.cpu_count(),
 "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
 "gpu": sh("nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.gr,clocks.mem --format=csv,noheader"),
 "cuda": sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"),
 "weights": w["weights"], "weights_revision": open(refs[0]).read().strip() if refs else None,
 "code": w["code"],
 "code_commits": {os.path.basename(d): sh(f"git -C {d} rev-parse HEAD") for d in [os.path.expandvars(p) for p in ("$C10_HOME/sophon", "$C10_HOME/haru", "$HOME/s2s/personaplex")] if os.path.isdir(d)},
}
json.dump(rec, open(sys.argv[1], "w"), indent=1)
PYM
IDLE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ -f "$OUT/idle.json" ] || echo "{\"idle_vram_mib\": $IDLE}" > "$OUT/idle.json"
nvidia-smi --query-gpu=timestamp,memory.used,power.draw,utilization.gpu,temperature.gpu --format=csv -l 1 >> "$OUT/gpu.csv" &
SMI=$!
T0=$(date +%s.%N)
bash -c "$(j start)"
OK=0
for i in $(seq 1 360); do bash -c "$(j health)" >/dev/null 2>&1 && { OK=1; break; }; sleep 5; done
T1=$(date +%s.%N)
[ -f "$OUT/load.json" ] || echo "{\"server_ready\": $OK, \"load_s\": $(python3 -c "print(round($T1-$T0,1))")}" > "$OUT/load.json"
cat "$OUT/load.json"
if [ $OK = 1 ]; then
  sleep 5
  cd "$REPO"
  if [ "$MODE" = all ] || [ "$MODE" = single ]; then
    $PY bench/c10/client.py "$A" single --out "$OUT" ${C10_LIMIT:+--limit $C10_LIMIT} 2>&1 | tee "$OUT/single.log"
  fi
  if [ "$MODE" = all ] || [ "$MODE" = ladder ]; then
    $PY bench/c10/client.py "$A" ladder --out "$OUT" ${C10_LEVELS:+--levels $C10_LEVELS} 2>&1 | tee "$OUT/ladder.log"
  fi
fi
bash -c "$(j stop)" >/dev/null 2>&1
sleep 5
kill $SMI 2>/dev/null
# score with ASR once the GPU is free again (C10_ASR_PY: python of an env with faster_whisper and nemo)
ASR_PY=${C10_ASR_PY:-$HOME/asr-bench/.venv/bin/python}
# ctranslate2 (faster_whisper) loads libcublas.so.12 and cudnn by name: point it at the pip CUDA libs of that env
NV=$($ASR_PY -c "import nvidia, os; print(os.path.dirname(nvidia.__file__))" 2>/dev/null)
[ -n "$NV" ] && export LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cudnn/lib:${LD_LIBRARY_PATH:-}"
[ -f "$OUT/conversations.jsonl" ] && (cd "$REPO" && $ASR_PY bench/c10/score.py "$OUT" > "$OUT/score.log" 2>&1; tail -25 "$OUT/score.log")
echo "DONE $OUT"
