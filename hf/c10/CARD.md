---
license: cc-by-4.0
language:
  - de
  - en
pretty_name: "C10: open full-duplex voice models on one RTX 4090"
tags:
  - benchmark
  - speech
  - full-duplex
  - spoken-dialogue
  - german
  - local-models
size_categories:
  - n<1K
configs:
  - config_name: samples
    data_dir: audio
    default: true
  - config_name: turns
    data_files: data/turns.jsonl
  - config_name: summary
    data_files: data/summary.jsonl
---

# C10: open full-duplex voice models on one RTX 4090

Listening samples and results of test C10 of [lab-bench](https://github.com/bks-lab/lab-bench), the test bench
BKS-Lab uses to decide which open model can run a task on hardware we control. C10 asks whether one RTX 4090
(24 GB) can hold a spoken conversation with an open full-duplex model, how fast it answers, and how many
conversations it holds at once, in German and in English.

Built from commit `{{COMMIT}}`. The test plan, written before the first run, is
[plan/c10.md](https://github.com/bks-lab/lab-bench/blob/main/plan/c10.md); code in `bench/c10/`.

## Models

| arm | weights | licence of the weights |
|---|---|---|
| sophon-4b-flash | adventists-ai/Sophon-Realtime-4B-Flash | Apache 2.0 |
| haru-4b | higurashi-ai/Haru-4B | Apache 2.0 |
| personaplex-7b | nvidia/personaplex-7b-v1 | NVIDIA Open Model License |
| moshi-7b | kyutai/moshiko-pytorch-bf16 | CC BY 4.0 |

Each model ran behind its own published server (vLLM-Omni Realtime API for Sophon, `haru.server`, the moshi
server and NVIDIA's fork of it), client and server on the same machine, so the numbers carry no network delay.

## Results in short

Full summary: [results/c10/findings.md](https://github.com/bks-lab/lab-bench/blob/main/results/c10/findings.md).

- Only Sophon-Realtime-4B-Flash holds a German conversation: 12 of 20 German facts, 16 of 20 English, 8
  sessions at once without underrun. Its German answers come after about 2 s, because its end-of-turn check
  has prompt tables for English and Chinese only.
- PersonaPlex-7B and Moshi-7B answer in English only (0 of 20 German facts) and serve one conversation at a time.
- Haru-4B gave no usable conversation: it greets for about 17 s and then barely takes up the question.

## Configs

**samples.** A fixed subset of the single-session dialogs, the same prompts for every model: the prompt (a
synthetic voice) and the model's answer as a caller with a 200 ms jitter buffer would hear it, MP3 mono 48 kbit/s.
Columns: model, prompt set (`de`, `en`, `de-phone` = German band-limited to 300 to 3400 Hz), prompt id, time to
first audio, the ASR transcript of the answer, the model's own text stream where the protocol has one, and
whether a factual answer contained a reference keyword.

**turns.** One row per single-session turn, 90 per model (30 prompts in German, the same 30 in English, the German
ones again in telephone band).

**summary.** One row per model and phase: single sessions per prompt set, and each level of the concurrency
ladder (1, 2, 4, 8, 16 conversations at once). Time to first audio as median and p95 with 95 % bootstrap
intervals, underrun share, factual answers with a reference keyword, answers in the prompt's language, GPU
energy per conversation minute, and the capacity (largest level with p95 at or below 1.5 s, at most 1 %
underrun, no failed session, and p95 time until the server accepts the session at most 1.5 s above its
single-session median).

## Limitations

- The prompts are spoken by synthetic open voices (Piper: Thorsten for German, LJ Speech for English), not by people.
- Content is scored by ASR (parakeet-tdt-0.6b-v3 for German, whisper-large-v3-turbo for English) and keywords;
  ASR errors count against the model. Naturalness, turn-taking and interruptions are not scored here.
- One machine, one run per model. Server settings are the published defaults, see `bench/c10/arms/`.

## Licence

The prompt texts and voices were made for this test. The tables and this card are CC BY 4.0. The audio contains
model output; the weights' licences are listed above, and none of them claims rights to the output.
