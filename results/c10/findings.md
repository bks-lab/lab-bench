# C10 findings: open full-duplex voice models on one RTX 4090

Run 2026-12-07 on `hssgpu01` (RTX 4090, 24 GB), client and server on the same VM. Design and every change
after the first run: [plan/c10.md](../../plan/c10.md). Per-run tables: `results/c10/<arm>/<run>/score.md`.
Listening samples: `samples/c10/`.

| arm | VRAM | time to first audio, median (de / en / de-phone) | facts with keyword (of 60) | answer in the prompt's language | capacity (rule) | holds without failure, underrun or waiting |
|---|---|---|---|---|---|---|
| sophon-4b-flash | 19.4 GB | 1.93 / 0.21 / 1.88 s | 40 | 86/90 | 0 | 8 |
| haru-4b (run 0857Z) | 12.0 GB | 1.68 / 4.36 / 0.12 s | 4 | 55/80 | 0 | 2 |
| personaplex-7b | 23.3 GB | 0.21 / 0.36 / 0.24 s | 17 | 30/89 | 1 | 1 |
| moshi-7b | 17.0 GB | 0.03 / 0.03 / 1.87 s | 15 | 34/71 | 0 | 1 |

- **Only Sophon holds a German conversation.** 12 of 20 German facts, 16 of 20 English. Its German answers
  come after about 2 s because its end-of-turn check has prompt tables for English and Chinese only; with
  the language hint `de` the check fails and the server answers 2 s after the user goes quiet. With `en`
  it answers German in 0.08 s but speaks it with English pronunciation (6-prompt check, `sophon-4b-flash-langen`,
  not ranked; that run stayed on the lab machine and is not in this commit). The vendor's 24 GB config allows
  8 sessions; up to 8 the answer time stays flat with no underrun, the ninth is refused.
- **PersonaPlex and Moshi answer English only.** PersonaPlex answers every German prompt in English and
  ignores the role prompt (it invents a hospital, an "Ivy League Office", a weather service, and phone numbers).
  Moshi keeps talking while the prompt plays, so its 0.03 s is not speed; its German is not meaningful.
  Both servers serve one conversation at a time: further clients wait for the running one and time out from 8.
- **Haru gave no usable conversation**, also with a 2.5 s / 20 s greeting window: it greets for 17 s (median)
  and then barely takes up the question. The first run with a 6 s / 10 s window (`20261207T0534Z`) is
  confounded by the protocol, its prompts fell into the greeting; it is kept, not ranked. Haru shares the card
  between sessions, but audio breaks up from 4 at once (2.5 % underrun at 4, 47 % at 8).
- **No arm meets the capacity rule** at N = 1 except PersonaPlex: Sophon misses the 1.5 s p95 in German by its
  2 s fallback, Haru and Moshi by unanswered or late turns (counted as 20 s).

Limitations: synthetic prompt voices (Piper), content scored by ASR and keywords, one run per arm, published
server defaults. Turn-taking and interruptions are not scored.
