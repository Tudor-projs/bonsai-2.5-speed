# bonsai-2.5-speed

Fast local inference for **PrismML's Ternary Bonsai 2.5 27B** on a single **AMD Radeon RX 9070 (16 GB)** under Windows, plus an **agent harness** tested on a 1-million-token project benchmark.

- **~170-185 tok/s** at short context on one RX 9070 (stock llama.cpp with Vulkan on the same card: ~52 tok/s).
- A llama.cpp fork with speculative decoding through a small trained **helper model** (DFlash2, 16-token blocks checked as a tree) and a set of fused / specialised AMD kernels.
- An agent loop whose prompt stays **cache-friendly** on hybrid (DeltaNet) models, with a **repeat guard**; it finished a 21-request, ~1M-token project with **75/75** hidden checks in **18 minutes**.

## What is in this repo

| Folder | What |
|---|---|
| `engine/` | llama.cpp fork with the speed work. Every change is switched by a `DAILY4B_*` environment variable (the name comes from the 4B engine it started in). `build_windows.cmd` builds it. |
| `launch/serve_bonsai.cmd` | The plain server launcher with all switches set, with the settings used daily. |
| `launch/bonsai.py` | **Recommended start:** the engine plus a context layer. Three start modes (`normal`, `harness`, `nvidia`) or `custom`; a small menu when started without options. |
| `launch/start_bonsai.cmd` | Double-click start: opens the mode menu (or pass a mode, e.g. `start_bonsai.cmd normal`). |
| `harness/` | Agent loop (`milloop.py`) and the 1M-token project benchmark (`scenario.py`, hidden checks in `checks.py`, self-test with reference solutions). |
| `sandbox/` | Rootless Podman sandbox that runs model-written code: no network, read-only inputs, CPU / memory / time limits. |
| `results/` | The measured benchmark tables. |

## Speed (RX 9070, Windows, ROCm 7.2)

**Engine + harness - what you get.** The harness keeps Bonsai's working context short however long you work, so the speed does not fall over a long session. Measured over the whole 1M-token project below (223 actions, 18 minutes):

| Working context | 0-8k | 8-12k | 12-16k | 16-20k | 20-24k | 24-34k | Whole project |
|---|---|---|---|---|---|---|---|
| Writing speed | 203 tok/s | 182 tok/s | 177 tok/s | 212 tok/s | 169 tok/s | 210 tok/s | **205 tok/s** |

The context averaged 16k and never passed 34k, although ~1M tokens of material arrived over the project.

**Engine alone vs stock llama.cpp** (same card, short context): ~170-185 tok/s vs 52.6 tok/s (llama.cpp with Vulkan). Prompt reading: ~850-950 tok/s.

Speed depends on what is being written, because the helper guesses predictable text better: in testing, plain prose ran at ~157 tok/s and code at up to ~430 tok/s.

**Mainline llama.cpp with the same helper** (same 5 prompts, greedy, 256 tokens, thinking off, same model and helper files, 2 rounds):

| Setup | Average | chat / code / story / explanation / 18k document |
|---|---|---|
| mainline llama.cpp (b12483), Vulkan, no helper | 53.2 tok/s | 54.5 / 54.4 / 54.3 / 54.4 / 48.5 |
| mainline Vulkan + this helper (`--spec-type draft-dflash2`) | 13.0 tok/s (0% of guesses accepted) | 13.6 / 13.6 / 11.5 / 13.5 / 12.6 |
| mainline ROCm + this helper | 11.9 tok/s (0% accepted) | 12.2 / 12.2 / 12.3 / 12.2 / 10.6 |
| **this fork + this helper** (tree of 16 + kernels) | **188.4 tok/s** | 169.2 / 430.0 / 114.5 / 143.2 / 85.3 |

Mainline loads the helper but accepts none of its guesses. The likely cause: Bonsai stores its token table and output head in a rotated (Hadamard) form; this fork's helper code undoes the rotation, mainline's DFlash2 code currently does not. So the speedup needs this fork. On chat, code and the 18k document, this fork's output matched stock mainline Vulkan word for word (story and explanation differ slightly, from the 8-bit activations below).

**Exactness:** the 8-bit-activation and attention-tile switches (`DAILY4B_Q8ACT`, `DAILY4B_FA_GQA4`, `DAILY4B_FA_GQA8`) are *not* bit-exact: perplexity +0.04-0.08% (within noise), same top token ~99.4% (llama.cpp's own large-batch kernels differ from single-token ones by about the same). Remove those three switches from the launcher for output identical to the exact path (about 9% slower).

**Long chats:** start the engine with `launch\bonsai.py` (see *Long chats at full speed* below). Without it, one ever-growing conversation fills the 128k window: on the 1M-token project that wrote at 17 tok/s and took 100 minutes.

## Models (not in this repo)

| File | Size | Where |
|---|---|---|
| `Ternary-Bonsai-2.5-27B-Q2_0.gguf` | 7.15 GB | PrismML: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-gguf (their license applies) |
| `Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf` (helper) | 1.06 GB | **[I3lueee/Bonsai-2.5-27B-DFlash2-b16-helper-GGUF](https://huggingface.co/I3lueee/Bonsai-2.5-27B-DFlash2-b16-helper-GGUF)** - a refit of [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (via [naklitechie/Qwen3.8-27B-DFlash2-ternary-bonsai2](https://huggingface.co/naklitechie/Qwen3.8-27B-DFlash2-ternary-bonsai2), both Apache 2.0): retrained on ~4,000 of Bonsai 2.5's own answers, then again for 16-token blocks. That took the four-prompt benchmark from 144.9 to 168.8 tok/s together with engine fixes (+6.3% from the first refit alone). |

Put both in a `models/` folder next to `launch/`, or set `BONSAI_MODELS` to their folder.

## Why there is no bigger helper

Two methods were tried to create a new, bigger helper that beats the published one. Both were measured against it on: tokens accepted per check on held-out answers from sources never used in training (chat, non-English, maths, code, creative writing, tool calls, long documents), engine speed, and the 1M-token project below.

| | **Published helper** | Retrained on more data | 8-layer helper |
|---|---|---|---|
| Size | 1.9B, 5 layers | 1.9B, 5 layers | 2.9B, 8 layers |
| File (Q4_K_M) | 1.06 GB | 1.06 GB | 1.63 GB |
| Training on Bonsai 2.5 answers | 3,960 answers | + 4,715 more (adds non-English, tool calls, long documents) | + the same 4,715 |
| Tokens accepted per check (held-out average) | 4.86 | 4.89 (+0.6%) | 4.87 (+0.3%) |
| Write speed: chat / code / 18k document | 156 / 432 / 86 tok/s | 155 / 434 / 86 tok/s | 141 / 346 / 78 tok/s |
| 1M-token project (final checks) | 75/75 | 75/75 | 75/75 |

- **More data barely moved it.** The only gains were where the data was new: tool calls +2.1%, non-English +0.9%.
- **More layers didn't help, and a bigger helper costs time on every step.** The 8-layer helper is 9-20% slower; to break even it would need about 8% more accepted tokens, and it got 0.3%.
- **Caveat:** the extra layers were made by copying existing ones and trained with LoRA only (what fits on a 16 GB card). A larger helper trained fully on much more data might do better; that was not tested.

## Build (Windows)

Needs Visual Studio 2022 (C++), CMake + Ninja, and the AMD HIP SDK (ROCm 7.2 for Windows) at its default path. Target: gfx1201 (RX 9070 / 9070 XT).

```
engine\build_windows.cmd
```

The binaries land in `engine\bin`.

**Don't want to compile?** Download the ready-built engine from [Releases](https://github.com/Tudor-projs/bonsai-2.5-speed/releases) (`bonsai-2.5-speed-engine-win-rocm7.2-gfx1201.zip`) and unzip its `bin` folder into `engine\bin`. You still need the AMD HIP SDK (ROCm 7.2) installed. (`build_windows.cmd nv` builds an NVIDIA CUDA variant, untested here for Bonsai.)

## Run

```
launch\serve_bonsai.cmd
```

An OpenAI-compatible server starts at `http://127.0.0.1:8097` (`/v1/chat/completions`). Override `BONSAI_BIN` / `BONSAI_MODELS` to use other folders.

**Thinking:** Bonsai 2.5's chat template thinks by default (reasoning effort `xhigh`) unless the app sends `chat_template_kwargs: {"enable_thinking": false}`. All numbers in this README are with thinking off. Thinking does not change the speed per token, but each answer starts with a long reasoning part. `launch\bonsai.py --thinking off` (or `on`) sets it for every request, for apps that cannot send the setting; `auto` (the default) leaves it to the app.

## Start modes

```
launch\start_bonsai.cmd                    (double-click: a menu asks for the mode)
python launch\bonsai.py normal | harness | nvidia
python launch\bonsai.py custom [options] [-- extra llama-server args]
```

| Mode | What it sets up | For |
|---|---|---|
| `normal` | Engine at **112k tokens** with the 8-bit cache and the q8-reading attention (`DAILY4B_FA_Q8`); no compaction. | One long answer in a single pass (e.g. 50-110k tokens of thinking on a hard problem). |
| `harness` | Our context policy with its published settings (below), engine at 64k f16, plus the **long-answer handover**. | Daily use: long chats and long answers, fastest overall. |
| `nvidia` | NVIDIA's handoff policy with its published settings (below), engine at 64k f16, plus the long-answer handover. | The same, with NVIDIA's recap method. |
| `custom` | Any options; options not given keep the `harness` defaults. Options without a mode word also mean custom, so old command lines keep working. | Experiments. |

**Why 112k and not 128k:** on a 16 GB card the 8-bit cache for 128k plus the model and helper overflow the card's memory; the engine then
runs ~25% slower even on short answers (measured: 128k 135 tok/s, 112k 174 tok/s, 96k 176 tok/s on the same short prompt). 112k is the
largest size that fits.

**The 8-bit cache switch (`DAILY4B_FA_Q8`, now on in `serve_bonsai.cmd`):** without it the tree-check attention converts the whole 8-bit
cache to f16 at every step, which gets slower the deeper the answer goes. With it the attention reads the 8-bit cache directly. Measured
41k tokens deep on the 128k setup: 98 -> 252 tok/s (greedy), 70 -> 224 tok/s (temperature 0.6), text byte-identical. It has no effect on
the default f16 cache.

### Long answers: the long-answer handover

The context policies below keep a **conversation** short. A single **answer** can still outgrow the engine's window - a thinking model on a
hard coding problem can write 50-130k tokens of reasoning before it answers, and at 64k the answer used to stop mid-thought. In `harness`
and `nvidia` mode (and `custom`, `--think-budget`) the answer is written in pieces instead:

1. The request carries one rule: the reasoning budget per context (50,000 tokens), that token use will be shown when it gets close, and
   that at 90% the model writes a handoff note to itself.
2. The model's thinking runs untouched until 80% (40k), where one line shows its token use; at 90% (45k) a second line says it is time to
   write the note.
3. When the note is written (or, as a safety net, when the budget is used up and the harness asks for it), the answer continues in a
   **fresh context**: the same request plus the note, placed as the model's own earlier reasoning and ending with "Picking up from my note
   and continuing with the next step it names", so it continues instead of starting over. For the first 1,000 tokens it cannot close its
   thinking.
4. Each piece extends the previous token list exactly, so the engine's cache is reused - only the new lines are read.

Requests with tools, with thinking switched off, or asking for several choices are passed through unchanged.

**Measured on 14 hard LiveCodeBench problems** (Bonsai thinking, temperature 0.6, one try each; among the hardest in the set, none solved
with a 4k-token cap):

| Setup | Solved | Tokens | Time |
|---|---|---|---|
| Uncut thinking, 128k engine | 11 / 14 | 749k | 3.5 h (before the 8-bit cache switch) |
| `harness` mode with the long-answer handover, 64k engine | **11 / 14** | 568k | **71 min** |

Two problems that no single run had solved were solved on extra tries - both needed 105-134k tokens of reasoning, beyond what the 64k
engine holds in one pass: with the handover 2 of 4 tries, uncut at 128k 1 of 4. Answers run at 120-150 tok/s with the handover against
~80-100 tok/s uncut at 100k+ tokens, because every fresh context starts shallow again.

Options: `--think-budget` (tokens per context, 50,000; 0 = off), `--budget-warn` (0.8,0.9), `--handover-tokens` (longest note, 4,000),
`--max-handovers` (6), `--resume-think` (1,000), `--note-check` (1,000).

### Loop guard (thinking off)

Long answers with thinking **off** can run away in a loop: in our runs the later part copied earlier text word for word (50-100% of it,
the same lines 50-60 times) until the token limit. Long **thinking** never did (0% copied text, even in answers that failed). Every
thinking-off chat request therefore gets llama.cpp's DRY sampler with a high threshold: a token is penalised only if it would extend a
word-for-word copy that is already 64 tokens long, also across line breaks. Normal text is untouched (with greedy decoding the output is
identical with and without it); a loop is broken at its first repeat. Measured: continuing a looping answer from just before its loop,
without the guard it kept going for 6,000+ tokens, with it the answer ended after 96 and 781 tokens (two seeds); on 5 problems 3 solved and
0 loops with it, 2 solved and 1 loop (110k tokens) without. DRY runs on the CPU instead of the on-card sampler (~3% slower; same output
distribution, checked). Apps that send their own `dry_*` settings keep them; `--no-loop-guard` turns it off.

## Long chats at full speed: context policies

The `harness` and `nvidia` start modes use these policies with the settings below (`custom` takes them as options):

```
python launch\bonsai.py harness                          (= --context-policy harness)
python launch\bonsai.py nvidia                           (= --context-policy handoff)
python launch\bonsai.py custom --context-policy off      (plain llama-server)
```

It starts the engine plus a small context layer in front of it, on the same port (8097). Any OpenAI-compatible app works unchanged. Arguments after `--` go to llama-server.

**Shortening happens while you read.** The moment the model's reply ends, the context layer checks whether the conversation has grown long. If it has, it shortens it in the background and pre-loads the shortened prompt into the engine's cache, all during the time you spend reading the reply. Your next message then only has its own words to read, so the reply starts in under a second however long the chat has run. (If you answer before the background step is done, you wait only for the rest of it.)

| Policy | How it keeps the conversation short | When the background step runs |
|---|---|---|
| `harness` | The latest messages stay word for word; older messages become one short line each. Before a message is shortened, the model reads it in full once and writes its facts into short notes (a later change replaces the old value), so nothing is lost when the line keeps only its first 160 characters. | When the word-for-word part passes 16k tokens (shortened to ~6k; the oldest lines are dropped past 6k, their facts are already in the notes). |
| `handoff` | NVIDIA's method (arXiv 2611.05306): the model writes a recap, and the chat continues from the recap plus the newest messages. | When the conversation passes 18k tokens. |
| `off` | Nothing. | Never. |

Options: `--clip-at`, `--clip-to`, `--fold-at`, `--recap-at`, `--notes-tokens` (longest notes, 1,200 by default), and `--max-context` (hard limit per request, 28k by default). `GET /bonsai/status` shows whether a background step is running.

**Measured: a 600-message chat** (`launch\longchat600.py`; each message pastes ~1,000 characters of a document plus a question; three facts are stated in message 1 and asked for again every 100 messages):

| | `harness` | `handoff` |
|---|---|---|
| Messages finished | 600/600 | 600/600 |
| Writing speed, per 100 messages | 371 / 373 / 368 / 360 / 375 / 369 tok/s | 385 / 381 / 369 / 374 / 375 / 389 tok/s |
| Wait before the first word | median 0.73 s, worst 0.94 s | median 0.71 s, worst 0.98 s |
| Context held (average / peak) | 15.8k / 23.8k tokens | 9.6k / 18.2k tokens |
| Facts recalled | 6/6 | 6/6 |
| Background steps | 18, each needing 11-30 s of reading time | 11, each needing 7-10 s |

The background-step times above were measured before the correction fix below; with it, `harness` steps take 23-30 s (the model now reads old messages in full before shortening them).

**Measured: a correction halfway through** (`launch\longchat_correction.py`): the same 600-message chat, but message 301 changes two of the three facts (the third stays as a control), and they are asked for every 50 messages. In the *hidden* version the correction sits at the end of a long document message, past the 160 characters a one-line summary keeps.

| After the correction (7 checks, messages 310-600) | `harness` | `handoff` |
|---|---|---|
| Plain correction: new values / old value came back | 7/7 / 0 | 7/7 / 0 |
| Hidden correction: new values / old value came back | 7/7 / 0 (1/7 before the fix) | 7/7 / 0 |
| Background step | 23-30 s | 7-10 s |
| Wait before the first word (worst) | 0.95 s | 0.99 s* |

*Measured on the hidden-correction run; during the plain run an unrelated job loaded the PC's CPU (recall unaffected).

With `off` (plain llama-server), a 120-message chat with larger pastes ran out of room at message 45. The writing speeds above are high because summarising this text is easy for the helper to guess; normal prose runs at ~157-200 tok/s.

Which to choose: `harness` keeps more of the older messages (in the 1M-token project it was the one that remembered a small detail from twelve requests earlier); `handoff` holds a smaller context and its background steps are shorter.

## The 1M-token project benchmark

A realistic long project instead of one huge prompt: a bakery billing and reporting tool built over **21 requests**, with **~985k tokens of material** arriving step by step:
- sales exports in three formats;
- a 157k-token tax regulation and a later amendment;
- an API reference with a deprecated trap endpoint;
- production logs that hide two incidents;
- meeting transcripts with decisions buried in chatter;
- two SVG pictures edited over several requests (including "undo the colour change from the first edit");
- design records and "remind me" questions.

Hidden checks score every request and the final project (75 checks). `selftest.py` proves the checks: two correct reference solutions pass everything, 17 planted defects are all caught, and an empty project scores 0/75.

Results with Bonsai 2.5 27B (one run each, greedy, 30 actions per request):

| Context policy | Requests fully right | Final project | Time | Context held (avg) |
|---|---|---|---|---|
| Base: attachments pasted into one long chat (128k window) | 20/21 | 74/75 | 100 min | 87.5k |
| Harness, rebuilt prompt each action | 21/21 | 75/75 | 83 min | 15.6k |
| **Harness, cache-friendly + repeat guard** (`--modes harness_ac --repeat-guard`) | 20/21 | **75/75** | **18 min** | 16.2k |
| Recap-and-restart at 24k (EoCC from arXiv 2611.05306) | 19/21 | 73/75 | 14 min | 12.6k |

Findings:
- **Long context is slow on this card.** Holding ~90k tokens, Bonsai wrote at ~17 tok/s; holding ~15k, it wrote at ~165-205 tok/s.
- **Hybrid models need append-only prompts.** Bonsai's DeltaNet layers cannot be rewound to an arbitrary point, so llama-server can only resume a cached prompt from checkpoints at the start of the last user message. A harness that rebuilds its prompt re-reads it every action (4M tokens over the project). The cache-friendly harness rebuilds only every 8 actions and otherwise appends: 0.5M tokens re-read, 18 minutes instead of 83.
- **Recaps lose details.** Only the harness modes (which keep one short line per past action) remembered the original logo colour twelve requests later.
- **Greedy decoding gets stuck repeating an action.** The repeat guard re-asks with a warning and, if needed, removes that action type for one try.

Run it (needs the sandbox image, see `sandbox/`):

```
python harness/selftest.py
python harness/milloop.py --modes harness_ac --repeat-guard --tag mine
python harness/summary.py mine
```

## License

- `engine/`: llama.cpp (MIT, see `engine/LICENSE`) with the changes in this repo under the same license.
- Everything else in this repo: MIT, see `LICENSE`.
- The models keep their own licenses.

## AI Disclosure

This project was developed using a frontier AI coding agent.
