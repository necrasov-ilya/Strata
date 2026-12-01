<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.35 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **Unsloth** | UD-Q8\_K\_XL (22.87 GB), UD-Q4\_K\_XL (17.63 GB), UD-Q4\_K\_M (16.61 GB), UD-IQ4\_XS (15.73 GB), UD-Q3\_K\_XL (13.63 GB), UD-IQ3\_XXS (11.66 GB), UD-Q2\_K\_XL (9.14 GB), UD-IQ2\_XXS (8.49 GB), UD-IQ1\_M (8.02 GB), UD-IQ1\_S (7.76 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.22-windows-x64-setup.exe` · `Strata-0.2.22-linux-x86_64.AppImage` · `Strata-0.2.22-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

GigaChat4 reference measurements (Linux/CUDA): [`engine/bench/gigachat4_context.py`](engine/bench/gigachat4_context.py) runs the [GigaChat4 llama.cpp build at `0541e50`](https://github.com/ajpqs/test_llama.cpp/commit/0541e50e2fd463b376a3332fd891243aa5ce9c6a) against local GGUFs. It saves the exact prompt and output token IDs, request timings, weight placement, and peak VRAM for matching against another engine. Run it with `--help` for the context and cache settings.

The GigaChat4 Linux/CUDA inference target uses the same pinned CUDA **ggml** libraries, without linking llama.cpp's model runtime. With `LLAMA_DIR` set to the reference checkout and `GGML_LIBS` to its build's `bin` directory:

```bash
cmake -S engine -B engine/build/gigachat4 -G Ninja \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GIGACHAT4_GGML="$LLAMA_DIR/ggml" -DSTRATA_GIGACHAT4_GGML_LIBS="$GGML_LIBS"
cmake --build engine/build/gigachat4 --target strata-gigachat4
engine/build/gigachat4/strata-gigachat4 --model model.gguf --tokens prompt-205.i32 \
  --context 16384 --generate 128
```

The target reads one little-endian int32 token stream and writes comma-separated greedy output token IDs. It preserves the checkpoint's weight formats. The default cache is FP16; `--kv q8_0` and `--kv q4_0` quantize the shared MLA latent and DSA index. `--kv-rotation index` applies a Hadamard transform to DSA queries/keys; `all` also rotates the MLA cache basis. These are opt-in, not RotorQuant.

Routed GigaChat4 expert matrices may independently use `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `Q3_K`, `Q4_K` or `Q6_K`. These low-bit types do not change the required formats of the router, shared experts or attention.

On this checkpoint, shared Q8 costs 5,984 bytes per token across the eight MLA layers, excluding recurrent state. Independent Q8 K and Q4 V needs another 2,304 bytes per token because MLA normally aliases V into K. The RTX 3090 experiment used an explicit attention path to read the real Q4 V; it took more memory and delivered 93.7 vs 96.1 decode tok/s on the same 2,304-token prompt (32-token microbatch, one run). The split cache is not exposed by the runner.

The single-stream CUDA runner reuses the scheduled graph inside each 256-row cache tile. The sparse indexer and mask still select the checkpoint's original causal top-k; no attention window is substituted.

On RTX 3090, apply the [SM86 indexer patch](engine/bench/gigachat4-sm86-indexer.patch) to a separate copy of the pinned llama.cpp checkout and rebuild its `ggml-cuda` target. Point Strata at that build's libraries. The FP16 and Q8_0 indexers handle 64 instead of 32 keys per block for prefill batches of at least 128. Single-token decode and the cache format are unchanged.

```bash
patch -d "$LLAMA_DIR" -p1 < engine/bench/gigachat4-sm86-indexer.patch
cmake --build "$LLAMA_BUILD" --target ggml-cuda
```

On Mixed20 with Q8_0 caches and 512-token batches, the patched and control backends produced bit-identical logits at all 24 checkpoints and the same 128 generated IDs across the 32K and 64K Russian retrieval prompts. Both recovered all three codes in each prompt.

Prefill chunks that do not need logits update the final layer's cache without projecting a vocabulary row. Untied input embeddings stay memory-mapped on the CPU when GPU room is needed for routed experts.

`--expert-cache-mib N` uses spare VRAM for an experimental decode-only GPU expert bank. The runner logs hits, misses and uploaded bytes.

Replay archived prompts with `python3 engine/bench/gigachat4_native.py NATIVE OUTPUT REFERENCE_VARIANT [REFERENCE_VARIANT ...] --warmup 256`. Prompts and cache precision match the archived run; output IDs, paired speeds, placement logs and sampled VRAM are recorded separately for each seed.

Pass `--prefill-timing` to the native runner to record `prefill_chunk=<start> <end> <seconds>` in stderr after inference. Bounds are zero-based and end-exclusive. Each duration includes graph and input preparation for that batch, but excludes warmup and logit-file writes.

To compare final prompt logits against llama.cpp on the same token IDs:

```bash
c++ -std=c++20 -O2 -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/common" -I"$LLAMA_DIR/ggml/include" \
  engine/bench/gigachat4_logits.cpp -L"$GGML_LIBS" -Wl,-rpath,"$GGML_LIBS" \
  -lllama-common -lllama -o /tmp/gigachat4-logits
/tmp/gigachat4-logits model.gguf prompt-205.i32 4096 ref 256 2304
engine/build/gigachat4/strata-gigachat4 --model model.gguf --tokens prompt-205.i32 \
  --context 4096 --length 2304 --generate 0 --dump-logits native-2304.f32
engine/bench/gigachat4_parity.py ref-2304.f32 native-2304.f32 --max-kl 0.0001
```

With `--dump-logits PREFIX --checkpoint-every N`, the runner also saves `PREFIX-<prompt_tokens>.f32` at each interval and at the final token. `N` must be a multiple of `--batch`. Use the same checkpoints and token IDs for both engines.

Long-context retrieval uses three distinct codes at 10%, 50%, and 90% of the prompt. Build inputs with `python3 engine/bench/gigachat4_retrieval.py TOKENIZER_DIR build OUTPUT 131072 262144` (`jinja2` and `tokenizers` required). Run the native binary on `OUTPUT/<context>.i32` or pass `--fixtures OUTPUT --repeats 1` to the reference benchmark. Score native token IDs with `gigachat4_retrieval.py TOKENIZER_DIR score OUTPUT/<context>.json GENERATED.tokens`.

The native runner and the reference benchmark both accept `--mtp N` for the bundled NextN block. Native MTP is opt-in and currently requires FP16 caches; batch verification can choose different tokens from single-token decode.

Add `--mtp N` to the native replay harness to include proposed/accepted token counts and wall time broken down into draft, verification, and accepted-state commit.

Use `--dflash2 /path/to/dflash_draft/model.safetensors` with the [official GigaChat4-37B draft](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/tree/main/dflash_draft). The native runner and replay harness use the same flag. DFlash2 is opt-in, requires FP16 caches and cannot be combined with `--mtp`.

Use `--dflash2-type q8_0` to load the large draft projections at Q8_0 without modifying the checkpoint. Target weights and cache precision are unchanged.

`--dflash2-depth N` (1–7, default 7) limits how many proposed rows the target verifies per round. The draft still runs its trained eight-row block.

In the first paired 16K replay, Q8_0 reduced draft weights from 1,206 to 702 MiB. Mixed20 went from **1382 prefill / 70.5 decode** with BF16 to **2012 / 109.2 tok/s** with Q8_0 and kept all experts on CUDA. On a separate 4K Calibrated18.7 run with the same target placement, the Q8_0 draft preserved the prompt logits and all 32 emitted token IDs.

Across all three matched 16K prompts with 256 MiB of target headroom, Q8_0 DFlash2 measured **2004 prefill / 105.2 decode** at depth 3 and **1404 / 73.3 tok/s** at depth 7. The depth-7 run offloaded routed experts. Neither beat the default runner's 108.4 decode tok/s on this set; 0/3 and 1/3 complete greedy outputs matched the archived target-only runs, respectively.

The optional [SM86 expert-reuse patch](engine/bench/gigachat4-sm86-experts.patch) groups four verifier rows by expert for the Mixed20 Q4_K gate/up and Q3_K or Q4_K down projections. Apply it like the indexer patch and rebuild `ggml-cuda`. Each row keeps its original route slot and accumulation order.

With Q8_0 DFlash2 depth 3 on three paired 16K prompts, the patch raised median decode from **94.2 to 111.3 tok/s** and reduced median verify time from **19.71 to 18.28 ms per round**. The 257 MiB of target weights offloaded to RAM did not change. All 384 generated IDs and three final prompt logit rows matched their DFlash2 controls bit-for-bit.

For a new weight quantization, run `python3 engine/bench/gigachat4_quant_gate.py run LLAMA_SERVER GSM8K_TEST_JSONL OFFICIAL_Q4_K_M CANDIDATE OUTPUT --exclude PRIOR_SAMPLE_JSON`. It saves every answer and checks the one-sided 95% upper bound on paired accuracy loss against a two-percentage-point margin. Add `--reuse-reference PREVIOUS_OUTPUT` to reuse the same completed official baseline for another candidate.

### GigaChat4 on one RTX 3090

Mixed20 GGUF, FP16 cache, 256-token microbatches, 1 GiB target headroom. Three paired prompts per context, each filling the window minus 512 tokens, with 128 greedy output tokens. Throughput is the median of each engine's timing; peak VRAM is whole-device usage sampled every 250 ms. Strata at `022475d`, llama.cpp at `0541e50`.

| Context | Prefill: llama.cpp → Strata (tok/s) | Decode: llama.cpp → Strata (tok/s) | Peak VRAM: llama.cpp → Strata (GiB) |
| --- | ---: | ---: | ---: |
| 16K | 1934 → 2266 | 101.3 → 108.4 | 22.55 → 22.27 |
| 32K | 1849 → 2018 | 109.0 → 112.3 | 22.76 → 22.47 |
| 64K | 1491 → 1204 | 97.3 → 98.7 | 22.52 → 22.32 |

At 64K Strata offloaded 560 MiB of routed weights. Moving just one expert projection back to CUDA did not improve same-seed prefill (1211 → 1213 tok/s) and reduced decode (98.7 → 89.1); that placement was dropped.

With the SM86 indexer patch and batch 512, the 16K prefill median rose from **2361 to 2497 tok/s** across three matched prompts; all 384 generated IDs and 12 prompt logit rows matched bit-for-bit.

On one retrieval prompt per context (FP16, batch 512), the patch improved both whole-input throughput and the tail. Window percentiles use full, nonoverlapping groups of 4,096 tokens. The last-quarter calculation includes the final batch. Weight placement was identical within each pair.

| Context | Host weights (MiB) | Whole prompt (tok/s) | Window median (tok/s) | Window p10 (tok/s) | Last quarter (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 257 | 2087 → 2263 | 2069 → 2272 | 1864 → 2034 | 1740 → 1960 |
| 64K | 560 | 1273 → 1408 | 1325 → 1481 | 1045 → 1184 | 1006 → 1153 |

Both pairs recovered all three codes with bit-identical outputs and final prompt logits. With the patch, the last quarter still ran at 67% of first-quarter throughput at 32K and 66% at 64K.

The short FP16 parity checkpoints (256 and 2,304 tokens) matched bit-for-bit when all experts used CUDA. The 16K–64K runs did not produce identical complete greedy continuations across engines. On the separate Russian retrieval fixture, Strata recovered all three codes at 128K, 256K, and 512K:

| Context | Prompt tokens | Prefill time | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128K | 130,560 | 173 s | 754 | 75.6 | 22.29 |
| 256K | 261,632 | 677 s | 386 | 53.3 | 22.54 |
| 512K | 523,776 | 2500 s | 209.5 | 36.4 | — |

The 512K run used Strata `404dd3d`, Mixed20, FP16 cache, 256-token microbatches, 1 GiB target headroom and 64 generated tokens. It offloaded 5,949 MiB of weights to RAM. No whole-device VRAM peak was recorded.

Bundled MTP-3 in llama.cpp raised 4K retrieval decode from 103.6 to 162.3 tok/s with all 128 IDs identical. At 16K it delivered 116.4 decode and 1599 prefill tok/s (medians), with one of three complete continuations identical to non-speculative llama.cpp.

Native MTP-3 on the same 4K retrieval prompt measured 2455 prefill and 147.6 decode tok/s against 2574 and 100.2 with MTP off. Both returned the same answer (including the first EOS); 69 of 128 forced output IDs matched before the first divergence.

On the same 4K retrieval fixture, BF16 DFlash2 measured **1617 prefill / 170.0 decode tok/s** versus **2627 / 101.2** without a draft. Both returned all three codes. With the draft, 560 MiB of target weights moved to the CPU. On the first archived 16K prompt, BF16 DFlash2 measured **1388 / 63.5** and accepted 74 of 349 proposed tokens.

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

