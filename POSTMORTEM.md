# Post-Mortem: `dynamic-engram-engine` — Methodology, Benchmarks, Refuted Hypotheses, and Lessons for Others

- **Report Date:** 2026-12-21
- **Code Baseline Commit:** `db8f1d7` (`main`); tiered cache v2 retirement verdict: `X3 · RETIRE` ([CLOSING.md](CLOSING.md))
- **Reference Hardware:** GMKtec NucBox G3 — Intel(R) N100 (4C/4T Gracemont, AVX2 + FMA3 + F16C + hardware `AVX-VNNI`, 6W TDP, 1× DDR4-3200 16 GB RAM, 6 MB L3, Intel UHD Xe-LP iGPU, NVMe SSD)
- **Target Model:** `Qwen4-35B-A3B` (`UD-Q4_K_M`, 57B total with 20.5B static Engram table on NVMe; 40 layers: 30× Gated DeltaNet FP16 + 10× QSA INT8 KV + 4-Branch Hyper-Connections + 256 MoE experts top-8)

---

## 1. Final Verdict

We are closing `dynamic-engram-engine` with two hard, empirically verified outcomes:

1. **Tiered Cache v2 (`A2-8L / HYBRID`) is retired (`X3 · RETIRE`, [CLOSING.md](CLOSING.md)):** it speeds up decoding ~3× over the legacy `--native` path (`11.4` vs `3.4 tok/s`), but fails the pre-committed Gate G1 quality bar (**`62.50%` top-1, `KL = 3.063`** vs `95% / 0.05`), and the loss grows with sequence depth (`85–97.5%` at positions `10–49` → `57–69%` beyond position `50`). The same failure mode applies to re-quantizing only the 220 `dense` tensors (`Q8_0 → Q5_K / Q4_0`, "Inverse-UD").
2. **The only path that delivers both a major speedup and Gate G1 PASS is native `AVX-VNNI` without weight compression (commit `db8f1d7`):** adding missing `vpdpbusd` kernels with **per-32 activation quantization (`BlockQ8_0`)** for `Q8_0`, `Q4_K`, `Q5_K`, and zero-allocation `IQ4_XS` while keeping the MoE router in exact FP32 sped up `--native` by **2.0–2.9×** (`replay 2.10 → 4.73 tok/s`, `gen 30 avg 2.12 → 4.29 tok/s`, **`BEST 5.81 tok/s`**, `prefill 41.1 → 14.0 s`, `dense 18.76 GB/s`) with **`97.50%` top-1 and `KL = 0.04837` (Gate G1 PASS on `en_tech`)**.

---

## 2. Repository Inventory (What Survives)

| Area | Files / Tools | Status & Real Value |
|---|---|---|
| **Native GGUF VNNI kernels (`db8f1d7`)** | [`src/kernel_gguf_qk.hpp`](src/kernel_gguf_qk.hpp), [`src/qwen4_moe_runtime.hpp`](src/qwen4_moe_runtime.hpp) | **ACTIVE, Gate G1 PASS (`en_tech`)**: `Q8_0`/`Q4_K`/`Q5_K`/`IQ4_XS` per-32 `BlockQ8_0` AVX-VNNI + exact FP32 MoE router. |
| **Fast BPE Tokenizer** | [`tools/tokenizer_bench.cpp`](tools/tokenizer_bench.cpp), `ctest -R tokenizer_ids` | **SURVIVES ([`RESULTS.md`](RESULTS.md) R-13)**: **6.1–7.3×** (cold) and **16.0–19.4×** (warm) faster on a 4 MiB corpus, **ID-for-ID identical**. |
| **Gate G1 Quality Harness** | [`tools/quality_eval.py`](tools/quality_eval.py), [`tools/gate_g1.sh`](tools/gate_g1.sh), [`tools/gate_attrib.sh`](tools/gate_attrib.sh), `--dump-logits-jsonl`, `--replay-tokens` | **SURVIVES (R-14)**: reproducible teacher-forcing protocol with 50-token windowing; lets you kill any lossy optimization in minutes. |
| **Model-Free Test Suite** | `dynamic_engram_kernel_numeric` (8/8), `dynamic_engram_smoke_test` (21/21), `tests/logit_dump.test.cpp`, `tokenizer_ids` | **SURVIVES (R-12)**: 100% PASS, verifying kernel numerics to `5–9 × 10⁻⁹` relative error and User-Engram / SAM / KV-splice invariants. |
| **Tiered Cache v2 (`A2-8L / HYBRID`)** | `--build-cache`, `--expert-fmt auto\|a2_8l` | **RETIRED (`X3 · RETIRE`)**: retained strictly as a research artefact to reproduce the negative result. |
| **User-Engram + QSA KV-Splice + 160B `.moe_fp`** | `.engram_delta`, `.qsa_kv`, `.moe_fp`, Surprise Gate | **SURVIVES (smoke 21/21)**: independent of cache v2, 100% offline on NVMe (`0 B RAM` for the 20.5B static Engram table). |

---

## 3. Full Benchmarks (Intel N100, GMKtec NucBox G3)

Historical figures come from the authoritative [RESULTS.md](RESULTS.md); close-out phase figures (2026-12-21) were measured directly on the same reference machine.

### 3.1. Hardware & System Baselines from the Repository ([RESULTS.md](RESULTS.md))

| Benchmark | Measured Result | Status | Notes / Context |
|---|---|---|---|
| **STREAM AVX2 read (512 MiB × 6)** | **`21.67 GB/s`** (`2T 21.51 / 3T 21.65 / 4T 20.92`); with background load `copy 12.18 / triad 10.15 GB/s` | `PENDING` (R-06) | Two conflicting sets (idle vs loaded); practical decoder range in this repo is `13.0–18.8 GB/s`. |
| **Thread scaling `-t1 → -t4`** | **`2.32×`** (`220.8 → 95.0 ms/t`; `5.17 → 12.02 GB/s`) | `PENDING` (R-03) | A single N100 core cannot saturate DDR4 — `--threads 4` is required. |
| **Background load sensitivity (browser vs idle)** | **`87.7 → 150–232 ms/t` (`1.7–2.7×` slower)** | `MEASURED` (R-04) | No headroom for a second workload on 4C/16 GB; idle runs have only **1.7%** spread. |
| **Thermals / throttling (fan max, idle)** | **`thermal_throttle` delta = `0`**, `48 → 66 °C`, clock `2781 MHz` (`-t4`) vs `2964 MHz` (`-t1`) | `MEASURED` (R-05) | Earlier claim of >72 °C throttling was **WITHDRAWN** — slow runs were caused by background load. |
| **BPE Tokenizer (4 MiB, 2.07M tok)** | **`6.1–7.3×`** cold (`183–223 ms`), **`16.0–19.4×`** warm (`70–85 ms`) vs `1.26–1.57 s` | `MEASURED` (R-13) | 100% identical token IDs (`identical=yes`). |
| **`lm_head` 1-bit FWHT sieve (`4096 → 1024`)** | **`-19.7% ms/t`** (`4.962 → 3.986 ms/t`), `160/160` Top-1 | `MEASURED` (R-08) | Enabled by default; FR-Spec draft sieve `~18.3 MiB` (70k → Top-256). |
| **`ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`)** | **`-10.00 MiB RAM`**, **`-40.3% ms/t`** (`2.621 → 1.564 ms/t`) | `MEASURED` (R-09) | `21.25 → 11.25 MiB`, 0 loops, `3/3` factual recall. |

---

### 3.2. Cold-DRAM Microkernel Benchmarks on N100 (`Q4_K`, `38–57 MB > 6 MB L3`, `threads=4`)

A standalone cold-DRAM benchmark (`-O3 -march=gracemont -fopenmp`, `128× vpdpbusd`, `0× vpmulld`, `80× vpmaddwd`) exposed both why legacy `--native` was slow and where the compute wall hits for `B > 1`:

| Matrix Shape (`M×K`, size) | RAW Read (DRAM) | Legacy `B=1` FP32 | **`B=1` VNNI (`vpdpbusd`)** | `B=2` VNNI | `B=3` VNNI | `B=4` VNNI | `B=6` VNNI |
|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_qkv_gate` (`12288×2048`, 14.16 MB) | `12.06 GB/s` (`1.174 ms`) | `7.25 GB/s` (`1.952 ms`) | **`17.76 GB/s` (`0.797 ms`, 2.45×)** | `1.45×` (`1.155 ms`) | `1.89×` (`1.509 ms`) | `2.33×` (`1.857 ms`) | `3.18×` (`2.538 ms`) |
| `ssm_out / attn_o` (`2048×4096`, 4.72 MB) | `16.30 GB/s` (`0.290 ms`) | `4.54 GB/s` (`1.039 ms`) | **`16.91 GB/s` (`0.279 ms`, 3.72×)** | `2.18×` (`0.607 ms`) | `3.68×` (`1.026 ms`) | `4.33×` (`1.209 ms`) | `6.26×` (`1.747 ms`) |
| `moe_expert_gu` (`512×2048`, 0.59 MB) | `20.16 GB/s` (`0.029 ms`) | `5.50 GB/s` (`0.107 ms`) | **`14.47 GB/s` (`0.041 ms`, 2.63×)** | `1.94×` (`0.079 ms`) | `4.87×` (`0.198 ms`) | `3.29×` (`0.134 ms`) | `6.75×` (`0.275 ms`) |

**Takeaway:** On Gracemont (N100), **`B = 1` VNNI already saturates `14.5–17.8 GB/s`** (the practical single-channel DDR4 ceiling). Starting at **`B = 2`**, the kernel becomes compute-bound (`+0.35 ms` per additional token on `attn_qkv_gate`, so `B = 4` costs `2.33×` of `B = 1`, not `1.00×` as assumed by DRAM-only models).

---

### 3.3. Actual Byte Breakdown of `Qwen4-35B-A3B-UD-Q4_K_M` (from GGUF Header)

Inspecting the binary header of `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (19.11 GiB) revealed the true tensor types and per-token traffic (`blk.0..39`):

| Tensor Group | Count / Active Params | Actual GGUF Types | Real MB/token | Traffic Share |
|---|---:|---|---:|---:|
| **`dense`** (`attn_qkv_gate`, `ssm_out`, `attn_q/k/v/o`, `shexp`) | `220` / `1405.1 M` | **100% `Q8_0`** (0 `Q4_K`!) | **`1492.9 MB`** | **63.4%** |
| **`hc`** (4-Branch Hyper-Connections) | `162` / `342.4 M` | `Q8_0` in GGUF (`363.8 MB`) → **`Q4_0 VNNI` in CLI** | **`192.6 MB`** | **8.2%** |
| **`moe`** (8/256 active routed experts) | `120` / `1006.6 M` | `Q4_K` (48), **`Q5_K` (51)**, **`IQ4_XS` (16)**, `Q6_K` (8) | **`631.2 MB`** | **26.8%** |
| **`lm_head`** (1-bit FWHT sieve + Top-1024 exact) | — | `Q6_K` / `Q8_0` | **`38.6 MB`** | **1.6%** |
| **TOTAL (active `--native` traffic/token)** | **`2754 M`** | mixed `Q8_0/Q5_K/Q4_K/IQ4_XS/Q4_0` | **`~2355 MB/tok`** | **100%** |

---

### 3.4. End-to-End Comparison: Speed & Gate G1 on Intel N100 (`threads=4`, `--no-mtp --no-suffix`)

| Engine Variant | `dense` / `hc` / `moe` / `lm` (ms/tok) | `gen 30` (`avg` / `BEST`) | `prefill` | `200 tok` replay | Gate G1 `en_tech` (`top-1` / `KL` / `ppl`) | Gate G1 `pl_eng` (`top-1` / `KL`) | Gate G1 `code` (`top-1` / `KL`) | Gate G1 Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Cache v2 `HYBRID`** (`R-01, R-11`, idle, `1142 MB/tok`) | `39.6 / 13.9 / 32.0 / 3.3` | **`11.4` / `~12.5 tok/s`** | ~8× | `10.1–10.8 tok/s` | `62.5%` / `2.486` | `66.0%` / `3.063` | `76.0%` / `0.667` | **FAIL (`X3 · RETIRE`)** |
| **Cache v2 `A2-8L`** (`R-11`, idle) | — | `~10.1 tok/s` | ~8× | — | `65.5%` / `1.593` | `69.5%` / `2.959` | `76.5%` / `0.540` | **FAIL (`X3 · RETIRE`)** |
| **Legacy `--native` FP32** (before `db8f1d7`) | `112.4 / 54.4 / 297.4 / 4.8` | `2.12` / `4.20 tok/s` | `41.1 s` (`1.1 tok/s`) | `2.10 tok/s` (`95.4 s`) | `100%` / `0.000` (ref) | `100%` / `0.000` (ref) | `100%` / `0.000` (ref) | **Reference** |
| **New `--native` VNNI (`db8f1d7`, per-32 `Q8_0` + FP32 router)** | **`79.6 / 22.2 / 126.4 / 3.9`** (`dense 18.76 GB/s`) | **`4.29` / `5.81 tok/s`** | **`14.0 s` (`3.2 tok/s`)** | **`4.73 tok/s` (`42.2 s`)** | **`97.5%` / `0.0484` / `1.034`** | *(not re-run)* | *(not re-run)* | **PASS (`en_tech`)** |
| **Experiment `--dense-q5k`** (`dense -502.5 MiB`, reverted) | `71.1 / 23.4 / 116.0 / 3.7` | `4.64` / `6.53 tok/s` | `14.1 s` (`3.2 tok/s`) | `3.45–3.69 tok/s` | `93.0%` / `0.1054` / `1.104` | `87.0%` / `0.3602` | `91.0%` / `0.0430` | **FAIL (3/3)** |
| **Experiment `--dense-q4`** (`dense -670.0 MiB`, reverted) | `45.1 / 22.9 / 91.1 / 3.5` | `6.11` / **`8.27 tok/s`** | `13.3 s` (`3.4 tok/s`) | `5.98–6.43 tok/s` | `84.5%` / `0.2361` / `1.238` | `84.5%` / `0.4372` | `90.5%` / `0.1207` | **FAIL (3/3)** |

*(Memory in `--native`: `VmRSS = 11.0–11.5 GiB` on a 15 GiB box with `Swap = 2.0 / 2.0 GiB` — hence the gap between `avg 4.29` and `BEST 5.81 tok/s`, as cold experts in the 19.11 GiB GGUF trigger NVMe page faults. In cache v2: `VmRSS = 6.96–6.98 GiB`, `VmSwap = 0 MiB`.)*

---

## 4. Methodology & Complete Log of Refuted Hypotheses

| # | Hypothesis | Cheapest Kill-Test Used | Measured Result | Why It Failed |
|---|---|---|---|---|
| **H1** | **3-bit Tiered Cache (`A2-8L / HYBRID` + SmoothQuant `a=0.80` + FWHT-256)** | Gate G1 (`tools/gate_g1.sh`, 200 tok teacher-forcing × 3 domains) + attribution (`tools/gate_attrib.sh`, R-18/R-19). | `62.5–76.5% top-1`, `KL 0.54–3.06`; attribution recovers at most `+2.5 pp` (7.7% of the gap); error grows past pos 50. | Secondary weight quantization below 4 bits is amplified inside the 30 recurrent DeltaNet layers. |
| **H2** | **Thesis 4: Online Linear Basis Memoization** (low local intrinsic dimension of hidden states → skip reading `W`) | Dumped `mixed_x` and `dn_out/attn_out` across a 270-token `--native` session + Gram-Schmidt & SVD/RankMe in Python. | `0.0%` hit rate at $\epsilon = 0.05/0.10$ (9/10 tensors), basis fills to `r = 269/270`, residual `0.36–0.63` at `r = 64–128`, `RankMe = 172–217`, double-read penalty inflates DDR4 traffic to **`1.18×–1.35×`**. | Low local nonlinear dimension $\neq$ low global linear rank; the apparent `76%` rank-1 energy in QSA `attn_out` is a static mean direction (`||mean||/E[||x||] ≈ 0.87`), not low dynamic rank. |
| **H3** | **MoE Top-P Expert Pruning** (`--moe-top-p 0.95..0.80`) | Unlocked silent no-op in `NATIVE_GGUF` + sweep `0.95/4, 0.90/4, 0.85/4, 0.80/2` through Gate G1 (`en_tech`). | `0.95/4` (`k_eff = 7.98/8`): **`94.50%`, `KL = 0.0573`** (FAIL); `0.90/4`: `86.5% / KL 0.211`; `0.80/2`: `78.0% / KL 0.509`. | The tail of top-8 experts carries critical logit corrections; pruning even 0.02 experts/layer fails Gate G1. |
| **H4** | **Speculative `B = 3..4` (SAM / MTP / `Q4T`) as a DRAM-only path to `12–22 tok/s` on N100** | 1) Measured real `p_reuse` and causal SAM on `en_tech/code/pl_eng`.<br>2) Cold-DRAM benchmark of `Q4_K` VNNI `B=1..6` on N100.<br>3) Code audit of MTP & `MAX_SNAPS=7`. | 1) Real `p_reuse = 0.405–0.455`, but causal SAM only triggers on **3–10% of steps** (`1.01–1.12 tok/step`).<br>2) `B=4` VNNI on N100 costs **`2.33×`** of `B=1` (compute-bound from `B=2`).<br>3) `MAX_SNAPS=7` (`~210 MiB`) risks swapping on 15 GiB RAM. | DRAM-only models overestimate `B=4` scaling on Gracemont and SAM hit rates on fresh text. `Q4T` shard conversion is unnecessary on 1-channel N100 (native `Q8_0`/`Q4_K` VNNI already hits `17.8–18.8 GB/s`). |
| **H5** | **Inverse-UD: Re-quantizing 220 `dense` tensors (`Q8_0 → Q4_0` or `Q5_K`)** | On-the-fly conversion at native load (`--dense-q4`, `--dense-q5k`, leaving `moe`/router/norms untouched) + Gate G1 on 3 domains. | `Q4_0`: `BEST 8.27 tok/s`, but **`84.5–90.5% / KL 0.121–0.437`** (FAIL). `Q5_K`: `BEST 6.53 tok/s`, but **`87.0–93.0% / KL 0.043–0.360`** (FAIL, drift `0.011 → 0.855` on `pl_eng`). | The 30 recurrent DeltaNet layers require `Q8_0` (or at least `Q6_K`) on `dense` to pass Gate G1. |
| **H6** | **Per-256 `Q8_K` activation quantization for MoE VNNI** | Gate G1 (`en_tech`) comparing `Q4_K/Q5_K/IQ4_XS × Q8_K` vs `× BlockQ8_0` (per-32). | `Q8_K` (per-256): **`KL = 0.0555–0.0764`** (FAIL). Switching to **`BlockQ8_0` (per-32)**: **`KL = 0.04837`, `top-1 = 97.50%`** (**PASS**). | SwiGLU outliers (`SiLU(gate) * up`) in `ffn_down_exps` crush the remaining 255 elements when sharing a single scale across 256 values. |

---

## 5. Reproduction Commands

```bash
# 1. Build & run model-free tests (kernel_numeric 8/8 + smoke_test 21/21)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target dynamic_engram_cli dynamic_engram_kernel_numeric dynamic_engram_smoke_test
./build/dynamic_engram_kernel_numeric
./build/dynamic_engram_smoke_test

# 2. Tokenizer throughput benchmark (R-13)
cmake --build build -j4 --target dynamic_engram_tokenizer_bench
./build/dynamic_engram_tokenizer_bench 4.0

# 3. Gate G1 for --native (en_tech, 200-token teacher forcing vs FP32 reference)
MODEL="/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENGRAM="/path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
./build/dynamic_engram_cli "$MODEL" --engram "$ENGRAM" \
  --native --threads 4 --temp 0 --gen 200 --no-mtp --no-suffix --no-sysprompt-cache --ue-inject-chunks 0 \
  --prompt-file g1_work/prompt_en_tech.txt --replay-tokens g1_work/replay_en_tech.txt \
  --dump-logits-jsonl /tmp/vnni_en_tech.jsonl --dump-logits-topn 20
python3 tools/quality_eval.py --compare g1_work/native_en_tech.jsonl /tmp/vnni_en_tech.jsonl --by-window 50

# 4. Wall-clock --native profile (idle machine, no browser running in background!)
./build/dynamic_engram_cli "$MODEL" --engram "$ENGRAM" \
  --native --threads 4 --temp 0 --gen 30 --no-mtp --no-suffix --no-sysprompt-cache --ue-inject-chunks 0 \
  --prompt "Explain how Linux page cache works on NVMe SSDs."
```

---

## 6. Eight Practical Lessons for Other Teams (Low-TDP CPU + Hybrid MoE / DeltaNet)

1. **Always inspect actual tensor types in the GGUF header before building a cost model.** In dynamic quantizations (Unsloth `UD-Q4_K_M`), 100% of `dense` (63% of DDR4 traffic!) can be `Q8_0`, while MoE is a mix of `Q5_K`/`Q4_K`/`IQ4_XS`.
2. **Never judge quality on the first 20–50 tokens or on free-running generation.** In hybrid models with recurrent layers (DeltaNet / SSM), error compounds inside the recurrent state `S`. Always use **teacher forcing** over ≥200 tokens with 50-token windowing (`--by-window 50`).
3. **Do not compress `dense` in recurrent DeltaNet below `Q8_0`/`Q6_K` if you require `KL ≤ 0.05`.** Even 5.5-bit `Q5_K` fails Gate G1 on English/Polish text. If RAM is tight, quantize **only the routed MoE experts**, never `dense` or the router.
4. **For MoE SwiGLU VNNI kernels, quantize activations per 32 elements (`BlockQ8_0`), not per 256 (`Q8_K`).** A single SwiGLU outlier degrades 8 sub-blocks at once; per-32 quantization simultaneously passed Gate G1 (`KL 0.076 → 0.048`) and ran faster (vectorized `quantize_row_q8_0_fast`, zero `vpmulld`, zero inner-loop `hsum`).
5. **Keep the MoE router in exact FP32.** It costs `< 1 ms/tok` and eliminates borderline top-8 expert flips.
6. **Do not trust `objdump | grep -c vpdpbusd` — measure cold-DRAM `GB/s` on a buffer > 6× L3.** On Intel N100, a 10-second microbenchmark on a 50 MB matrix immediately separates compute-bound FP32 (`7 GB/s`) from DRAM-bound VNNI (`17–19 GB/s`) and reveals that `B = 2..4` already hits the Gracemont compute wall.
7. **Do not invent a custom file format (`Q4T` / custom cache) until you saturate DDR4 on standard GGUF.** Native `Q8_0` + `Q4_K/Q5_K/IQ4_XS` `vpdpbusd` already achieved **`18.76 GB/s`** (87% of STREAM) with zero shard conversion.
8. **Separate background contention and RAM capacity from kernel throughput.** On a 4-core / 16 GB machine, an open browser costs `1.7–2.7×` throughput (R-04), and a `19.11 GiB` GGUF in `15 GiB` RAM causes NVMe major page faults on cold experts (`avg 4.29` vs `BEST 5.81 tok/s`).
