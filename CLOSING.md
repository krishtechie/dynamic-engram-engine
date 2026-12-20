# Closing the project honestly — a runbook

## Verdict (2026-12-20): X3 · RETIRE

Gate G1 failed and nothing rescued it. Measured against the engine's own native path, teacher-forced at
temp 0 over 200 positions:

- worst case **62.50 % top-1, KL 3.063** against a bar of 95 % / 0.05 fixed in advance (`RESULTS.md` R-11);
- the best attribution variant recovers **+2.50 points — 7.7 % of the gap** — and the two stages do not add
  (R-18), so neither the 1-bit `lm_head` sieve nor the Q4_0 Hyper-Connection path is the cause;
- the loss **grows with position**: 85–97.5 % at positions 10–49, 57–69 % beyond position 50, in all six
  configuration × prompt pairs (R-19). That is an amplifier in the shared state, not a uniformly wrong cache.

So: the tiered cache is a **speed-and-aperture experiment that does not preserve quality**. It stays as a
research artefact with its format code and tests; it leaves the default flow; no product claim leans on it.
What survives and is genuinely useful: the tokenizer fast path (6–19× on bulk ingest, ID-identical), the
measurement rig (logit dump, `gate_g1.sh`, `gate_attrib.sh`, `quality_eval.py`, 8 model-free tests), and this
negative result, which someone can reproduce in about an hour.

The phases below are kept as written — they are the reason the verdict is defensible, and the record of what
was and was not measured.

## 1. State of the evidence

| what | number | status |
|---|---|---|
| cache vs engine's own native path, teacher-forced, 200 positions | **worst 62.50 % top-1, KL 3.063** | MEASURED, gate failed (R-11) |
| what the cache buys | **≈3× decode, ≈8× prefill** (10.1–10.8 vs 3.3–3.6 tok/s) | MEASURED (R-15) |
| which stage costs the fidelity | unknown | **phase 0** |
| engine vs an independent implementation (`llama.cpp`) | unknown; the README's "~7.5 tok/s" has no `RESULTS.md` entry | **phase 0** |
| does the speed advantage over the best free alternative justify 24–38 points of fidelity? | **probably not** — see §1.1 | judgement, this file |

### 1.1 The comparison that decides the product question

The repo claims `llama.cpp` reaches ~7.5 tok/s here with the same Q4_K_M (`PRODUCT.md` §3), which would make
our headline 11.4 tok/s a **≈1.5× advantage, not 3×** — the 3× exists only against our own `--native`
(3.4 tok/s), which is itself slower than that claim. A third of the fidelity for half again the speed is not
a product; a 3× advantage over something we wrote badly is not a measurement of anything.

**But that claim has no `RESULTS.md` entry**, so by this project's own rule it is not a number — it is a
sentence. Phase 0 therefore ends one of two ways: the anchor is measured (§2.2, "measured" branch) and the
speed claim collapses; or it cannot be measured against this model, the sentence is withdrawn from `§3`, and
the closure says "no independent speed anchor exists" instead of implying one. Either way the project stops
quoting a comparison it cannot reproduce. Note what survives untouched: 13.0 GB/s of DRAM traffic per token
(`RESULTS.md` R-01: 1142 MB/token at 87.7 ms) is measured, and it is ~60 % of this machine's STREAM clean read
of 21.67 GB/s (`RESULTS.md`, memory entry) — near the practical ceiling for random access, not at the
theoretical one. That is the argument for aperture, and it needs no competitor.

## 2. Phase 0 — the measurements that must exist first

### 2.0 The asymmetry that R-11 did not control (5 min, do this first)

`--native` sets `use_batch_prefill = false` unconditionally (`tools/dynamic_engram_cli.cpp`, the
`if (native_mode)` block), so the reference prefills at **sequential B=1** — while the cache, with only
`--no-igpu`, prefills at **CPU B=4**. Batched prefill changes FP accumulation order. R-11 therefore compares
two weight packings *and* two prefill precisions in one number. The harness now passes `--no-batch-prefill`
so both sides run B=1, and the existing native dumps stay valid (they were already B=1) — only the cache
replays need re-running:

```bash
./tools/gate_g1.sh "$MODEL" "$ENGRAM" --work ./g1_work --threads 4 --reuse-native
```

That is minutes, not an hour, and it produces the protocol-v4 baseline. **If the gap collapses here, nothing
below is needed** — the "quality loss" was a harness asymmetry. Record the result either way as R-16.

### 2.1 Attribution — **done for hybrid, provisional** (see R-18); **remainder optional**

The verdict does not depend on the unfinished parts: for X3 to become X1 the symmetric re-run would have to
recover ≥ 60 % of the gap after recovering 7.7 % with the same flags. Run the block below if you want the
authoritative table for the record, not because the decision is still open.

```bash
export MODEL=~/modele/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export ENGRAM=~/modele/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
./tools/gate_attrib.sh --work ./g1_work --cache hybrid --threads 4 --symmetric --print-only   # inspect first
./tools/gate_attrib.sh --work ./g1_work --cache hybrid --threads 4 --symmetric
./tools/gate_attrib.sh --work ./g1_work --cache a2_8l  --threads 4 --symmetric
```

`--symmetric` matters. `--sieve-k` and `--exact-q8-hc` are *runtime* flags: they change the native path
too, and in the R-11 runs native printed the same `4-Branch HC: Q4_0 VNNI` and `lm_head: Full-Rank 1-Bit
FWHT-256 Sieve` banners as the caches. Turning them off in the cache only would move the cache away from a
reference that is itself still approximated — a *more* exact cache could then score *worse*, which is an
artefact of the design, not a harness failure. In symmetric mode the same token sequence is replayed on the
native GGUF with the same flags, so each variant is scored against its own reference. Cost: the native
replay adds ~1.5 min per prompt per variant (native is 3.4 tok/s), i.e. ~20 min for the four variants.

Record the table as **R-18**, symmetric mode, whatever it shows.

### 2.2 The independent anchor (R-17) — optional, expected "N/A"

Every number in R-11 is relative to our own `--native` path. A reviewer is entitled to ask whether the 30
points belong to the cache or to the engine. Three facts decide whether that question can be answered at all,
and they must be checked **before** anything is built:

1. **The Engram is a separate 20.5B N-gram file** (`--engram ...Qwen4-35B-A3B-engram-Q8_0.gguf_file`).
   `llama.cpp` has no equivalent loader. A `llama-cli -m core.gguf` run is a *different model*, not a
   reference for ours.
2. **Teacher forcing.** `llama-cli -n 200 --temp 0` generates freely; comparing it with `native_*.jsonl`
   repeats the R-14 error exactly and yields KL ≈ 25 of nothing. The token sequence must be forced into
   `llama.cpp` (round-tripped prompt, verified id-for-id) or the comparison is void.
3. **Schema.** `quality_eval.py` reads `{"pos","next_id","topk":[[id,logit],…]}`; `llama.cpp` writes its own
   logit format. A converter is part of the work, not an afterthought.

So R-17 has two honest outcomes and no third:

- **Measured** — only if a preflight (10 min) shows the local build loads this model *with* the Engram, can
  be forced onto a fixed token sequence, and matches the prompt template / BOS / system-prompt prefix of
  `dynamic_engram_cli` (the CLI appends a system-prompt state block; `--no-sysprompt-cache` was needed to
  make runs comparable). Then write the converter, verify ids, measure one prompt.
- **N/A — tooling mismatch**, with the three reasons above written down. This is a legitimate entry; a
  fabricated reference is not.

In the N/A case the ~7.5 tok/s `llama.cpp` figure in `PRODUCT.md` §3 loses its status: it is neither measured
in this repository nor reproducible here, so it is **withdrawn** and the §1.1 comparison becomes "we have no
independent speed anchor", not "our advantage is 1.5×". The internal comparison stands: the cache is 3× the
native path, and the native path is the slow one.

## 3. Phase 1 — the decision rule, fixed now

Two baselines, because the two layouts are not one number:

| layout | worst top-1 (R-11) | gap to the 95 % bar | gap to perfect agreement with native |
|---|---|---|---|
| hybrid (2.40 bpw, 34 layers) | 62.50 % | **G0 = 32.5 points** | 37.5 points |
| a2_8l (3.06 bpw, 40 layers) | 65.50 % | **G0 = 29.5 points** | 34.5 points |

(As measured, the layouts span 62.50–76.50 % top-1 against native, i.e. 23.5–37.5 points *from perfect
agreement*; the 95 % bar is a separate, stricter line. Both are quoted, neither is called "the gap".)

**ΔR** = top-1 recovered by the best single variant, on the worst prompt, against that layout's own G0.

| outcome | condition | action |
|---|---|---|
| **X1 · FIX** | ΔR ≥ 60 % of G0 (hybrid ≥ **82.0 %**, a2_8l ≥ **83.2 %**) **and** KL ≤ 0.05 | one focused sprint on that single stage, one re-run of `gate_g1.sh`, then this table applies again **once** |
| **X2 · PARK** | 20 % ≤ ΔR < 60 % (hybrid 69.0–82.0 %, a2_8l 71.4–83.2 %) | no sprint; the cache stays behind its flag with the measured cost documented |
| **X3 · RETIRE** | ΔR < 20 % for every variant *and* again for the combination | the cache leaves the default flow; the format code and its tests stay as the negative result; `PRODUCT.md` §3 is rewritten around what fits in 16 GB instead of how fast it is |

Both criteria, not just top-1: a variant can pass the top-1 bar and still carry a bad KL, and Gate G1 was
always a two-number rule (≥ 95 % **and** ≤ 0.05). Applying only the first number now would be a post-hoc
loosening.

Reading the rows:

- If the **combination** recovers far more than either variant, the losses are additive — X2 applies to the
  set, and the write-up says so rather than quoting the flattering single number.
- If a variant scores **worse than baseline**, that is *not* automatically a broken harness. In symmetric
  mode it is a real finding (that stage is not the problem in the direction we assumed); in asymmetric mode
  it is the design artefact 2.1 warns about. Only non-monotonicity *within* symmetric mode with identical
  seeds and a quiet machine means the harness is untrustworthy — then stop and re-run before using any of it.
- If **nothing** moves and the B=1 re-measurement (2.0) also left the gap intact, suspect the shared runtime
  before the weight packing: the INT8 KV cache and the FP16 DeltaNet state are in both paths, and 200
  positions of KV quantisation is exactly the regime where they bite. Add one variant with `--dn-state fp32`
  and, if it exists in this build, a KV-fp16 run, before concluding "the A2 packing is the problem".

## 4. Phase 2 — what gets written, per outcome

Every outcome ends with the same three artefacts, differing only in verdict:

1. **`RESULTS.md`** — R-16 (verdict of record, one paragraph, the table, the rule from §3 quoted);
   R-17 (anchor); R-18 (attribution). R-11's status line changes from "FAILED / NARROW" to "FAILED / closed
   by R-16".
2. **`CLOSING.md`** — this file gains a verdict section at the top (≤ 15 lines, written for someone who will
   never read `RESULTS.md`): what was built, what it does, what it costs, what is withdrawn, what survives.
3. **`README.md`** — a two-line status banner directly under the title, since every other section is now
   historical: *"Status 2026-12-20: quality gate failed (R-11), closed with verdict X in CLOSING.md. The
   tokenizer fast path and the test/harness suite are the parts that survive."*

Additionally, §3 of `PRODUCT.md` must lose or source the `llama.cpp` comparison (probably: withdraw it, see 2.2), and §4.5/§3 of the same file
must stop saying "we do not know what we lose" — we do know.

## 5. Phase 3 — the ticket ledger

Nothing may stay "open, blocking" after the closure. Three buckets only:

**Closed by this work:** DEE-101, 101b, 102, 103, 104, 108, 113, 114.

**Withdrawn, with the reason stated in `PRODUCT.md`:**

- **DEE-105** (MoE threading, 32 → 18 ms) — withdrawn *for the N100 target*: the decode path is already at
  13.0 GB/s of DRAM traffic, i.e. at the bandwidth wall, so a faster GEMV changes prefill latency only.
  Reopens if the target hardware has real bandwidth (≥ 50 GB/s).
- **DEE-109** (roof re-measurement on a non-L3-resident matrix) — withdrawn: it existed to size a speed
  claim the project is no longer making.
- **DEE-106 / DEE-107** (cache checksums, `mlock` and a memory budget) — withdrawn from the roadmap; they are
  hardening for a format that X3 retires and X2 stops developing. Carried as a single line in "Reopen if",
  below.

**Carried forward as a separate effort (with reopen conditions):**

- The tokenizer fast path (DEE-113) — independent of the cache, quality-neutral, 6–19×, tested. It can be
  merged on its own and used by anything that talks to a GGUF tokenizer.
- The measurement rig — `quality_eval.py`, `gate_g1.sh`, `gate_attrib.sh`, the JSONL dump, the numeric kernel
  tests. This is the reusable part: anyone doing quantisation work on this engine starts here.
- **Reopen the cache work only if** one of these becomes true: (a) target hardware reaches ≥ 50 GB/s of
  bandwidth, so the compute side stops being irrelevant; (b) the format is rebuilt without the 1-bit
  `lm_head` sieve *and* without the dense A2 packing of layers 0–3 (X3 says both are implicated before a
  rewrite is justified); (c) a spec-level fix for the SmoothQuant scales lands upstream.

## 6. Phase 4 — archive mechanics

1. Final package: patches from `e4620d4`, an `APPLY.md` that leads with the verdict rather than the features,
   the tree archive, `SHA256SUMS`, one zip — and the build re-verified from a clean clone (`git am` all
   patches, `cmake`, `ctest` 8/8). A closure package that does not build is not a closure.
2. `git tag -a narrow-2026-12 -m "Gate G1 failed; verdict in CLOSING.md"` on the final commit, and leave the
   branch as-is (do not force-push history away — the failed runs are part of the result).
3. A `REPRODUCE.md` (or a section in `CLOSING.md`) with three commands and the expected output: build the
   cache, run `gate_g1.sh`, read the same 62–77 % / KL 0.5–3.1. Someone must be able to confirm the negative
   result without reading 400 lines of justification.
4. `RESULTS.md` keeps its withdrawn entries (R-14, the free-running protocol) visible at the top of its
   history rather than deleted: a failed protocol that is documented is worth more than one that is erased.

## 7. What is explicitly *not* part of closing

- Any further throughput work on this hardware. There is nothing to win: the engine is at the memory wall and
  the only remaining lever is fewer bytes per token, which is exactly the fidelity that failed.
- A new model, a new cache format, a server, batching, tool-calling.
- Rewriting history so the failed runs disappear. The value of this repository after closure is that the
  negative result is legible, reproducible and honest.

## 8. The one-sentence criterion

> The project is closed when someone who has never met the author can read the verdict in fifteen lines,
> reproduce the failure in an hour, and find every earlier claim either measured or explicitly withdrawn —
> and when the parts that survive (tokenizer, harness, tests) can be used without believing any of the rest.
