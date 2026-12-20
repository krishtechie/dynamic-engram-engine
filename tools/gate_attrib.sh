#!/usr/bin/env bash
# PM ticket DEE-115: attribute the Gate G1 quality loss to a stage.
#
# Gate G1 measured the tiered A2 cache against the engine's own native path and failed it
# (top-1 62-77 %, KL 0.5-3.1). That number says *that* the cache path loses fidelity; it does not
# say *where*. This script re-uses the native dumps and replay scripts from a finished gate_g1 run
# and re-runs the cache with one component at a time pushed back towards exact arithmetic, so the
# loss can be attributed instead of guessed:
#
#   baseline        the cache exactly as shipped
#   nosieve         --sieve-k 250000   (disable the 1-bit lm_head candidate sieve)
#   q8hc            --exact-q8-hc      (Hyper-Connection gates in Q8_0 instead of Q4_0 VNNI)
#   nosieve_q8hc    both
#
# Usage: ./tools/gate_attrib.sh [--work DIR] [--cache hybrid|a2_8l] [--threads N] [--symmetric] [--print-only]
#
# Prerequisites: a completed ./tools/gate_g1.sh run in --work (it leaves native_<p>.jsonl and
# replay_<p>.txt), and the matching cache file. Nothing is rebuilt.
#
# --symmetric (recommended): a variant flag such as --sieve-k is a *runtime* flag, not a cache-format
# flag, so it changes the native path as well. Turning it off on the cache only therefore moves the
# cache away from a reference that is itself still approximated - a more exact cache can score *worse*
# against native without anything being wrong with the harness. With --symmetric the same token
# sequence is replayed on the native GGUF with the same variant flags, and each variant is scored
# against its own reference (native_<variant>_<prompt>.jsonl). The 'baseline' row of a symmetric run is
# also the protocol-v4 gap: prefill is forced to sequential B=1 on both sides, because --native sets
# use_batch_prefill = false unconditionally and the cache otherwise prefills at CPU B=4.
#
# --print-only: print every command without running it (a dry run; useful before burning an hour).

set -euo pipefail

WORK="g1_work"
WHICH="hybrid"
THREADS=3
SYMMETRIC=0
PRINT_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --work) WORK="$2"; shift 2 ;;
        --cache) WHICH="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --symmetric) SYMMETRIC=1; shift ;;
        --print-only) PRINT_ONLY=1; shift ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CLI="$ROOT/build/dynamic_engram_cli"
EVAL="$HERE/quality_eval.py"

case "$WHICH" in
    hybrid) CACHE="$WORK/cache_hybrid.n100cache" ;;
    a2_8l|safe) CACHE="$WORK/cache_a2_8l.n100cache"; WHICH="a2_8l" ;;
    *) echo "--cache must be hybrid or a2_8l" >&2; exit 1 ;;
esac

[[ -x "$CLI" ]] || { echo "missing $CLI - build first" >&2; exit 1; }
[[ -f "$CACHE" ]] || { echo "missing cache $CACHE (run gate_g1.sh first)" >&2; exit 1; }

MODEL="${MODEL:-}"
ENGRAM="${ENGRAM:-}"
if [[ -z "$MODEL" || -z "$ENGRAM" ]]; then
    echo "set MODEL and ENGRAM in the environment, e.g.:" >&2
    echo "  MODEL=~/modele/.../Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf ENGRAM=~/modele/.../engram.gguf ./tools/gate_attrib.sh" >&2
    exit 1
fi

PROMPTS=(en_tech pl_eng code)
VARIANTS=(baseline nosieve q8hc nosieve_q8hc)
variant_args() {
    case "$1" in
        baseline)     echo "" ;;
        nosieve)      echo "--sieve-k 250000" ;;
        q8hc)         echo "--exact-q8-hc" ;;
        nosieve_q8hc) echo "--sieve-k 250000 --exact-q8-hc" ;;
    esac
}

# --no-batch-prefill: --native forces sequential B=1 prefill, so the cache must too (see the header).
DETERMINISTIC=(--no-mtp --no-suffix --ue-inject-chunks 0 --no-sysprompt-cache --no-igpu --no-batch-prefill)
out_dir="$WORK/attrib_$WHICH"
mkdir -p "$out_dir"

if [[ $SYMMETRIC -eq 1 ]]; then
    echo "== attribution on the $WHICH cache (symmetric: native is replayed with the same flags) =="
else
    echo "== attribution on the $WHICH cache (asymmetric: reference is the native dumps already in $WORK) =="
    echo "   note: --sieve-k/--exact-q8-hc are runtime flags that also affect --native, so this mode moves"
    echo "         the cache away from a reference that is still approximated. Prefer --symmetric."
fi
for p in "${PROMPTS[@]}"; do
    replay="$WORK/replay_${p}.txt"
    [[ -f "$replay" ]] || { echo "missing $replay - run ./tools/gate_g1.sh first" >&2; exit 1; }
    for v in "${VARIANTS[@]}"; do
        out="$out_dir/${v}_${p}.jsonl"
        json="$out_dir/${v}_${p}.json"
        # shellcheck disable=SC2046
        extra=($(variant_args "$v"))
        if [[ $SYMMETRIC -eq 1 ]]; then
            ref="$out_dir/native_${v}_${p}.jsonl"
            echo "-- $v / $p (native reference + cache)"
            if [[ $PRINT_ONLY -eq 1 ]]; then
                echo "   $CLI $MODEL --engram $ENGRAM --native --prompt-file $WORK/prompt_${p}.txt --replay-tokens $replay --temp 0 --threads $THREADS --dump-logits-jsonl $ref --dump-logits-topn 20 ${DETERMINISTIC[*]} ${extra[*]}"
            else
                "$CLI" "$MODEL" --engram "$ENGRAM" --native --prompt-file "$WORK/prompt_${p}.txt" \
                    --replay-tokens "$replay" --temp 0 --threads "$THREADS" \
                    --dump-logits-jsonl "$ref" --dump-logits-topn 20 "${DETERMINISTIC[@]}" "${extra[@]}" \
                    > "$out_dir/native_${v}_${p}.run.log" 2>&1 \
                    || { echo "native run failed, see $out_dir/native_${v}_${p}.run.log" >&2; exit 1; }
                # --native with --replay-tokens is the one combination this script could not be tested
                # on without the 57B model: fail loudly here instead of scoring an empty reference.
                [[ -s "$ref" ]] || { echo "--native --replay-tokens produced no records: see $out_dir/native_${v}_${p}.run.log (replay/teacher forcing may not be supported on the native path)" >&2; exit 1; }
            fi
        else
            ref="$WORK/native_${p}.jsonl"
            [[ -f "$ref" ]] || { echo "missing $ref - run ./tools/gate_g1.sh first" >&2; exit 1; }
        fi
        if [[ $PRINT_ONLY -eq 1 ]]; then
            echo "   $CLI $MODEL --engram $ENGRAM --cache $CACHE --prompt-file $WORK/prompt_${p}.txt --replay-tokens $replay --temp 0 --threads $THREADS --dump-logits-jsonl $out --dump-logits-topn 20 ${DETERMINISTIC[*]} ${extra[*]}"
            continue
        fi
        "$CLI" "$MODEL" --engram "$ENGRAM" --cache "$CACHE" --prompt-file "$WORK/prompt_${p}.txt" \
            --replay-tokens "$replay" --temp 0 --threads "$THREADS" \
            --dump-logits-jsonl "$out" --dump-logits-topn 20 "${DETERMINISTIC[@]}" "${extra[@]}" \
            > "$out_dir/${v}_${p}.run.log" 2>&1 \
            || { echo "run failed, see $out_dir/${v}_${p}.run.log" >&2; exit 1; }
        n_ref=$(wc -l < "$ref"); n_out=$(wc -l < "$out")
        n_common=$(( n_ref < n_out ? n_ref : n_out ))
        python3 "$EVAL" --compare "$ref" "$out" --topn 20 --max-pos "$n_common" \
            --min-top1 0.95 --max-kl 0.05 --json-out "$json" > "$json.log" 2>&1 || true
    done
done

if [[ $PRINT_ONLY -eq 1 ]]; then
    echo
    echo "--print-only: nothing was run. Drop the flag to execute the commands above."
    exit 0
fi

python3 - "$out_dir" "${VARIANTS[@]}" <<'PY'
import json, os, sys

d = sys.argv[1]
variants = sys.argv[2:]
prompts = ["en_tech", "pl_eng", "code"]

print()
print(f"{'variant':<14} " + " ".join(f"{p:>9}" for p in prompts) + f"{'worst top1':>12} {'max KL':>9} {'ppl ratio':>10}")
for v in variants:
    top1s, kls, ppls = [], [], []
    for p in prompts:
        path = os.path.join(d, f"{v}_{p}.json")
        if not os.path.exists(path):
            top1s.append(None); continue
        m = json.load(open(path))
        top1s.append(100.0 * m["top1_agree"])
        kls.append(m["kl_topk"])
        if "ppl_ratio" in m:
            ppls.append(m["ppl_ratio"])
    cells = " ".join(f"{t:9.2f}" if t is not None else f"{'-':>9}" for t in top1s)
    ok = [t for t in top1s if t is not None]
    if not ok:
        print(f"{v:<14} {cells}")
        continue
    print(f"{v:<14} {cells}{min(ok):12.2f} {max(kls):9.5f} "
          f"{(max(ppls) if ppls else float('nan')):10.3f}")

print()
print("Reference: worst-case top-1 was 62.50 % (hybrid) / 65.50 % (a2_8l) against a 95 % bar (RESULTS.md R-11).")
print()
print("Reading it: the variant that recovers most of the gap is the dominant term. If 'nosieve'")
print("jumps, the 1-bit lm_head candidate screen is the culprit and the fix is a wider --sieve-k.")
print("If 'q8hc' jumps, the Q4_0 Hyper-Connection path is. If neither moves, the loss lives in the")
print("dense/expert A2 quantisation or the SmoothQuant scales, and the roadmap question is whether")
print("the cache format stays at all.")
PY
