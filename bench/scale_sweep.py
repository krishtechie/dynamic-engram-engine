#!/usr/bin/env python3
"""Sweep watkow + frakcja szeregowa (Amdahl) z realnego dekodu.

  python3 bench/scale_sweep.py --shard M.gguf --cache M.n100cache \
      --engram E.gguf_file --no-mtp --threads 1,2,3,4 --gen 48 \
      --bytes 1082 --roof 21.67 --no-suffix

Nieznane flagi sa przekazywane do CLI bez zmian (np. --no-suffix).
"""
import argparse, re, subprocess, sys

STAGE = re.compile(r"dense ([\d.]+) \+ hc ([\d.]+) \+ ple ([\d.]+) \+ moe ([\d.]+) "
                   r"\+ io ([\d.]+) \+ lm ([\d.]+) ms")
TOKS = re.compile(r"\[\s*([\d.]+) tok/s")
NAMES = ["dense", "hc", "ple", "moe", "io", "lm"]

ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True)
ap.add_argument("--engram", default="")
ap.add_argument("--cache", default="")
ap.add_argument("--hot-experts", type=int, default=152)
ap.add_argument("--gen", type=int, default=48)
ap.add_argument("--threads", default="1,2,3,4")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--bytes", type=float, default=0.0, help="MB czytane na token")
ap.add_argument("--roof", type=float, default=0.0, help="sufit pasma GB/s")
ap.add_argument("--bin", default="./build/dynamic_engram_cli")
ap.add_argument("--prompt", default="Wyjasnij w trzech zdaniach, czym jest prefetching sprzetowy.")
ap.add_argument("--no-mtp", action="store_true")
a, extra = ap.parse_known_args()
if not a.cache:
    print("UWAGA: bez --cache CLI rzuci 'Cannot open Qwen4 SSD cache' (tryb SSD_CACHE).",
          file=sys.stderr)

res = {}
for n in [int(x) for x in a.threads.split(",")]:
    argv = [a.bin, a.shard, "--threads", str(n), "--gen", str(a.gen),
            "--prompt", a.prompt, "--hot-experts", str(a.hot_experts)]
    if a.engram: argv += ["--engram", a.engram]
    if a.cache:  argv += ["--cache", a.cache]
    if a.no_mtp: argv.append("--no-mtp")
    argv += extra
    best = None
    rep_t = []
    for r in range(a.reps):
        p = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        out = p.stdout + p.stderr
        st, tk = STAGE.findall(out), TOKS.findall(out)
        if p.returncode or not st or not tk:
            print(f"  ! -t {n}: kod {p.returncode}", file=sys.stderr)
            for l in [x for x in (p.stderr or "").splitlines() if x.strip()][-3:]:
                print("    |", l, file=sys.stderr)
            print("    | argv: " + " ".join(argv[1:]), file=sys.stderr)
            sys.exit(1)
        d = dict(zip(NAMES, map(float, st[-1])))
        t = sum(d.values())
        rep_t.append(t)
        hot = [int(x) for x in re.findall(r"CPU\s+(\d+)\s*°C", out)]
        swp = [int(x) for x in re.findall(r"SWAP\s+(\d+)\s*MiB", out)]
        note = (f"   CPU {max(hot)}°C" if hot else "") + (f"   SWAP {max(swp)} MiB" if swp else "")
        print(f"      rep{r + 1}: {t:6.1f} ms/t{note}")
        if best is None or t < best[0]:
            best = (t, d, float(tk[-1]))
    res[n] = best
    gb = ""
    if a.bytes:
        r = a.bytes / best[0]
        gb = f"   {r:5.2f} GB/s" + (f" ({100 * r / a.roof:3.0f}% sufitu)" if a.roof else "")
    drift = ""
    if len(rep_t) > 1:
        drift = (f"   [repy: {min(rep_t):.1f}..{max(rep_t):.1f} ms/t, "
                 f"dryf {100 * (max(rep_t) / min(rep_t) - 1):+.0f}%]")
    print(f"  -t {n}: {1000 / best[0]:6.2f} tok/s  {best[0]:6.1f} ms/t{gb}{drift}")

ns = sorted(res)
t1, d1, _ = res[ns[0]]
tn, dn, _ = res[ns[-1]]
N = ns[-1]

if len(ns) < 2 or N < 2:
    print("\n(potrzebne co najmniej dwie rozne wartosci --threads, zeby policzyc Amdahla)")
    sys.exit(0)

def amdahl(x, y):
    s = x / y
    return max(0.0, min(1.0, (N / s - 1) / (N - 1))), s

print("\n" + "=" * 74)
print(f"{'etap':>6} | {'ms/t @t' + str(ns[0]):>11} | {'ms/t @t' + str(N):>11} | "
      f"{'speedup':>7} | f szereg.")
print("-" * 74)
for k in NAMES:
    f, s = amdahl(d1[k], dn[k])
    if d1[k] >= 0.5:
        print(f"{k:>6} | {d1[k]:11.1f} | {dn[k]:11.1f} | {s:6.2f}x | {100 * f:8.1f}%")
f_all, s_all = amdahl(t1, tn)
print("-" * 74)
print(f"{'RAZEM':>6} | {t1:11.1f} | {tn:11.1f} | {s_all:6.2f}x | {100 * f_all:8.1f}%")
print("=" * 74)
print(f"Dzis  : {tn:.1f} ms/t -> {1000 / tn:.1f} tok/s")
print(f"Ideal : {t1 / N:.1f} ms/t -> {1000 * N / t1:.1f} tok/s  (gdyby nie bylo kleju)")
print(f"Efektywnosc rownoleglosci: {100 * s_all / N:.0f}% ({s_all:.2f}x z {N} watkow)\n")

if a.bytes and a.roof:
    r = a.bytes / tn
    u = r / a.roof
    print(f"Pasmo przy -t{N}: {r:.2f} GB/s = {100 * u:.0f}% sufitu")
    if u >= 0.85:
        print("WERDYKT: pasmo = sciana. Fuzja faz nic nie da, tnij bajty (A2-4L).")
    elif u <= 0.60:
        print("WERDYKT: DRAM nie jest sciana -> realny klej szeregowy. FUZJA FAZ jest celem.")
    else:
        print("WERDYKT: 60-85% sufitu -> fuzja pomoze, ale laczyc z redukcja bajtow.")
else:
    print("(podaj --bytes i --roof, zeby odroznic klej od nasycenia pasma)")
