#!/usr/bin/env python3
"""
scale_sweep.py -- sweep watkow i ekstrakcja frakcji szeregowej (Amdahl) z realnego dekodu.

Po co: jedyny pomiar, ktory rozstrzyga, czy warto przepisywac petle warstwy.
Nie wymaga profila, nie wymaga zmian w kodzie. Wystarczy model na dysku.

Metoda: ten sam prompt, ta sama dlugosc generacji, --threads 1..N. Z czasow
T(1), T(N) liczymy frakcje szeregowa f = (N/S - 1)/(N - 1), gdzie S = T(1)/T(N).
To samo per etap (dense/moe/hc/...), bo etapy skalowania sie roznia i to one
wskazuja, gdzie lezy "klej" miedzy regionami OpenMP.

Interpretacja f (dla N=4):
  f > 0.30   -> petla warstwy jest w ~1/3 szeregowa. Fuzja faz = najwiekszy zysk.
  0.15..0.30 -> fuzja oplacalna, ale redukcja bajtow (A2-4L) jest konkurencyjna.
  f < 0.15   -> przyblizasz sie do sufitu pamieci; fuzja nic nie da, ciac bajty.

Uzycie:
  python3 scale_sweep.py \\
      --shard ~/modele/Qwen4-35B-A3B/Qwen4-core-00001-of-00002.gguf \\
      --engram ~/modele/Qwen4-35B-A3B/engram-Q8_0.gguf \\
      --gen 48 --threads 1,2,3,4

  # bez spekulacji (czysty koszt tokena, bez SAM/MTP):
  python3 scale_sweep.py ... --no-mtp --extra "--no-suffix"
"""
import argparse
import re
import statistics
import subprocess
import sys

STAGE_RE = re.compile(
    r"dense ([\d.]+) \+ hc ([\d.]+) \+ ple ([\d.]+) \+ moe ([\d.]+) \+ io ([\d.]+) \+ lm ([\d.]+) ms/t")
TOKS_RE = re.compile(r"\[\s*([\d.]+) tok/s")  # poczatek linii statusu; "tok/s" z prefillu ma inne otoczenie
STAGES = ["dense", "hc", "ple", "moe", "io", "lm"]


def run_once(argv, timeout):
    """Zwraca (tok_s, {etap: ms/t}) z ostatniej linii statusu albo None."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print("  ! timeout", file=sys.stderr)
        return None
    out = p.stdout + p.stderr
    stages = STAGE_RE.findall(out)
    toks = TOKS_RE.findall(out)
    if not stages or not toks:
        return None
    last = stages[-1]
    return float(toks[-1]), {k: float(v) for k, v in zip(STAGES, last)}


def amdahl_serial(t1, tn, n):
    """Frakcja szeregowa z dwoch czasow. Zwraca (f, speedup)."""
    if tn <= 0:
        return float("nan"), float("nan")
    s = t1 / tn
    if n <= 1:
        return float("nan"), s
    f = (n / s - 1.0) / (n - 1.0)
    return max(0.0, min(1.0, f)), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, help="sciezka do GGUF (shard 1)")
    ap.add_argument("--engram", default="", help="sciezka do engram Q8_0 (opcjonalnie)")
    ap.add_argument("--prompt", default="Wyjasnij w trzech zdaniach, czym jest prefetching sprzetowy.")
    ap.add_argument("--gen", type=int, default=48, help="tokenow do wygenerowania")
    ap.add_argument("--threads", default="1,2,3,4", help="lista watkow, np. 1,2,3,4")
    ap.add_argument("--bin", default="./build/dynamic_engram_cli")
    ap.add_argument("--reps", type=int, default=2, help="powtorzenia, bierzemy najlepszy czas")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--extra", default="", help="dodatkowe flagi CLI w cudzyslowie")
    ap.add_argument("--bytes", type=float, default=0.0,
                    help="MB czytane na token (z tabeli bajtow; dla N100 ~1082). 0 = pomin analize pasma")
    ap.add_argument("--roof", type=float, default=0.0,
                    help="sufit pasma GB/s (STREAM/triad na danej maszynie; N100 ~21.7)")
    args = ap.parse_args()

    thread_list = [int(x) for x in args.threads.split(",") if x.strip()]
    results = {}

    for n in thread_list:
        argv = [args.bin, args.shard]
        if args.engram:
            argv += ["--engram", args.engram]
        argv += ["--threads", str(n), "--gen", str(args.gen), "--prompt", args.prompt]
        if args.no_mtp:
            argv.append("--no-mtp")
        if args.extra:
            argv += args.extra.split()
        best = None
        for r in range(args.reps):
            got = run_once(argv, args.timeout)
            if got is None:
                print(f"  ! brak linii statusu dla -t {n} (proba {r + 1})", file=sys.stderr)
                continue
            tok_s, stages = got
            total = sum(stages.values())
            # "najlepszy" = najkrotszy czas na token = najwieksze tok/s
            if best is None or tok_s > best[0]:
                best = (tok_s, stages, total)
        if best is None:
            print(f"BLAD: nie udalo sie zmierzyc -t {n}", file=sys.stderr)
            return 1
        results[n] = best
        extra = ""
        if args.bytes > 0:
            gbs = args.bytes / best[2]          # MB/token / ms/token == GB/s
            extra = f"   {gbs:5.2f} GB/s"
            if args.roof > 0:
                extra += f" ({100.0 * gbs / args.roof:3.0f}% sufitu)"
        print(f"  -t {n}: {best[0]:6.2f} tok/s   suma etapow {best[2]:6.1f} ms/t{extra}")

    n_max = max(thread_list)
    base_tok, base_st, base_total = results[thread_list[0]]
    top_tok, top_st, top_total = results[n_max]

    print()
    print("=" * 78)
    print(f"{'etap':>6} | {'ms/t @t' + str(thread_list[0]):>10} | {'ms/t @t' + str(n_max):>10} "
          f"| {'speedup':>7} | {'f (szereg.)':>11} | ocena")
    print("-" * 78)
    verdict_rows = []
    for st in STAGES:
        t1, tn = base_st[st], top_st[st]
        f, s = amdahl_serial(t1, tn, n_max)
        if t1 < 0.5:
            note = "(pomijalny)"
        elif s < 1.05:
            note = "NIE SKALUJE"
        elif f > 0.30:
            note = "duzo kleju"
        elif f > 0.15:
            note = "klej umiarkowany"
        else:
            note = "skaluje ok"
        verdict_rows.append((st, t1, tn, s, f, note))
        print(f"{st:>6} | {t1:10.1f} | {tn:10.1f} | {s:6.2f}x | {f * 100:10.1f}% | {note}")

    tall, sall = amdahl_serial(base_total, top_total, n_max)
    print("-" * 78)
    print(f"{'RAZEM':>6} | {base_total:10.1f} | {top_total:10.1f} | {sall:6.2f}x | "
          f"{tall * 100:10.1f}% |")
    print("=" * 78)

    ideal = base_total / n_max
    zapas = top_total - ideal
    print(f"\nDzis ({n_max} watki):        {top_total:6.1f} ms/t -> {1000.0 / top_total:5.1f} tok/s")
    print(f"Ideal, zero kleju:     {ideal:6.1f} ms/t -> {1000.0 / ideal:5.1f} tok/s"
          f"   (zapas {zapas:.1f} ms/t = {100.0 * zapas / top_total:.0f}% czasu)")
    eff = (sall / n_max) * 100.0
    print(f"Efektywnosc rownoleglosci: {eff:.0f}% ({sall:.2f}x z {n_max} watkow)")
    print("Uwaga: /stats drukuje %.1f, wiec etapy < 5 ms/t sa zaszumione +-4%. "
          "Decyduj na dense/moe/hc.")

    print()
    # Rozstrzygniecie: klej szeregowy czy nasycone pasmo? Amdahl myli oba zjawiska.
    bw_bound = False
    if args.bytes > 0 and args.roof > 0:
        gbs_top = args.bytes / top_total
        util = gbs_top / args.roof
        print(f"Pasmo przy -t{n_max}: {gbs_top:.2f} GB/s = {100.0 * util:.0f}% sufitu "
              f"({args.roof:.1f} GB/s).")
        if util >= 0.85:
            bw_bound = True
            print("  -> Etap jest NASYCONY PASMEM. Niska 'frakcja szeregowa' powyzej to nie klej,")
            print("     tylko wspolne pasmo: watki nie przyspieszaja, bo czekaja na DRAM.")
            print("     Fuzja faz NIC tu nie da. Jedyna dzwignia: mniej bajtow na token.")
        elif util <= 0.60:
            print("  -> Pasmo wykorzystane w <60%: watki NIE czekaja na DRAM. Niska efektywnosc")
            print("     to realny klej szeregowy / zaleznosci -> fuzja faz jest wlasciwym celem.")
        else:
            print("  -> Pasmo w 60-85%: oba efekty naraz. Fuzja pomoze, ale sufit jest blisko;")
            print("     laczyc z redukcja bajtow.")
        print()

    if bw_bound:
        print("WERDYKT: pasmo jest sciana -> tnij bajty (A2-4L dla dense), nie przepisuj petli.")
    elif tall > 0.30:
        print("WERDYKT: petla jest w >30% szeregowa -> FUZJA FAZ jest glownym dzwignia.")
        print("         Kod szeregowy miedzy regionami to cel; same bariery to mniejsza czesc.")
    elif tall > 0.15:
        print("WERDYKT: 15-30% szeregowo -> fuzja oplacalna, ale redukcja bajtow (A2-4L)")
        print("         jest konkurencyjna. Porownaj z tabela bajtow przed decyzja.")
    else:
        print("WERDYKT: <15% szeregowo -> jestes blisko sufitu pamieci. Fuzja nic nie da,")
        print("         tnij bajty na token (A2-4L dla dense) albo podnies efektywne pasmo.")
    hot = [r for r in verdict_rows if r[1] >= 5.0 and r[4] > 0.30]
    if hot and not bw_bound:
        print("         Najwiecej kleju: " + ", ".join(r[0] for r in hot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
