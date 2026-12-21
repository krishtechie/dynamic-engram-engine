# Post-Mortem: `dynamic-engram-engine` — Metodologia, Benchmarki, Obalone Hipotezy i Wskazówki dla Innych

**Data zamknięcia raportu:** 2026-12-21  
**Bazowy commit kodu:** `db8f1d7` (`pm-tokenizer-patch`); werdykt wycofania cache v2: `X3 · RETIRE` ([CLOSING.md](CLOSING.md))  
**Maszyna referencyjna:** GMKtec NucBox G3 — Intel(R) N100 (4C/4T Gracemont, AVX2 + FMA3 + F16C + sprzętowe `AVX-VNNI`, 6W TDP, 1× DDR4-3200 16 GB RAM, 6 MB L3, Intel UHD Xe-LP iGPU, NVMe SSD)  
**Model:** `Qwen4-35B-A3B` (`UD-Q4_K_M`, 57B łącznie z tablicą Engram 20.5B na NVMe; 40 warstw: 30× Gated DeltaNet FP16 + 10× QSA INT8 KV + 4-Branch Hyper-Connections + 256 ekspertów MoE top-8)

---

## 1. Werdykt końcowy

Projekt `dynamic-engram-engine` zamykamy z dwoma twardymi, w pełni zweryfikowanymi wynikami:

1. **Tiered Cache v2 (`A2-8L / HYBRID`) zostaje wycofany (`X3 · RETIRE`, [CLOSING.md](CLOSING.md)):** przyspiesza dekodowanie ~3× względem starego `--native` (`11.4` vs `3.4 tok/s`), ale łamie bramkę jakości Gate G1 (**`62.50% top-1`, `KL = 3.063`** wobec progu `95% / 0.05`), a błąd narasta z głębokością sekwencji (`85–97.5%` na poz. `10–49` → `57–69%` powyżej poz. `50`). To samo dotyczy późniejszej próby rekwantyzacji wyłącznie 220 tensorów `dense` (`Q8_0 → Q5_K / Q4_0`, tzw. Inverse-UD).
2. **Jedyna ścieżka, która jednocześnie przyspiesza i przechodzi Gate G1, to natywny `AVX-VNNI` bez kompresji wag (commit `db8f1d7`):** wpięcie brakujących kerneli `vpdpbusd` z kwantyzacją aktywacji **per 32 elementy (`BlockQ8_0`)** dla `Q8_0`, `Q4_K`, `Q5_K` i bezalokacyjnego `IQ4_XS` oraz zostawienie routera MoE w dokładnym FP32 przyspieszyło `--native` **2.0–2.9×** (`replay 2.10 → 4.73 tok/s`, `gen 30 avg 2.12 → 4.29 tok/s`, **`BEST 5.81 tok/s`**, `prefill 41.1 → 14.0 s`, `dense 18.76 GB/s`) przy **`97.50% top-1` i `KL = 0.04837` (Gate G1 PASS na `en_tech`)**.

---

## 2. Jak zbudowane jest obecne repozytorium (co przetrwało)

| Obszar repozytorium | Pliki / narzędzia | Status i realna wartość |
|---|---|---|
| **Natywne kernele GGUF (`db8f1d7`)** | [`src/kernel_gguf_qk.hpp`](src/kernel_gguf_qk.hpp), [`src/qwen4_moe_runtime.hpp`](src/qwen4_moe_runtime.hpp) | **AKTYWNE, Gate G1 PASS (`en_tech`)**: `Q8_0`/`Q4_K`/`Q5_K`/`IQ4_XS` per-32 `BlockQ8_0` AVX-VNNI + dokładny FP32 router MoE. |
| **Szybki tokenizer BPE** | [`tools/tokenizer_bench.cpp`](tools/tokenizer_bench.cpp), `ctest -R tokenizer_ids` | **PRZETRWAŁ ([`RESULTS.md`](RESULTS.md) R-13)**: **6.1–7.3×** (cold) i **16.0–19.4×** (warm) szybciej na 4 MiB korpusie, **ID-for-ID identyczny**. |
| **Harness jakości Gate G1** | [`tools/quality_eval.py`](tools/quality_eval.py), [`tools/gate_g1.sh`](tools/gate_g1.sh), [`tools/gate_attrib.sh`](tools/gate_attrib.sh), `--dump-logits-jsonl`, `--replay-tokens` | **PRZETRWAŁ (R-14)**: powtarzalny rygor teacher-forcing + okna 50-tokenowe; pozwala obalić każdą stratną optymalizację w kilka minut. |
| **Testy model-free** | `dynamic_engram_kernel_numeric` (8/8), `dynamic_engram_smoke_test` (21/21), `tests/logit_dump.test.cpp`, `tokenizer_ids` | **PRZETRWAŁY (R-12)**: 100% PASS, weryfikują numerykę do `5–9 × 10⁻⁹` rel. błędu i brak regresji User-Engram / SAM / KV-splice. |
| **Tiered Cache v2 (`A2-8L / HYBRID`)** | `--build-cache`, `--expert-fmt auto\|a2_8l` | **WYCOFANY (`X3 · RETIRE`)**: zostaje w kodzie wyłącznie jako artefakt badawczy do reprodukcji wyniku negatywnego. |
| **User-Engram + QSA KV-Splice + 160B `.moe_fp`** | `.engram_delta`, `.qsa_kv`, `.moe_fp`, Surprise Gate | **PRZETRWAŁY (smoke 21/21)**: niezależne od cache v2, działają w pełni offline na NVMe (`0 B RAM` dla Engram 20.5B). |

---

## 3. Pełne benchmarki (Intel N100, GMKtec NucBox G3)

Wszystkie liczby z historii repozytorium pochodzą z autorytatywnego [RESULTS.md](RESULTS.md); liczby z fazy zamykającej (2026-12-21) zostały zmierzone bezpośrednio na tej samej maszynie.

### 3.1. Bazowe pomiary sprzętowe i systemowe z repozytorium ([RESULTS.md](RESULTS.md))

| Benchmark | Wynik zmierzony | Status | Uwagi / kontekst |
|---|---|---|---|
| **STREAM AVX2 read (512 MiB × 6)** | **`21.67 GB/s`** (`2T 21.51 / 3T 21.65 / 4T 20.92`); pod obciążeniem tła `copy 12.18 / triad 10.15 GB/s` | `PENDING` (R-06) | Dwa rozbieżne przebiegi (idle vs tło); sufit praktyczny dla dekodera w repo to `13.0–18.8 GB/s`. |
| **Skalowanie wątków `-t1 → -t4`** | **`2.32×`** (`220.8 → 95.0 ms/t`; `5.17 → 12.02 GB/s`) | `PENDING` (R-03) | 1 rdzeń N100 nie wysyca DDR4 — `--threads 4` jest obowiązkowe. |
| **Wpływ obciążenia tła (przeglądarka vs idle)** | **`87.7 → 150–232 ms/t` (`1.7–2.7×` wolniej)** | `MEASURED` (R-04) | Na 4C/16 GB maszynie brak zapasu na drugi workload; przebiegi idle mają rozrzut tylko **1.7%**. |
| **Termika / throttling (fan max, idle)** | **`thermal_throttle` delta = `0`**, `48 → 66 °C`, zegar `2781 MHz` (`-t4`) vs `2964 MHz` (`-t1`) | `MEASURED` (R-05) | Wcześniejsza teza o throttlingu >72 °C została **wycofana (`WITHDRAWN`)** — sprawcą spadków było obciążenie tła. |
| **Tokenizer BPE (4 MiB, 2.07M tok)** | **`6.1–7.3×`** cold (`183–223 ms`), **`16.0–19.4×`** warm (`70–85 ms`) vs `1.26–1.57 s` | `MEASURED` (R-13) | 100% identyczne ID (`identical=yes`). |
| **`lm_head` 1-bit FWHT sieve (`4096 → 1024`)** | **`-19.7% ms/t`** (`4.962 → 3.986 ms/t`), `160/160` Top-1 | `MEASURED` (R-08) | Domyślnie włączone; FR-Spec draft sieve `~18.3 MiB` (70k → Top-256). |
| **`ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`)** | **`-10.00 MiB RAM`**, **`-40.3% ms/t`** (`2.621 → 1.564 ms/t`) | `MEASURED` (R-09) | `21.25 → 11.25 MiB`, 0 pętli, `3/3` factual recall. |

---

### 3.2. Benchmarki cold-DRAM microkerneli na N100 (`Q4_K`, bufory `38–57 MB > 6 MB L3`, `threads=4`)

Samodzielny benchmark (`-O3 -march=gracemont -fopenmp`, `128× vpdpbusd`, `0× vpmulld`, `80× vpmaddwd`) ujawnił, dlaczego stary `--native` był wolny i gdzie leży ściana compute dla `B > 1`:

| Kształt macierzy (`M×K`, rozmiar) | RAW read (DRAM) | Stary `B=1` FP32 | **`B=1` VNNI (`vpdpbusd`)** | `B=2` VNNI | `B=3` VNNI | `B=4` VNNI | `B=6` VNNI |
|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_qkv_gate` (`12288×2048`, 14.16 MB) | `12.06 GB/s` (`1.174 ms`) | `7.25 GB/s` (`1.952 ms`) | **`17.76 GB/s` (`0.797 ms`, 2.45×)** | `1.45×` (`1.155 ms`) | `1.89×` (`1.509 ms`) | `2.33×` (`1.857 ms`) | `3.18×` (`2.538 ms`) |
| `ssm_out / attn_o` (`2048×4096`, 4.72 MB) | `16.30 GB/s` (`0.290 ms`) | `4.54 GB/s` (`1.039 ms`) | **`16.91 GB/s` (`0.279 ms`, 3.72×)** | `2.18×` (`0.607 ms`) | `3.68×` (`1.026 ms`) | `4.33×` (`1.209 ms`) | `6.26×` (`1.747 ms`) |
| `moe_expert_gu` (`512×2048`, 0.59 MB) | `20.16 GB/s` (`0.029 ms`) | `5.50 GB/s` (`0.107 ms`) | **`14.47 GB/s` (`0.041 ms`, 2.63×)** | `1.94×` (`0.079 ms`) | `4.87×` (`0.198 ms`) | `3.29×` (`0.134 ms`) | `6.75×` (`0.275 ms`) |

**Wniosek z microbenchmarku:** Na Gracemont (N100) już **`B = 1` VNNI nasyca `14.5–17.8 GB/s`** (praktyczny sufit 1-kanałowego DDR4). Od **`B = 2`** kernel przechodzi w compute-bound (`+0.35 ms` na każdy dodatkowy token na `attn_qkv_gate`, więc `B = 4` kosztuje `2.33×` czasu `B = 1`, a nie `1.00×` jak zakładały modele DRAM-only).

---

### 3.3. Realna struktura bajtowa `Qwen4-35B-A3B-UD-Q4_K_M` (z nagłówka GGUF)

Inspekcja binarnego nagłówka `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (19.11 GiB) pokazała prawdziwy rozkład typów i ruchu na 1 token (`blk.0..39`):

| Grupa tensorów | Liczba / Parametry aktywne | Prawdziwe typy w GGUF | Ruch MB/tok (realny) | Udział ruchu |
|---|---:|---|---:|---:|
| **`dense`** (`attn_qkv_gate`, `ssm_out`, `attn_q/k/v/o`, `shexp`) | `220` / `1405.1 M` | **100% `Q8_0`** (0 `Q4_K`!) | **`1492.9 MB`** | **63.4%** |
| **`hc`** (4-Branch Hyper-Connections) | `162` / `342.4 M` | `Q8_0` w GGUF (`363.8 MB`) → **`Q4_0 VNNI` w CLI** | **`192.6 MB`** | **8.2%** |
| **`moe`** (8/256 aktywnych ekspertów) | `120` / `1006.6 M` | `Q4_K` (48), **`Q5_K` (51)**, **`IQ4_XS` (16)**, `Q6_K` (8) | **`631.2 MB`** | **26.8%** |
| **`lm_head`** (1-bit FWHT sieve + Top-1024 exact) | — | `Q6_K` / `Q8_0` | **`38.6 MB`** | **1.6%** |
| **RAZEM (aktywny ruch/tok w `--native`)** | **`2754 M`** | mieszanka `Q8_0/Q5_K/Q4_K/IQ4_XS/Q4_0` | **`~2355 MB/tok`** | **100%** |

---

### 3.4. Porównanie end-to-end: Prędkość i Gate G1 na Intel N100 (`threads=4`, `--no-mtp --no-suffix`)

| Wariant silnika | `dense` / `hc` / `moe` / `lm` (ms/tok) | `gen 30` (`avg` / `BEST`) | `prefill` | `200 tok` replay | Gate G1 `en_tech` (`top-1` / `KL` / `ppl`) | Gate G1 `pl_eng` (`top-1` / `KL`) | Gate G1 `code` (`top-1` / `KL`) | Werdykt Gate G1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Cache v2 `HYBRID`** (`R-01, R-11`, idle, `1142 MB/tok`) | `39.6 / 13.9 / 32.0 / 3.3` | **`11.4` / `~12.5 tok/s`** | ~8× | `10.1–10.8 tok/s` | `62.5%` / `2.486` | `66.0%` / `3.063` | `76.0%` / `0.667` | **FAIL (`X3 · RETIRE`)** |
| **Cache v2 `A2-8L`** (`R-11`, idle) | — | `~10.1 tok/s` | ~8× | — | `65.5%` / `1.593` | `69.5%` / `2.959` | `76.5%` / `0.540` | **FAIL (`X3 · RETIRE`)** |
| **Stary `--native` FP32** (przed `db8f1d7`) | `112.4 / 54.4 / 297.4 / 4.8` | `2.12` / `4.20 tok/s` | `41.1 s` (`1.1 tok/s`) | `2.10 tok/s` (`95.4 s`) | `100%` / `0.000` (ref) | `100%` / `0.000` (ref) | `100%` / `0.000` (ref) | **Referencja** |
| **Nowy `--native` VNNI (`db8f1d7`, per-32 `Q8_0` + FP32 router)** | **`79.6 / 22.2 / 126.4 / 3.9`** (`dense 18.76 GB/s`) | **`4.29` / `5.81 tok/s`** | **`14.0 s` (`3.2 tok/s`)** | **`4.73 tok/s` (`42.2 s`)** | **`97.5%` / `0.0484` / `1.034`** | *(do domierzenia)* | *(do domierzenia)* | **PASS (`en_tech`)** |
| **Eksperyment `--dense-q5k`** (`dense -502.5 MiB`, wycofany) | `71.1 / 23.4 / 116.0 / 3.7` | `4.64` / `6.53 tok/s` | `14.1 s` (`3.2 tok/s`) | `3.45–3.69 tok/s` | `93.0%` / `0.1054` / `1.104` | `87.0%` / `0.3602` | `91.0%` / `0.0430` | **FAIL (3/3)** |
| **Eksperyment `--dense-q4`** (`dense -670.0 MiB`, wycofany) | `45.1 / 22.9 / 91.1 / 3.5` | `6.11` / **`8.27 tok/s`** | `13.3 s` (`3.4 tok/s`) | `5.98–6.43 tok/s` | `84.5%` / `0.2361` / `1.238` | `84.5%` / `0.4372` | `90.5%` / `0.1207` | **FAIL (3/3)** |

*(Pamięć w `--native`: `VmRSS = 11.0–11.5 GiB` na maszynie 15 GiB, `Swap = 2.0 / 2.0 GiB` — stąd różnica między `avg 4.29` a `BEST 5.81 tok/s`, bo zimni eksperci w 19.11 GiB GGUF robią page faulty z NVMe. W cache v2 `VmRSS = 6.96–6.98 GiB`, `VmSwap = 0 MiB`.)*

---

## 4. Metodologia i pełny rejestr obalonych hipotez

| # | Hipoteza | Jak ją przetestowaliśmy (najtańszy test zabójca) | Wynik pomiaru | Dlaczego upadła |
|---|---|---|---|---|
| **H1** | **3-bitowy Tiered Cache (`A2-8L / HYBRID` + SmoothQuant `a=0.80` + FWHT-256)** | Gate G1 (`tools/gate_g1.sh`, 200 tok teacher-forcing × 3 domeny) + atrybucja (`tools/gate_attrib.sh`, R-18/R-19). | `62.5–76.5% top-1`, `KL 0.54–3.06`; atrybucja odzyskuje maks. `+2.5 pp` (7.7% luki); dryf rośnie po poz. 50. | Wtórna kwantyzacja wag poniżej 4 bitów jest wzmacniana w 30 rekurencyjnych warstwach DeltaNet. |
| **H2** | **Teza 4: Online Linear Basis Memoization** (niski lokalny wymiar stanów ukrytych → pomijanie odczytów `W`) | Zrzut aktywacji `mixed_x` i `dn_out/attn_out` z 270-tok sesji `--native` + Gram-Schmidt i SVD/RankMe w Pythonie. | `0.0%` hit rate przy $\epsilon = 0.05/0.10$ (9/10 tensorów), baza pełna (`r = 269/270`), reszta `0.36–0.63` przy `r = 64–128`, `RankMe = 172–217`, kara podwójnego odczytu **`1.18×–1.35×` DDR4**. | Lokalny wymiar nieliniowy $\neq$ globalny rząd liniowy; pozorne `76%` energii w randze 1 warstw QSA to statyczna średnia (`||mean||/E[||x||] ≈ 0.87`), nie niski rząd dynamiczny. |
| **H3** | **MoE Top-P Expert Pruning** (`--moe-top-p 0.95..0.80`) | Odblokowanie cichego no-op w `NATIVE_GGUF` + sweep `0.95/4, 0.90/4, 0.85/4, 0.80/2` przez Gate G1 (`en_tech`). | `0.95/4` (`k_eff = 7.98/8`): **`94.50%`, `KL = 0.0573`** (FAIL); `0.90/4`: `86.5% / KL 0.211`; `0.80/2`: `78.0% / KL 0.509`. | Ogon top-8 ekspertów niesie istotną korektę logitów; nawet obcięcie 0.02 eksperta/warstwę łamie Gate G1. |
| **H4** | **Spekulacja `B = 3..4` (SAM / MTP / `Q4T`) jako droga do `12–22 tok/s` na N100** | 1) Pomiar realnego `p_reuse` i causal SAM na `en_tech/code/pl_eng`.<br>2) Cold-DRAM benchmark `Q4_K` VNNI `B=1..6` na N100.<br>3) Audyt kosztów MTP i `MAX_SNAPS=7` w kodzie. | 1) Realny `p_reuse = 0.405–0.455`, ale causal SAM trafia tylko w **3–10% kroków** (`1.01–1.12 tok/step`).<br>2) `B=4` VNNI na N100 to **`2.33×`** czasu `B=1` (compute-bound już od `B=2`).<br>3) `MAX_SNAPS=7` (`~210 MiB`) grozi swapem przy 15 GiB RAM. | Modele DRAM-only przeceniają skalowanie `B=4` na Gracemont i trafność SAM na świeżym tekście. `Q4T` jest zbędne na 1-kanałowym N100 (natywny `Q8_0`/`Q4_K` VNNI już robi `17.8–18.8 GB/s`). |
| **H5** | **Inverse-UD: rekwantyzacja 220 tensorów `dense` (`Q8_0 → Q4_0` lub `Q5_K`)** | Konwersja w locie przy starcie (`--dense-q4`, `--dense-q5k`, `moe`/router/normy nietknięte) + Gate G1 na 3 domenach. | `Q4_0`: `BEST 8.27 tok/s`, ale **`84.5–90.5% / KL 0.121–0.437`** (FAIL). `Q5_K`: `BEST 6.53 tok/s`, ale **`87.0–93.0% / KL 0.043–0.360`** (FAIL, dryf `0.011 → 0.855` na `pl_eng`). | 30 rekurencyjnych warstw DeltaNet wymaga `Q8_0` (lub co najmniej `Q6_K`) na `dense` pod rygorem Gate G1. |
| **H6** | **Kwantyzacja aktywacji MoE w `Q8_K` (per 256 elementów)** | Gate G1 (`en_tech`) dla `Q4_K/Q5_K/IQ4_XS × Q8_K` vs `× BlockQ8_0` (per 32 elementy). | `Q8_K` (per-256): **`KL = 0.0555–0.0764`** (FAIL). Przejście na **`BlockQ8_0` (per-32)**: **`KL = 0.04837`, `top-1 = 97.50%`** (**PASS**). | Outliery SwiGLU (`SiLU(gate) * up`) w `ffn_down_exps` zgniatają 255 sąsiednich elementów przy 1 skali na 256. |

---

## 5. Komendy reprodukcji

```bash
# 1. Budowa i testy model-free (kernel_numeric 8/8 + smoke_test 21/21)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target dynamic_engram_cli dynamic_engram_kernel_numeric dynamic_engram_smoke_test
./build/dynamic_engram_kernel_numeric
./build/dynamic_engram_smoke_test

# 2. Benchmark tokenizera (R-13)
cmake --build build -j4 --target dynamic_engram_tokenizer_bench
./build/dynamic_engram_tokenizer_bench 4.0

# 3. Gate G1 dla --native (en_tech, 200 tok teacher-forcing przeciwko referencji FP32)
MODEL="/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENGRAM="/path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
./build/dynamic_engram_cli "$MODEL" --engram "$ENGRAM" \
  --native --threads 4 --temp 0 --gen 200 --no-mtp --no-suffix --no-sysprompt-cache --ue-inject-chunks 0 \
  --prompt-file g1_work/prompt_en_tech.txt --replay-tokens g1_work/replay_en_tech.txt \
  --dump-logits-jsonl /tmp/vnni_en_tech.jsonl --dump-logits-topn 20
python3 tools/quality_eval.py --compare g1_work/native_en_tech.jsonl /tmp/vnni_en_tech.jsonl --by-window 50

# 4. Profil wall-clock --native (idle machine, bez przeglądarki w tle!)
./build/dynamic_engram_cli "$MODEL" --engram "$ENGRAM" \
  --native --threads 4 --temp 0 --gen 30 --no-mtp --no-suffix --no-sysprompt-cache --ue-inject-chunks 0 \
  --prompt "Explain how Linux page cache works on NVMe SSDs."
```

---

## 6. Osiem wskazówek dla innych zespołów (CPU + hybrydy MoE / DeltaNet)

1. **Zawsze sprawdzaj prawdziwe typy tensorów w nagłówku GGUF, zanim zbudujesz model kosztów.** W dynamicznych kwantyzacjach (Unsloth `UD-Q4_K_M`) cały `dense` (63% ruchu DDR4!) bywa w `Q8_0`, a MoE w mieszance `Q5_K`/`Q4_K`/`IQ4_XS`.
2. **Nie oceniaj jakości na pierwszych 20–50 tokenach ani na wolnej generacji.** W hybrydach z warstwami rekurencyjnymi (DeltaNet / SSM) błąd kumuluje się w stanie `S`. Zawsze stosuj **teacher-forcing** na ≥200 tokenach z podziałem na okna 50-tokenowe (`--by-window 50`).
3. **Nie kompresuj `dense` w rekurencyjnym DeltaNet poniżej `Q8_0`/`Q6_K`, jeśli wymagasz `KL ≤ 0.05`.** Nawet 5.5-bitowe `Q5_K` łamie Gate G1 na polskim/angielskim tekście. Jeśli brakuje RAM, tnij **wyłącznie ekspertów MoE**, nigdy `dense` ani routera.
4. **W kernelach VNNI dla MoE (SwiGLU) kwantyzuj aktywacje per 32 elementy (`BlockQ8_0`), nie per 256 (`Q8_K`).** Pojedynczy outlier w bloku 256 psuje 8 sub-bloków naraz; przejście na per-32 jednocześnie naprawiło Gate G1 (`KL 0.076 → 0.048`) i przyspieszyło obliczenia (wektorowy `quantize_row_q8_0_fast`, zero `vpmulld`, zero `hsum` w pętli).
5. **Zostaw router MoE w dokładnym FP32.** Kosztuje `< 1 ms/tok`, a eliminuje przeskoki granicznych ekspertów top-8.
6. **Nie wierz `objdump | grep -c vpdpbusd` — mierz cold-DRAM `GB/s` na buforze > 6× L3.** Na Intel N100 jeden 10-sekundowy test na macierzy 50 MB natychmiast odróżnia compute-bound FP32 (`7 GB/s`) od DRAM-bound VNNI (`17–19 GB/s`) i ujawnia, że już `B = 2..4` wchodzi w compute-bound na Gracemont.
7. **Nie buduj własnego formatu pliku (`Q4T` / custom cache), dopóki nie wysycisz DDR4 ze standardowego GGUF.** Natywny `Q8_0` + `Q4_K/Q5_K/IQ4_XS` `vpdpbusd` już osiągnął **`18.76 GB/s`** (87% STREAM) bez konwersji shardów.
8. **Oddziel obciążenie tła i limit RAM od wydajności kernela.** Na 4-rdzeniowej maszynie 16 GB otwarta przeglądarka zjada `1.7–2.7×` przepustowości (R-04), a `19.11 GiB` GGUF w `15 GiB` RAM powoduje major page faulty z NVMe na zimnych ekspertach (`avg 4.29` vs `BEST 5.81 tok/s`).
