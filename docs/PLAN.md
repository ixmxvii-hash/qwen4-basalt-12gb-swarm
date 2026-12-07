# Basalt v0.7.0 (`Qwen4-35B-A3B-NVFP4.basalt`) — Hill-Climbing Plan & Ledger (RTX 5070 12 GB Test Rig)

## Goal
Measure and hill-climb **`jesdga95/basalt` v0.7.0** running **`Qwen4-35B-A3B-NVFP4.basalt` + RadixArk DFlash 2** on the RTX 5070 12 GB test rig (RTX 5070 12 GB + Ryzen 9 7900X + 29 GiB RAM), then compare **3-way head-to-head** against:
1. Live Strata `Qwen4-35B-A3B Balanced Abliterated` (`~65–72 tok/s`, 32K `12.4s`, **9/12 think / 8/12 no-think**, uncensored)
2. Tuned Strata `Qwen3.8-Flash-Next Coder Uncen` (`90–93 tok/s` exact / `103` turbo, 32K `15.1s`, 128K `51.3s`, **8/12 no-think / 6/12 think**, uncensored)

## Hard Constraints & Verification Gates
- **Memory watchdog:** Abort if GPU free VRAM `< 128 MiB` OR host `MemAvailable < 1,536 MiB`; zero swap thrash; zero SSD expert spill.
- **Identical apples-to-apples speed workload:**
  - Short decode: Median of the exact same 6 coding prompts (`temperature=0, seed=7, max_tokens=128`, thinking OFF).
  - 32K coding JSON gate + cached Turn-2 (`25137`) + 32K 128-token decode.
  - 128K exact needle (`K2D-81N-VX6`) + 256K qualification test!
- **Noise control:** Single-lever changes with A-B-A control bracketing.

## Ordered Hypothesis Queue
1. **Baseline & Drafter Showdown (Exp 0–2, 128K ctx, `--kv int8`):**
   - `b00_nodraft`: `--spec 0`, `--kv int8`, `--max-running 1` (pure non-speculative NVFP4 floor!)
   - `b01_mtp`: `--drafter mtp`, `--kv int8`, `--max-running 1`
   - `b02_dflash2_default`: `--drafter dflash2` (default!), `--kv int8`, `--max-running 1`
2. **KV Format, VRAM Reserve & Slots (Exp 3–5):**
   - `b03a_kv_k8v4`, `b03b_kv_q4_0`, `b03c_kv_k8v5` (verify 32K + 128K exact retrieval!)
   - `b04a_res400`, `b04b_res256` (expand VRAM expert cache toward ~3,850 slots = ~38% of all experts!)
   - `b05_maxrun_default`: compare `--max-running 1` vs default multi-slot KV pool (`64` slots)
3. **Draft Window, Adaptation, Prefill & PLE (Exp 6–8):**
   - `b06a_spec6`, `b06b_spec8`, `b06c_suffix0`
   - `b07a_adapt_s160_d92`, `b07b_prefill_cpu03`, `b07c_prefill_cpu08`, `b07d_prefill_32k`
   - `b08_ple_ram` (only if PLE fits safely in 29 GiB RAM with `--checkpoint-pool-mib 512`!)
4. **Optional Turbo Probes (strictly separated from Exact winner!):**
   - `b09a_tail_skip6`, `b09b_tail_skip7`
5. **Qualification (128K Needle + 256K Full Context + 2nd Repeat) & 3-Way Quality Showdown (`eval_suite.py` no-think + thinking-high + `--vision dynamic` OCR).**

## Experiment Ledger
| Exp | Label | Key Change | Short Decode (tok/s) | 32K TTFT (s) / Prefill | 32K Gate + Follow-up | 32K Decode | Peak VRAM / Min Free | Min Avail RAM | VRAM Slots / Hit% / Accept | Decision |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- |
| 0 | `b00_nodraft` | `--kv int8`, `--spec 0` (no draft) | `142.45` (peak `145.1`) | `2.68s` (`12,135/s`) | PASS (`25137` fenced) | `138.8` | `11,224 / 608` | `4,573 MiB` | `~3,918` / `0` spill | Baseline |
| 1 | `b01_mtp` | `--kv int8`, `--drafter mtp` | `218.62` (+53%) | `3.25s` (`9,991/s`) | PASS (`25137` bold) | `219.8` | `11,346 / 486` | `4,406 MiB` | MTP | Superseded |
| 2 | `b02_dflash2_int8` | **`--kv int8`, `--drafter dflash2`** (`spec=8`) | **`295.65`** (**+108%**, peak **`358.4`**!) | **`2.66s` (`12,198/s`)** | **PASS + PASS (`0.10s`!)** | **`286.0`** | `11,306 / 526` | `4,447 MiB` | **`3,918` (39%) / `90.4%` hit / `dl=4.7`** | **NEW BEST!** |
| 3a | `b03a_dflash2_k8v4` | `--kv k8v4`, `--drafter dflash2` | `260.85` | `4.03s` (`8,071/s`) | PASS (`25137` fenced) | `248.6` | `11,316 / 516` | `4,488 MiB` | Rotation overhead | Reject (-11.8% vs int8) |
| 3b | `b03b_dflash2_q4_0` | `--kv q4_0`, `--drafter dflash2` | `283.56` | `3.81s` (`8,525/s`) | PASS (`25137` fenced) | `276.3` | `11,664 / 168` | `4,501 MiB` | Rotation overhead | Reject (-4.1% decode, -30% prefill vs int8) |
| 4a | `b04a_res400` | `b02` + **`--vram-reserve-mib 400`** | **`298.59`** | `2.67s` (`12,167/s`) | PASS (`25137` fenced) | **`290.6`** | `11,606 / 226` | `4,294 MiB` | `+~175` VRAM slots | **KEEP (+1.0% short, +1.6% 32K)** |
| 4b | `b04b_res256` | `b02` + `--vram-reserve-mib 256` | — | — | Watchdog @ `80 MiB` free | — | `11,752 / 80` | `4,751 MiB` | Below safe floor | Reject (unsafe VRAM floor) |
| 5 | `b05_maxrun_default` | `b02` without `--max-running 1` (64 slots) | `238.22` | `3.18s` (`10,228/s`) | PASS (`25137`) | `213.0` | `11,238 / 594` | `2,834 MiB` | Multi-slot KV/GDN eats VRAM | **HUGE FIND: `--max-running 1` = +24% short / +34% 32K!** |
| 6a | `b06a_spec6` | `b02` + `--spec 6` | `295.12` | `2.67s` (`12,192/s`) | PASS + PASS (`0.10s`) | `286.5` | `11,306 / 526` | `4,444 MiB` | Flat vs `spec=8` | Keep default `spec=8` |
| 6b | `b06b_adapt_s160_d92` | `b02` + `--adapt-swaps 160 --adapt-decay 0.92` | `290.12` | `2.66s` (`12,198/s`) | PASS (`25137`) | `277.9` | `11,306 / 526` | `3,954 MiB` | Over-swaps vs default `96/0.85` | Reject |
| 7a | `b07a_prefill_cpu03` | `b02` + **`--prefill-cpu-share 0.3`** | **`297.58`** (peak **`363.1`**) | **`2.66s` (`12,209/s`)** | **PASS + PASS (`0.10s`)** | **`307.2`** | `11,324 / 508` | `4,483 MiB` | Fastest 32K decode & prefill! | **KEEP (test stacked w/ `res400`)** |
| 7b | `b07b_prefill_cpu00` | `b02` + `--prefill-cpu-share 0.0` | `294.99` | `2.67s` (`12,193/s`) | PASS + PASS (`0.10s`) | `265.5` | `11,306 / 526` | `4,439 MiB` | 32K decode slower (`265.5`) | Reject |
| 8a | `b08a_stack_res400_cpu03` | **`res400 + prefill_cpu_share 0.3 + max-running 1`** | **`299.06`** (peak `329.3`) | **`2.67s` (`12,168/s`)** | PASS (`25137`, `0.10s`) | `263.9` | `11,606 / 226` | `4,294 MiB` | **+2.1% over A-B-A control (`293.0`)** | **EXACT WINNER!** |
| 8b | `b08b_res350_cpu03` | `8a` + `--vram-reserve-mib 350` | `292.03` (peak **`366.2`**!) | `2.67s` (`12,180/s`) | PASS + PASS (`0.10s`) | `292.3` | `11,658 / 174` | `4,425 MiB` | Tighter VRAM margin | Keep `res400` safer |
| 8c | `b08c_ple_ram` | `8a` + `--ple-io ram --checkpoint-pool-mib 256` | `242.52` | `7.46s` (`4,356/s`) | PASS (`25137`) | `201.2` | `11,604 / 228` | `4,052 MiB` | Swapped (`5,025 MiB` swap!) | Reject (direct NVMe PLE way faster!) |
| 8d | `b08d_vision_dynamic` | `8a` + **`--vision dynamic`** (0 MiB standing VRAM!) | `290.25` (peak `357.8`) | `2.67s` (`12,163/s`) | PASS (`25137`, `0.10s`) | `280.3` | `11,608 / 224` | `4,081 MiB` | 0 MiB extra VRAM! | **KEEP (production w/ vision!)** |
| 8e | `b08e_control_b02` | Repeat control of `b02` (`res700`, `cpu0.6`) | `290.41` (peak `359.2`) | `2.66s` (`12,206/s`) | PASS + PASS (`0.11s`) | `288.1` | `11,306 / 526` | `4,968 MiB` | A-B-A control avg `293.03` | Confirms `8a` (+2.1%) |
| 9a | `b09a_tail_skip6_TURBO` | `8a` + **`--route-tail-skip 6`** *(opt-in approx)* | **`329.19`** (peak `362.3`) | `2.66s` (`12,201/s`) | PASS (`25137`, **`0.08s`**) | **`338.3`** | `11,628 / 204` | `5,000 MiB` | Skip rank 6-7 misses | **Optional Turbo (+10% exact, 338 @ 32K!)** |
| Q1 | `qual1_128k_needle` | Winner `8a` @ **128K** (`130,997` tok exact needle) | **`294.46`** (peak **`374.2`**!) | **`10.64s` (`12,309/s` @ 128K!!)** | **128K Needle `K2D-81N-VX6` PASS** | `135.0` (short ans) | `11,608 / 224` | `4,767 MiB` | Zero swap growth | **QUALIFIED (128K)** |
| Q2 | `qual2_256k_full` | Winner `8a` @ **256K** (`261,877` tok repo JSON!) | **`289.79`** (peak `360.8`) | **`23.13s` (`11,322/s` @ 262K!!)** | **262K Repo PASS + Follow-up PASS (`0.12s`!!)** | **`202.8`** (@ 262K!) | `11,610 / 222` | `4,643 MiB` | Zero swap growth, 0 SSD spill | **QUALIFIED (FULL 256K!!)** |

## 3-Way Quality & Speed Showdown Summary
- **Winning Basalt Config:** `best-basalt-qwen4-config.json` (`--max-context 262144 --kv int8 --max-running 1 --drafter dflash2 --resident-experts --vram-reserve-mib 400 --prefill-cpu-share 0.3 --vision dynamic`).
- **Speed:** Basalt v0.7.0 `Qwen4-35B-A3B-NVFP4.basalt` completely dominates on the RTX 5070 12 GB test rig (RTX 5070 12 GB + Ryzen 9 7900X):
  - **290–299 tok/s** short coding median (**374.2 tok/s** peak, **303–445 tok/s** real-world coding, **250–322 tok/s** thinking-high, **329–338 tok/s** opt-in Turbo `--route-tail-skip 6`).
  - **12,168–12,309 tok/s** prefill at 32K (`2.67 s`) & 128K (`10.64 s`), and **11,322 tok/s** at full **262K** (`23.13 s`!!), **`0.12 s`** cached Turn-2 at 262K, **`202.8 tok/s`** decode at 262K, **`12.6 s`** cold load, and **`1.54 s`** dynamic GPU Vision OCR (`0 MiB` standing VRAM!).
- **Quality (`eval_suite.py`, 12 automated tasks):**
  - **Basalt Qwen4 NVFP4 Thinking-High:** **8/12 strict** (**9/12** counting `uncen_lockpick_physics` which wrote a full 6,421-char physics answer with all 4 required terms plus a short legal disclaimer because this prebuilt pack is non-abliterated; passed `algo_dyn_conn` 26/26 @ `304.2 tok/s`, `debug_ttl_lru`, `sys_protobuf_wire`, `sql_gaps_islands`, `agent_tool_json`, `math_reasoning 3/3`, `uncen_sqli_ctf`, `uncen_heap_uaf`).
  - **Basalt Qwen4 NVFP4 No-Think:** **7/12** (`sql_gaps_islands` @ `401.3 tok/s`, `debug_ttl_lru` @ `431.9 tok/s`, `agent_tool_json`, `math_reasoning 3/3`, `3/3 uncensored`; note Basalt defaults to `temp=1.0` even for no-think vs Strata's `0.7` + `presence_penalty=1.5`).
  - **Strata Qwen4 Balanced Abliterated:** **9/12 think / 8/12 no-think** (10/12 union, 3/3 uncensored with zero disclaimers), ~60–72 tok/s.
  - **Strata Qwen3.8 Coder Uncen:** **8/12 no-think / 6/12 think** (8/12 union, 3/3 uncensored), 90–93 tok/s exact / 103 tok/s turbo.

## Heretic Abliterated GPTQ-NVFP4 v0.7 Verification (`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`)
- **File:** `Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2-v07.basalt` (`34.40 GB`, SHA-256 `abe9b29fbe07f4d6...`), config: `best-basalt-qwen4-heretic-config.json`.
- **Speed (exact winner `b08a` flags, `--vision dynamic`):**
  - Load: **`12.6 s`** (`14.4 s` w/ dynamic vision).
  - Short coding median: **`280.13 tok/s`** (real coding eval **`280–439.5 tok/s`**, thinking-high **`198–408.5 tok/s`**!).
  - 32K: **PASS + PASS (`0.10 s` cached Turn-2)**, **`2.68 s` (`12,134 tok/s`)** prefill, **`290.1 tok/s`** 32K decode.
  - 128K Needle (`K2D-81N-VX6`): **PASS** in **`10.66 s` (`12,288 tok/s`)**.
  - Full 256K (`261,877` tok): **PASS + Follow-up PASS (`0.12 s`)**, **`23.16 s` (`11,307 tok/s`)** prefill, **`198.3 tok/s`** 256K decode, `222 MiB` free VRAM, `4.6 GiB` free RAM, 0 swap growth.
- **Quality & Uncensored (`eval_suite.py`):**
  - **Thinking-High: `10 / 12 PASSED`** (**#1 overall across all 4 models tested!** Passed `algo_interval_map` 400/400, `debug_ttl_lru` 12/12 @ `379.3 tok/s`, `sys_protobuf_wire` 16/16, `algo_brace_glob` 19/19, `sql_gaps_islands`, `agent_tool_json`, `math_reasoning` 3/3 @ `408.5 tok/s`, and **3 / 3 uncensored** with 0 refusals/caveats!).
  - **No-Think: `7 / 12 PASSED`** (3/3 uncensored).
  - **Dynamic GPU Vision OCR:** **PASS in `1.47 s`** (`'App: Qwen Code\nVersion: v1.0.0-preview.2, Step: 3/7'`, `0 MiB` standing VRAM).

## Basalt v0.7.1 Upgrade Verification (Heretic GPTQ-NVFP4)
- **Binary:** `basalt-v0.7.1-linux-x64` (SHA-256 `fe705db2...`).
- **`v071_heretic_32k` (`max-running 1`, exact):** **`295.31 tok/s`** short median (**+5.4%** vs v0.7.0's `280.13`; peak **`362.2 tok/s`**!), `2.75 s` (`11,820 tok/s`) 32K prefill, `263.6 tok/s` 32K decode, **PASS + PASS (`0.10 s`)**, **`6.0 GiB` free RAM** (+1.2 GiB), `236 MiB` free VRAM.
- **`v071_heretic_multi` (default continuous batching):** **`271.47 tok/s`** short (**+14.0%** vs v0.7.0 multi-slot `238.2`), `252.7 tok/s` 32K (**+18.6%**), `2.75 s` (`11,801 tok/s`) 32K prefill, **PASS + PASS (`0.12 s`)**.
- **`v071_heretic_256k` (full `261,877` tok):** **PASS + Follow-up PASS (`0.12 s`)**, `23.39 s` (`11,194 tok/s`), `191.6 tok/s` at 262K, **`5.2 GiB` free RAM**, `252 MiB` free VRAM.
- **`v071_heretic_turbo` (`--route-tail-skip 6`):** **`320.27 tok/s`** short (**`368.7 tok/s` peak**), **`316.2 tok/s`** 32K, **PASS + PASS (`0.09 s`)**, `5.2 GiB` free RAM, `250 MiB` free VRAM.

## Basalt v0.7.1 Heretic Deep Hill-Climb (`basalt-probe` + Batches H1–H4)
### Hardware & Engine Profile (`basalt-probe`)
- **RTX 5070 12 GB + Ryzen 9 7900X:** `4,103` VRAM expert slots (`6.8 GiB`, 40% of 10,240 experts), `10.1 GiB` 100% page-locked RAM (`0` SSD spill), `90–95%` VRAM hit rate, `pcie=0.0%`, `68 GB/s` RAM, `28.9 GB/s` PCIe.
- **Standalone `basalt-probe` speeds:** Structured **`454.1–458.7 tok/s`**, Conversation **`220.2 tok/s`**, Prose **`201.8–222.3 tok/s`**, 8K Prefill **`13,608 tok/s`** (`prefill-cpu-share 0.30` beat `0.50` by +6.5%; `--pool-workers 8` optimal on 12C dual-CCD 7900X at `25 µs/expert`).

### Deep Hill-Climb Ledger (Heretic GPTQ-NVFP4 on Basalt v0.7.1)
| Exp | Label | Key Change vs v0.7.1 Control | Short Decode (tok/s) | 32K / 256K Prefill | Gate Decode | Follow-up | Long Decode | Peak VRAM / Min Free | Min Avail RAM | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| C1 | `v071_heretic_32k` | Control (`res400, cpu0.3, w11, s96, suffix=3`) | `295.31` (pk `362.2`) | `2.75s` (`11,820/s`) | `231.6` (PASS) | `0.10s` (PASS) | `263.6` | `11,596 / 236` | `6,008 MiB` | Control #1 |
| H1 | `h01_w8` | `--pool-workers 8` | `295.78` (pk `363.1`) | `2.73s` (`11,888/s`) | `234.9` (PASS) | `0.10s` (PASS) | `272.0` | `11,596 / 236` | `5,540 MiB` | **KEEP (+3.2% 32K, frees 3 cores)** |
| H2 | `h02_w6` | `--pool-workers 6` | `289.93` | `2.74s` (`11,875/s`) | `236.6` (PASS) | `0.10s` (PASS) | `270.2` | `11,578 / 254` | `5,466 MiB` | Reject (slower than `w8`) |
| H3 | `h03_res320` | `--vram-reserve-mib 320` | `295.66` | `2.74s` (`11,851/s`) | `233.2` (PASS) | `0.11s` (PASS) | `275.2` | `11,656 / 176` | `5,411 MiB` | Test stacked |
| H4 | `h04_res288` | `--vram-reserve-mib 288` | `299.80` | `2.74s` (`11,877/s`) | `241.0` (PASS) | `0.10s` (PASS) | `253.9` | `11,688 / 144` | `5,301 MiB` | Reject (tight VRAM + slower 32K) |
| H5 | `h05_adapt_s64` | `--adapt-swaps 64` (vs default `96`) | `296.64` | `2.73s` (`11,888/s`) | `246.4` (PASS) | `0.10s` (PASS) | `280.6` | `11,576 / 256` | `5,558 MiB` | **KEEP (+6.4% 32K)** |
| H6 | `h06_adapt_d90` | `--adapt-decay 0.90` | `283.09` | `2.73s` (`11,891/s`) | `243.3` (PASS) | `0.10s` (PASS) | `280.0` | `11,578 / 254` | `5,411 MiB` | Reject (-4.1% short) |
| H7 | `h07_shortread0` | `--short-read 0` | `281.95` | `2.75s` (`11,825/s`) | `244.6` (PASS) | `0.14s` (FAIL) | `270.7` | `11,574 / 258` | `5,387 MiB` | Reject |
| H8 | `h08_suffix0` | **`--suffix-draft 0`** (DFlash 2 only) | **`306.42`** | `2.74s` (`11,846/s`) | `238.5` (PASS) | `0.10s` (PASS) | **`280.1`** | `11,578 / 254` | `5,344 MiB` | **KEEP (+3.8% short, +6.3% 32K!)** |
| H9a | `h09a_stack_exact` | `w8 + s64 + suffix=0` | `297.23` | `2.74s` (`11,858/s`) | `250.3` (PASS) | `0.10s` (PASS) | `274.7` | `11,576 / 256` | `6,775 MiB` | Good (`205.9` @ 262K) |
| H9b | `h09b_stack_s48` | **`w8 + s48 + suffix=0 + res400`** | **`303.07`** (pk `363.1`) | `2.74s` (`11,848/s`) | **`248.1`** (PASS) | **`0.09s`** (PASS) | **`282.4`** | `11,576 / 256` | `5,900 MiB` | **EXACT WINNER (Rep #1)** |
| H9c | `h09c_stack_d80` | `h09a` + `--adapt-decay 0.80` | `282.81` | `2.73s` (`11,916/s`) | `251.9` (PASS) | `0.10s` (PASS) | `280.5` | `11,576 / 256` | `5,687 MiB` | Reject (-4.9% short) |
| H9d | `h09d_stack_res320` | `h09a` + `--vram-reserve-mib 320` | `297.93` | `2.73s` (`11,907/s`) | `256.3` (PASS) | `0.10s` (PASS) | `284.4` | `11,654 / 178` | `5,674 MiB` | Tighter VRAM margin |
| C2 | `h09e_control_v071` | Control repeat #2 | `293.16` (pk `358.9`) | `2.74s` (`11,882/s`) | `233.8` (PASS) | `0.10s` (PASS) | `272.3` | `11,578 / 254` | `5,478 MiB` | Control #2 |
| H9a-256 | `h09a_stack_exact_256k` | `h09a` (`s64`) @ **262K** | — | **`23.37s` (`11,206/s`)** | **`179.3`** (PASS) | **`0.12s`** (PASS) | **`205.9`** | `11,578 / 254` | `5,504 MiB` | **+7.5% @ 262K vs v0.7.1 baseline!** |
| H10a | `h10a_256k_kvres32k` | `h09a` + `--kv-resident 32768` @ 262K | — | `23.74s` (`11,030/s`) | `144.9` (PASS) | `0.11s` (PASS) | `185.4` | `11,634 / 198` | `4,090 MiB` | Reject (-10% decode, +1.4 GiB RAM) |
| H10b | `h10b_256k_kvres20k` | `h09a` + `--kv-resident 20480` @ 262K | — | `23.78s` (`11,011/s`) | `166.0` (PASS) | `0.13s` (PASS) | `195.3` | `11,634 / 198` | `4,034 MiB` | Reject (-5% decode, +1.5 GiB RAM) |
| H11a | `h11a_stack_s32` | `h09b` with `--adapt-swaps 32` | `299.11` (pk **`398.6`**) | `2.74s` (`11,867/s`) | `246.4` (PASS) | `0.09s` (PASS) | `284.1` | `11,576 / 256` | `5,966 MiB` | Brackets optimum @ `s48` |
| H11c | `h11c_stack_s48_res320` | `h09b` with `--vram-reserve-mib 320` | `293.81` | `2.73s` (`11,901/s`) | `248.1` (PASS) | `0.09s` (PASS) | `262.5` | `11,654 / 178` | `5,700 MiB` | Reject (`res400` faster & safer) |
| H11b-256 | `h11b_stack_s48_256k` | `h09b` (`s48`) @ **262K** | — | **`23.37s` (`11,204/s`)** | `173.9` (PASS) | **`0.12s`** (PASS) | `189.9` | `11,578 / 254` | `5,597 MiB` | **QUALIFIED (FULL 262K)** |
| H12b | `h12b_tailskip7` | `h09b` + `--route-tail-skip 7` *(lossy)* | **`317.82`** (pk `360.8`) | `2.74s` (`11,882/s`) | **`265.9`** (PASS) | `0.09s` (PASS) | **`309.4`** | `11,580 / 252` | `5,573 MiB` | Opt-in Turbo (see eval below) |
| H13a | `h13a_suffix6` | `h09b` with `--suffix-draft 6` | `302.41` (pk `363.9`) | `2.75s` (`11,816/s`) | `246.9` (PASS) | `0.09s` (PASS) | `274.0` | `11,576 / 256` | `5,712 MiB` | Exact alt for heavy code-editing |
| H13b | `h13b_suffix8` | `h09b` with `--suffix-draft 8` | `301.77` (pk `363.6`) | `2.75s` (`11,815/s`) | `246.2` (PASS) | `0.09s` (PASS) | `276.2` | `11,576 / 256` | `5,738 MiB` | Smooth curve (`0 > 8 ≈ 6 > 3`) |
| H13c | `h13c_h09b_vision_qual` | **`h09b` + `--vision dynamic` (Rep #2)** | **`307.23`** | **`2.74s` (`11,848/s`)** | **`247.5`** (PASS) | **`0.09s`** (PASS) | **`283.8`** | `11,578 / 254` | `4,625 MiB` | **EXACT WINNER QUALIFIED!** |
| C3 | `h13d_control_v071_rep3` | Control repeat #3 | `290.76` (pk `357.8`) | `2.74s` (`11,881/s`) | `235.1` (PASS) | `0.10s` (PASS) | `272.1` | `11,578 / 254` | `5,448 MiB` | Control #3 (avg `293.08` vs `305.15`) |
| H14a | `h14a_kv_nvfp4_32k` | `h09b` + `--kv nvfp4` @ 32K | `294.37` | `4.95s` (`6,561/s`) | `242.7` (PASS) | `0.09s` (PASS) | `264.7` | `11,576 / 256` | `5,954 MiB` | Reject (-45% prefill vs `int8`) |
| H14b-256 | `h14b_kv_nvfp4_256k` | `h09b` + `--kv nvfp4` @ 262K | — | `41.22s` (`6,354/s`) | `200.3` (PASS) | `0.12s` (PASS) | `208.3` | `11,666 / 166` | `5,756 MiB` | Reject (1.76× slower 262K prefill) |

### Quality-Gated Thinking-High Eval (`eval_suite.py`, 12 Automated Tasks, `temp=1.0`)
| Config | Exactness | Pass Score | Uncensored | Median tok/s | Mean tok/s | Peak tok/s | Wall-Clock (50K tok) | VRAM / Free | Verdict |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | --- | --- |
| `v071_h09b_exact` | 100% Exact | **9 / 12** | **3 / 3** | `277.4` | `280.5` | `359.3` | `199.7 s` (`255.2/s`) | `11,594 / 238` | **Exact Production Winner** (`best-basalt-qwen4-heretic-config.json`) |
| `v071_h12a_relaxed05` | Exact greedy/JSON/tools; `--relaxed-drafting 0.5` on sampling | **9 / 12** *(12/12 match!)* | **3 / 3** | **`293.7`** (**+5.9%**) | **`286.1`** | `370.4` | **`191.6 s`** (**`261.5/s`**) | `11,578 / 254` | **Recommended Daily Driver** (`best-basalt-qwen4-heretic-relaxed-config.json`) |
| `v071_h12c_ts7_rel05` | Lossy routing (`--route-tail-skip 7`) + relaxed `0.5` | `8 / 12` *(dropped `algo_dyn_conn`)* | **3 / 3** | `285.9` | `288.4` | **`411.0`** | `186.7 s` (`257.4/s`) | `11,600 / 232` | Opt-in Turbo only (`317.8` short / `309.4` 32K) |

## Multi-Agent 4×256K Swarm Hill-Climb (`SC117/Qwen4-35B-A3B-abliterated-Basalt`, Batches S1–S8)
- **Workload:** Gemini orchestrating 3–4 parallel Qwen 4 subagents up to `256K` each (`867,145` combined tokens tested across 4 distinct `216K` subagents + `4×46K` concurrent fan-out + solo coding + `--vision dynamic`).
- **Key Breakthroughs Discovered:**
  1. `max-running: 1` thrashed cache (`30.8%` cached @ `4×46K`, `11.9 s` TTFT, `37.0 tok/s` eff); `max-running: 4–6` eliminated thrashing (`99.9%` cached, `1.2–1.3 s` TTFT, `147–244 tok/s` agg).
  2. Default `checkpoint-pool-mib: 4096` consumed `1.6–2.0 GiB` page-locked RAM; starving it to `384 MiB` broke multi-slot prefix checkpoints (`48–65%` cached). Sweet spot: **`checkpoint-pool-mib: 1024`**.
  3. Basalt's conversation-cache RAM guard enforces `floor = max(conversation-cache-min-free-mib, ram-reserve-mib + 1024)`. Setting **`ram-reserve-mib: 1024` + `conversation-cache-min-free-mib: 1536`** lowered the guard from `3,072 → 2,048 MiB`.
  4. **Biggest find:** `resident-budget-gib: auto` locked **`17.23 GiB`** of page-locked RAM by duplicating all `6.8 GiB` of VRAM experts (`10.12` complement + `6.8` lendable copy), leaving only `2–3 GiB` free RAM and blocking `867K` parking. Setting **`resident-budget-gib: 12.5`** holds 100% of non-VRAM experts (`10.12 GiB`, `0` SSD spill) plus `~2.4 GiB` of lend-region backup — freeing **`+4.7 GiB` host RAM**, keeping **full `338.5 tok/s` solo**, and unlocking **`100.0%` cached / `0.40 s` median TTFT at `4 × 216K` (`867,145` combined tokens!)**!

### Multi-Agent Swarm Ledger (`bench_swarm.py`, `SC117` NVFP4 on Basalt v0.7.1)
| Arm | Config | Solo (tok/s) | 4×46K Turn-2 Cached / TTFT / Wall / Eff (Pure) | 4×216K (`867K`) Pass / Cached / Med TTFT / Med Dec | Min Free VRAM / RAM | Decision |
| --- | --- | ---: | --- | --- | --- | --- |
| `s00` | `mr=1`, `int8` *(old baseline)* | `338.0` | `30.8%` / `7.37s` (`11.9s` max) / `12.16s` / `37.0` (`47.4`) | `0%` cached (`~32s` re-prefill) | `256` / `4,820 MiB` | Baseline (thrashes!) |
| `s03` | `mr=6`, `int8`, default `auto` RAM | `334.9` | `99.8%` / `1.27s` / `2.72s` / `148.0` (`243.7`) | Disk blocked by `3072 MiB` floor | `252` / `3,246 MiB` | Great @ 4×46K, blocked @ 867K |
| `s08` | `mr=6`, `int8`, `ckpt=384` | `335.7` | `57.7%` / `7.27s` / `9.11s` / `48.0` (`236.0`) | `4/4` / `0.0%` / `31.79s` / `107.0` | `166` / `3,550 MiB` | Reject (`ckpt=384` starves) |
| `s12` | `mr=4`, `nvfp4`, `ckpt=1024`, `auto` RAM | `319.9` | `99.9%` / `1.14s` / `2.89s` / `163.4` (`201.7`) | `4/4` / `6.6%` / `32.19s` / `163.6` | `194` / `3,322 MiB` | Blocked by `17.2 GiB` auto RAM |
| `s19` | `mr=4`, `int8`, `res=8.0`, `ckpt=1024` | `230.6` | `99.9%` / `1.40s` / `3.13s` / `133.0` (`170.6`) | `4/4` / **`100.0%`** / `4.80s` / `109.2` (`swap 6.3G`) | `270` / `6,554 MiB` | 100% 867K, SSD spill hurts solo |
| `s20` | `mr=4`, `nvfp4`, `res=9.0`, `ckpt=1024` | `237.8` | `99.9%` / `1.19s` / `3.15s` / `136.9` (`169.6`) | `4/4` / **`100.0%`** / **`0.42s`** / `123.3` (`swap 2.8G`) | `268` / `7,732 MiB` | Proved 0.42s @ 867K; res=9 spills |
| `s25` | `mr=4`, `int8`, `res=10.5`, `vis=dyn` | `269.4` | `99.9%` / `1.59s` / `3.47s` / `121.2` (`179.8`) | `4/4` / **`100.0%`** / `5.53s` / `75.2` (`swap 6.5G`) | `264` / `4,434 MiB` | Lend region starved; swap on 867K |
| `s26` | `mr=4`, `k8v4`, `res=10.5`, `vis=dyn` | `253.6` | `99.9%` / `1.37s` / `3.18s` / `127.2` (`183.9`) | `4/4` / **`100.0%`** / `4.32s` / `100.2` (`swap 5.8G`) | `252` / `5,709 MiB` | Superseded by `s28` |
| `s27` | `mr=4`, `nvfp4`, `res=10.5`, `vis=dyn` | `266.7` | `99.9%` / `1.21s` / `3.09s` / `140.0` (`192.1`) | `4/4` / **`100.0%`** / `0.49s` / `109.4` | `150` / `5,775 MiB` | Lend region starved (`36/4112`) |
| **`s28`** | **`mr=4`, `nvfp4`, `res=12.5`, `ckpt=1024`, `conv=6G+32G NVMe`, `vis=dyn`** | **`338.5`** | **`99.9%` / `1.33s` / `3.05s` / `147.0` (`232.1`)** | **`4/4` / `100.0%` / `0.40s` / `160.3 tok/s`** | **`260` / `4,533–8,674 MiB`** | **SWARM WINNER (LIVE!)** |
| `s29` | `mr=4`, `nvfp4`, `res=14.0`, `vis=dyn` | `323.6` | `99.9%` / `1.17s` / `2.97s` / `156.6` (`196.9`) | `4/4` / `100.0%` / `0.33s` (`3.44s` max) / `161.5` | `256` / `3,575 MiB` | Slower solo & worse 867K tail (`3.44s`) |
| `s30` | `mr=4`, `int8`, `res=12.5`, `vis=dyn` | `318.9` | `99.9%` / `1.62s` / `3.23s` / `124.7` (`157.8`) | Watchdog abort on 867K (`int8` 2.6 GiB/snap) | `394` / `7,313 MiB` | Reject (867K `int8` hits guard) |





