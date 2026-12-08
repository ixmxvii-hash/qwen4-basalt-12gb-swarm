# Qwen4-35B-A3B 4×256K / 2×512K Multi-Agent Swarm on a Single 12 GB RTX 5070

Tuned **[Basalt v0.7.1](https://github.com/jesdga95/basalt)** configurations, custom Blackwell CUDA kernels (`patches/basalt-v0.7.1-nvfp4-swarm-kernels.patch`), benchmark harness, and full 59-run experiment ledger for running **4×256K or 2×512K coding agents** on a single **12 GB consumer GPU** (RTX 5070 + 32 GB DDR5 RAM + NVMe SSD) at **11.6–13.5K tok/s NVFP4 prefill**, **up to 357 tok/s decode**, **zero KV cache thrashing**, and **0.0% PCIe stalls**.

![Qwen4-35B-A3B Patched NVFP4 Swarm on RTX 5070 12GB Results Card](assets/results-card.png)

---

## Headline Results

### 1. Controlled Multi-Agent Benchmark (`bench/bench_swarm.py`, `SC117` NVFP4 Pack)

| Metric | Old Baseline (`max-running: 1`, `int8`, `auto` RAM) | Tuned Swarm Winner (`s28`: `mr=4`, `nvfp4`, `res=12.5G`) | Delta |
|---|---:|---:|---:|
| **Solo Coding Decode (median)** | `338.0 tok/s` | **`338.5 tok/s`** | **+0.1%** *(no solo tax!)* |
| **4×46K Concurrent Turn-2 Cache Hit** | `30.8%` *(thrashing)* | **`99.9%`** | **+69.1 pts** |
| **4×46K Concurrent Turn-2 Median TTFT** | `7.37 s` (`11.9 s` max) | **`1.33 s`** (`1.35 s` max) | **5.5× faster** |
| **4×46K Effective Aggregate Speed** | `37.0 tok/s` (`47.4` pure) | **`147.0 tok/s`** (**`232.1`** pure decode) | **4.0× (4.9× pure)** |
| **4×216K (`867,145` tok) Cache Hit** | `0%` *(re-prefills ~32 s)* | **`100.0%`** (`4/4` exact needles) | **Unlocked** |
| **4×216K (`867,145` tok) Median TTFT** | `~32.2 s` | **`0.40 s`** (`[1.03, 0.40, 0.39, 0.28 s]`) | **~80× faster** |
| **4×216K (`867,145` tok) Decode Speed** | — | **`160.3 tok/s`** median | — |
| **Min Available Host RAM (at 867K)** | Blocked (`<3 GiB` floor) | **`4,533 MiB` free** (`8,674 MiB` at 4×46K) | **+4.7 GiB reclaimed** |

> **Lossless vs. Relaxed Drafting Note:** The `bench_swarm.py` rows above use `relaxed-drafting: 0.5` (which is **100% bit-exact** on greedy/JSON/tool calls and accepts near-tied draft tokens during sampled generation; Basalt logs it as a lossy flag). In our 12-task Thinking-High eval (`docs/PLAN.md`), `relaxed-drafting: 0.5` matched lossless `12/12` pass/fail while lifting sampled Thinking-High median decode from `277.4 → 293.7 tok/s` (+5.9%). A **100% lossless** config (`configs/swarm-4x256k-nvfp4-lossless.json`) is included alongside it.

### 2. Real-World 4-Subagent Coding Swarm Validation (16-Minute Live Run)

Measured directly from Basalt server telemetry while an external orchestrator drove **4 live coding subagents simultaneously** over 16m 02s (`317,000` combined peak context tokens):

| Subagent Slot | Completed Turns | Tokens Generated | Peak Context | Warm Cache Hit | Median Warm TTFT | Peak Decode |
|---|---:|---:|---:|---:|---:|---:|
| **`s1`** | 27 | `88,112 tok` | **`119,415 tok`** | **99.70%** | **0.30 s** | **297.1 tok/s** *(208.4 @ 119K)* |
| **`s2`** | 18 | `58,198 tok` | `86,972 tok` | **99.53%** | **0.30 s** | `174.2 tok/s` |
| **`s3`** | 13 | `19,318 tok` | `46,640 tok` | **99.27%** | **0.40 s** | `89.5 tok/s` |
| **`s4`** | 24 | `32,296 tok` | `63,969 tok` | **97.21%** | **0.30 s** | `85.2 tok/s` |
| **Total** | **82 turns** | **`197,924 tok`** | **`317.0K` combined** | **99.07%** *(5.29M / 5.34M)* | **~0.30 s** | **236–241 tok/s** 4-way agg · **0.0% PCIe** |

- **Elastic KV + RAM/NVMe tiering fired cleanly in production:** idle 47K–87K subagents parked from VRAM to RAM in `122–345 ms` (`566–837 MiB`), a 23K checkpoint restored in `22.1 ms`, and `1.2 GiB` spilled cleanly to NVMe with zero warnings and `4.8 GiB` host RAM still available at completion.

### 3. Real-World A/B: Solo All-4 (`1×215K`) vs. 4-Way Swarm *(Same Config, Same 4 Coding Projects)*

To answer *"why tune 4 concurrent slots on one 12 GB GPU instead of running 1 agent sequentially?"*, we ran the exact same 4-module coding suite (**MiniKV + Rate Limiter + MiniQuery + Unified Diff Patcher**) twice against the identical live `s28` server: once in a single sequential session (`Solo All-4`), and once split across 4 parallel isolated subagents (`4-Way Swarm`).

| Metric | Solo All-4 *(1 long session)* | 4-Way Swarm *(4 isolated slots)* |
|---|---:|---:|
| **Total wall clock** | **13m 11s** *(2m 50s faster total)* | `16m 02s` *(1st module done in **5m 22s**!)* |
| **Peak context** | **`215,081` tok** *(single slot)* | `317.0K` combined (`119K + 87K + 64K + 47K`) |
| **Model turns / tokens generated** | `43` turns / `180,877 tok` | **`82` turns / `197,924 tok`** *(deeper verification)* |
| **Warm cache hit** | **99.80%** *(5.63M / 5.64M tok)* | **99.07%** *(5.29M / 5.34M tok)* |
| **Median warm TTFT** | **0.20 s** *(even up to 215K!)* | **0.30 s** |
| **Decode speed** | **204.5 tok/s** med · **328.4** peak | **236–241 tok/s** 4-way agg · **297.1** solo tail |
| **Max PCIe stalls** | **0.0%** | **0.0%** |
| **Real bugs shipped (post-audit)** | `5` real bugs *(+ 2 convention diffs)* | **`3` real bugs** *(**40% fewer bugs**)* |

**Takeaway:**
- **Hardware throughput vs. context fatigue:** On a single memory-bandwidth-bound RTX 5070, Solo finished 2m 50s sooner overall because single-slot MoE decode gets full bandwidth and generated fewer verification tokens — but stuffing all 4 subsystems into a single `215K` window introduced context fatigue (`5` real bugs: transaction over-eviction, `capacity=nan`, Python `False == 0` query leak, spurious trailing newline in patcher).
- **Isolated 4-way swarm wins on code quality & time-to-first-deliverable:** Each subagent kept a fresh reasoning budget, wrote deeper self-tests (e.g., the swarm patcher ran 400 randomized GNU `diff`/`patch` cross-checks on its own), delivered the first module **2.5× sooner (`5m 22s`)**, and cut real bugs by **40% (`3` vs `5`)** — while the exact same config handled both the `215K` solo run and the `317K` 4-way swarm seamlessly.

### 4. Custom CUDA Kernel Patch (`patches/basalt-v0.7.1-nvfp4-swarm-kernels.patch`)

Stock Basalt v0.7.1 had three bottlenecks for 4×256K `--kv nvfp4` swarms on 12 GB GPUs:
1. **`nvfp4` disabled continuous batching (`kv_batch.hpp`):** slots took sequential solo turns (`4×` dense trunk & LM head bandwidth) instead of sharing one batched CUDA graph.
2. **12 GB 1-GPU batch windows throttled to 8 rows (`cache_size.cpp`):** `window_rows` dropped to `8` (`2` rows/slot across 4 slots, capping speculative `dl ≤ 2.0`) even though 1-GPU device-planned MoE supports **`16` rows** (`4` rows/slot) for only `+48 MiB` VRAM.
3. **`nvfp4` cold prefill fell back out of Tensor-Core block-union (`qsa_prompt_union.cu`):** leaving cold prefill at `~6.7K tok/s` instead of `int8`'s `~12K tok/s`.

Our 3-part patch (`15` files, `+387 / -133` lines) wires `qsa_dec_attn_seg_q4` (2 CTAs/SM NVFP4 segment decode), unlocks 16-row 1-GPU batch windows, and adds native NVFP4 (`MODE = 2`, 9× `cp16` / 144 B/row, `42 KB` smem keeping 2 CTAs/SM in `split_d_kernel`) to `qsa_prompt_union.cu` — eliminating the cold-prefill trade-off completely while boosting 4-way decode:

| Benchmark (`256K` ctx, `c=3584 MiB`) | Stock `v0.7.1` `int8` (`s30`) | Stock `v0.7.1` `k8v5` (`s31`) | Stock `v0.7.1` `nvfp4` (`s32`) | **Patched `k02` `k8v5`** | **Patched `k02` `nvfp4`** | Gain vs Stock `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|
| **Cold 4×46K Fan-Out Wall** | `17.59 s` | `25.28 s` | `30.01 s` | `23.90 s` | **`17.23–17.29 s`** | **`-42.5%` (`1.74×`)** |
| **Cold 46K Prefill Rate** | `11.5–12.3K/s` | `7.6–8.1K/s` | `6.57–6.77K/s` | `~8.3K/s` | **`11.6–12.2K/s`** *(peak `13.5K/s`)* | **`+80%`** *(beats `int8`!)* |
| **Warm 4×46K Turn-2 Eff. Agg** | `124.7 tok/s` | `127.7 tok/s` | `163.1 tok/s` | `136.3 tok/s` | **`172.7–186.2 tok/s`** | **`+14.2%`** *(`+49%` vs `int8`)* |
| **Warm 4×46K Turn-2 Pure Agg** | `157.8 tok/s` | `176.5 tok/s` | `205.4 tok/s` | **`242.6 tok/s`** | **`228.8–287.1 tok/s`** *(up to `94.6`/slot)* | **`+16–40%`** |
| **4×216K (`867K`) Load Wall** | *RAM OOM* | `115.74 s` *(swap 100%)* | `133.63 s` | — | **`~80.0 s`** (`11.1K/s` @ 216K!) | **`-40.1%` (`-53.6 s`)** |
| **4×216K (`867K`) Turn-2 TTFT / Dec** | — | `6.37 s` / `119.2` | `0.50 s` / `155.9` | — | **`0.41 s` / `146.5`** *(peak `197.3`, `5.2 GiB` RAM free)* | **`4/4` needles, `100%` hit** |

**Verification:**
- `qsa_seg_parity`: **100% bitwise** across NVFP4 (`S=1,2,5,8`), INT8, FP16.
- `qsa_prompt_attn_parity` (default cap 1280 + `BASALT_QSA_UNION_CAP=1` forcing 100% `split_d_kernel`): **`0` failures**, `0.00051–0.00068` of output scale vs FP64 (tighter than `int8`'s `0.00083–0.0011`), `3.36×–6.68×` kernel speedup over stock NVFP4 (`0.545 ms` vs `0.961 ms` `int8` at `ctx=1500`).
- `prefill_layout_test` (`900/900` NVFP4 cases), `kv_nvfp4_parity`, `qwen4exp_kv_batch_test`, `batch_window_test`, `batch_graph_memory_test`: **all passed**.
- End-to-end 12-task Thinking-High + dynamic GPU vision OCR: matches stock `int8` baseline (`8/12`, `3/3` uncensored, `12/12` TTL-LRU, `16/16` Protobuf, `3/3` SQL, `5/5` JSON, `3/3` Math, exact OCR in `1.58 s`) and sustains **`246.1 wall tok/s`** on 4-way 512-token concurrent generation.

**Build from Basalt v0.7.1 source:**
```bash
git clone --depth 1 --branch v0.7.1 https://github.com/jesdga95/basalt.git
cd basalt
git apply /path/to/qwen4-basalt-12gb-swarm/patches/basalt-v0.7.1-nvfp4-swarm-kernels.patch
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
ninja -C build basalt qsa_seg_parity qsa_prompt_attn_parity qwen4exp_kv_batch_test prefill_layout_test
```

### 5. Long-Uptime Production Validation (`4×256K` + `2×512K` Patched `k02`, ~15 Hours Total)

Measured directly from continuous production coding-agent workloads on the patched `nvfp4-swarm-kernels` binary:

| Live Production Run | Uptime | Turns | Prompt Tokens (Cached) | Output Generated | Peak Ctx | Median / Peak Decode | Median TTFT | Crashes / OOMs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4×256K` (`c=3584`)** | 6h 53m | `962` | `99.8M` (**`96.7%`**) | `1.31M tok` | `248,904` | `187.2` / **`357.5 tok/s`** | `0.40 s` | **`0`** |
| **`2×512K` (`c=2048`)** | 7h 50m | `560` | `70.9M` (**`97.5%`**) | `863K tok` | **`309,343`** | **`194.4`** / `352.2 tok/s` | **`0.30 s`** | **`0`** |

- **Why `2×512K` works so cleanly on 12 GB (`configs/longctx-2x512k-nvfp4.json`):** Qwen4-35B-A3B has native `1,048,576` context (no YaRN needed), and `2 × 512K` uses the exact same `1,048,576` total cell ceiling as `4 × 256K` while freeing 2 slots of fixed delta-net state (`+94` extra resident VRAM experts: `3,988 → 4,082` slots, `910,848` elastic VRAM KV cells). Overnight coding jobs climbed past `309K` context with zero compaction crashes while holding `194.4 tok/s` median and `0.30 s` TTFT.
- **Linux 32 GB host tuning for multi-day uptime:**
  - Use **`conversation-cache-mib: 2048`** (letting the `32 GiB` NVMe disk cache hold older parked threads, which survive restarts).
  - Use **`idle-unload: 1800`** instead of `idle-sleep` on 32 GB RAM hosts (`idle-sleep` refuses to suspend unless GPU state fits in free RAM with `8 GiB` to spare; `idle-unload` frees all `11.3 GiB` VRAM + `23 GiB` RAM after 30 min idle and auto-reloads in `~9 s` on the next request while keeping the `32 GiB` NVMe cache warm).
  - Set **`vm.swappiness=10`** (`sudo sysctl -w vm.swappiness=10`) so Linux evicts `.basalt` disk page cache before pushing Basalt's parked RAM caches to swap.

---

## The 4 Non-Obvious Discoveries

Why out-of-the-box settings either thrash the cache or silently refuse to park 4×256K conversations on a 12 GB GPU + 32 GB RAM machine:

### 1. `resident-budget-gib: 12.5` vs `auto` (`17.23 GiB`) — The Single Biggest Lever
On a 12 GB GPU + 29–32 GiB RAM host, Basalt's `auto` host-expert residency locks **`17.23 GiB`** of page-locked RAM because it holds **both** the `10.12 GiB` non-VRAM expert complement **and** a full `6.8 GiB` duplicate of the VRAM experts (for prefill lending). That leaves only `~2–3 GiB` free host RAM, which silently trips Basalt's conversation-cache RAM guard and disables parking at high context.

Sweeping `resident-budget-gib` revealed a sharp sweet spot:

| `resident-budget-gib` | Non-VRAM Experts in RAM | Lendable VRAM Backup | Solo Decode | 4×216K (`867K`) Cache / TTFT / Decode |
|---:|---|---|---:|---|
| `8.0` – `9.0` | Spills 659–1,281 experts to SSD | None | `230–238 tok/s` | `100%` / `0.42 s` / `123 tok/s` *(SSD spill)* |
| `10.5` | 100% in RAM (`0` SSD spill) | `36 / 4,112` slots *(starved!)* | `266.7 tok/s` | `100%` / `0.49 s` / `109 tok/s` |
| **`12.5`** *(sweet spot)* | **100% in RAM (`0` SSD spill)** | **`~2.4 GiB` lend backup** | **`338.5 tok/s`** | **`100%` / `0.40 s` / `160.3 tok/s`** (`4.5 GiB` RAM free) |
| `14.0` | 100% in RAM | `~3.9 GiB` | `323.6 tok/s` | `100%` / `0.33 s` (`3.44 s` tail; RAM floor hit!) |
| `auto` (`17.23`) | 100% in RAM | `6.8 GiB` *(full dup)* | `319.9 tok/s` | **`6.6%` / `32.19 s`** *(RAM guard refuses parking!)* |

### 2. `kv: "nvfp4"` + `max-running: 4` Unlocks 914K Elastic VRAM KV + 1.64 GiB Snapshots
- On `int8` KV, 12 GB VRAM holds `~551K` elastic KV tokens and each `216K` parked conversation snapshot is **`2.63 GiB`** — causing 4×216K to trip the RAM/swap watchdog.
- On **`nvfp4` KV**, the elastic VRAM pool expands to **`914,176` tokens** (`7.4 GiB` ceiling across 4 slots) and each `216K` snapshot drops to **`1.64 GiB`** — letting all 4 subagents stay parked in RAM + NVMe and restore in **`110–160 ms`** with `4/4` exact needle accuracy.
- **Honest trade-off (stock v0.7.1 vs patched):** On **stock v0.7.1**, cold uncached prefill on `nvfp4` is `~6.4–6.8K tok/s` vs `~11.5–12.3K tok/s` on `int8` (though warm multi-turn turns hit 99%+ cache). With our [`patches/basalt-v0.7.1-nvfp4-swarm-kernels.patch`](patches/basalt-v0.7.1-nvfp4-swarm-kernels.patch) Tensor-Core block-union NVFP4 kernel, cold `nvfp4` prefill jumps to **`11.6–12.2K tok/s` (peak `13.5K tok/s`, `11.1K tok/s` @ 216K)** — matching/beating `int8` with half the KV footprint! If you stay on stock binaries and run only 1–2 streams of one-shot cold prompts, use `configs/fast-prefill-2x256k-int8.json`.

### 3. The Conversation-Cache RAM Guard & `checkpoint-pool-mib: 1024`
- Basalt enforces `parking_floor = max(conversation-cache-min-free-mib, ram-reserve-mib + 1024)`. Leaving `ram-reserve-mib` at default `2048` forces a `3,072 MiB` floor that blocks parking even when `conversation-cache-min-free-mib` is lowered. Setting **`ram-reserve-mib: 1024`** + **`conversation-cache-min-free-mib: 1536`** drops the effective guard cleanly to `2,048 MiB`, unlocking both `6 GiB` RAM parking and `32 GiB` NVMe overflow (`conversation-cache-eviction: "value"`).
- Default `checkpoint-pool-mib: 4096` consumes ~`1.6–2.0 GiB` of extra pinned RAM, while cutting it to `384 MiB` starved multi-slot prefix checkpoints (`48–58%` cached). **`checkpoint-pool-mib: 1024`** preserves `99.9%` prefix caching while saving RAM.

### 4. Solo & Thinking-High Stack (Verified via A-B-A Controls)
- `drafter: "dflash2"` (`+108%` over no-draft, `+35%` over MTP)
- `suffix-draft: 0` (`+3.8%` short decode, `+6.3%` at 32K)
- `adapt-swaps: 48` (`+3.0%` short, `+5.4%` at 32K vs default `96`)
- `pool-workers: 8` (optimal on 12C dual-CCD Ryzen 9 7900X; `+3.2%` at 32K while freeing 3 cores)
- `vram-reserve-mib: 400` + `prefill-cpu-share: 0.3` + `vision: "dynamic"` (`0 MiB` standing VRAM; `1.47 s` GPU OCR on demand)

---

## Included Configurations

| Config File | Use Case | KV | Slots × Ctx | Exactness | Cold Prefill | Notes |
|---|---|---|---:|---|---:|---|
| [`configs/longctx-2x512k-nvfp4.json`](configs/longctx-2x512k-nvfp4.json) | **2-agent deep-context daily driver (recommended)** | `nvfp4` | **2 × 512K** | Exact greedy/JSON; `relaxed-drafting: 0.5` *(opt-in lossy)* | `~6.7K` stock / **`~12.1K` patched** | `4,082` VRAM experts, `911K` elastic KV, `idle-unload: 1800`, `c=2048` |
| [`configs/swarm-4x256k-nvfp4.json`](configs/swarm-4x256k-nvfp4.json) | **4-agent parallel swarm** | `nvfp4` | **4 × 256K** | Exact greedy/JSON; `relaxed-drafting: 0.5` *(opt-in lossy)* | `~6.7K` stock / **`~12.1K` patched** | `4×216K` (`867K`) in `~80 s` patched, `0.41 s` TTFT |
| [`configs/swarm-4x256k-nvfp4-lossless.json`](configs/swarm-4x256k-nvfp4-lossless.json) | **100% lossless 4-agent swarm** | `nvfp4` | **4 × 256K** | **100% bit-exact** | `~6.7K` stock / **`~12.1K` patched** | Strict lossless drafting |
| [`configs/fast-prefill-2x256k-int8.json`](configs/fast-prefill-2x256k-int8.json) | **Stock binary fast cold prefill** | `int8` | **2 × 256K** | **100% bit-exact** | **`~11.5–12.2K tok/s`** | Only needed if staying on unpatched stock v0.7.1 |

> **Compatibility:** All configs work with **any** `Qwen4-35B-A3B` NVFP4 Basalt v0.7+ pack (both the official [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) and abliterated packs such as [`SC117/Qwen4-35B-A3B-abliterated-Basalt`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt)).

---

## Quickstart

1. **Install [Basalt v0.7.1](https://github.com/jesdga95/basalt)** (Linux x64 CUDA 13 build) and download a `Qwen4-35B-A3B-NVFP4.basalt` pack (`~34.4 GB`).
2. **Copy a config** from `configs/` and replace `/path/to/...` with your model pack, `conv-cache` directory (on NVMe), and `qwen4.prof` path:
   ```bash
   cp configs/swarm-4x256k-nvfp4.json basalt-daily-driver.json
   mkdir -p /path/to/conv-cache
   ```
3. **Launch Basalt:**
   ```bash
   LD_LIBRARY_PATH=/path/to/cuda-13 \
     /path/to/basalt-v0.7.1-linux-x64/bin/basalt serve \
     --python /path/to/python3 \
     --config ./basalt-daily-driver.json
   ```
   Or install [`systemd/basalt-qwen4.service`](systemd/basalt-qwen4.service) as a user service (`~/.config/systemd/user/`).
4. **Reproduce the swarm benchmark** (with the server stopped so the GPU is idle):
   ```bash
   python3 bench/bench_swarm.py configs/swarm-4x256k-nvfp4.json my_run \
     --basalt-dir /path/to/basalt-v0.7.1-linux-x64 \
     --python-bin /path/to/python3 \
     --cuda-lib /path/to/cuda-13 \
     --model-pack /path/to/Qwen4-35B-A3B-NVFP4.basalt \
     --swarm-ctx 32000 --heavy-ctx 140000
   ```
   *(Note: `--swarm-ctx 32000` generates ~46K tokenized prompts per agent with the coding doc template; `--heavy-ctx 140000` generates ~216.8K tokenized prompts per agent = `867,145` combined tokens.)*

---

## Pinned Hardware & Software

- **GPU:** NVIDIA GeForce RTX 5070 12 GB (`12,227 MiB` VRAM, Blackwell `sm_120`, measured `560.4 GB/s` GDDR7, `70.4 TFLOP/s` FP16, `28.9 GB/s` PCIe H2D), Driver `620.70.06`, CUDA 13 libraries
- **CPU / RAM / Storage:** AMD Ryzen 9 7900X (12C/24T), `29 GiB` usable DDR5 (`56.6 GB/s` measured read), NVMe SSD (`WD PC SN560 1TB` / `2.8 GB/s` direct read)
- **OS:** Ubuntu 26.10, Linux `7.3.0-11-generic`
- **Engine:** `jesdga95/basalt` **`v0.7.1`** (`bin/basalt` SHA-256: `4362ea9a93ed1246f0ad0b50588070a95991645a9dc59c11f632fd87a1172f2c`)
- **Tested Model Packs:**
  - Swarm hill-climb (`Batches S1–S8`) & live run: `SC117/Qwen4-35B-A3B-abliterated-Basalt` (`rev 2b52525c9cf37fa8fd618a335158ed4f312aec0b`, SHA-256: `e61ae94815946348d8fa7bbf4de98b756c5b0bd681163989bdafa1ed3782a057`)
  - Solo v0.7.0 baseline & 256K qualification: `jesdga/Qwen4-35B-A3B-Basalt` (`rev 8d5b27684bcfd9c4`, SHA-256: `82d6bdee6ec49ecf`)

---

## Experiment Logs & Negative Results

Full A/B tables, rejected levers (e.g., why `--kv-resident`, `--ple-io ram`, `--vram-reserve-mib < 400`, `--checkpoint-pool-mib 384`, `--route-tail-skip 7`, and `int8` at `4×216K` were rejected), first-principles ceilings, and raw JSONL measurements live in:

- [`docs/PLAN.md`](docs/PLAN.md) — full experiment ledger (v0.7.0 solo, v0.7.1 deep hill-climb, Thinking-High quality gates, and Batches S1–S8 swarm runs)
- [`docs/THEORY.md`](docs/THEORY.md) — memory budget & bandwidth ceiling arithmetic
- [`docs/swarm_ledger.jsonl`](docs/swarm_ledger.jsonl) — raw 59-run JSONL output from `bench_swarm.py`
