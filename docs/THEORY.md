# Basalt v0.7.0 (`Qwen4-35B-A3B-NVFP4.basalt`) — Inference Ceilings & Memory Budget (RTX 5070 12 GB Test Rig)

## 1. Pinned Hardware (RTX 5070 12 GB Test Rig)
- **GPU:** NVIDIA GeForce RTX 5070 12 GB (`sm_120`, Blackwell native FP4 Tensor Cores + TMA), `12,227 MiB` total VRAM, `~11,138 MiB` free with Linux desktop active (`~695 MiB` desktop + context).
  - Measured GDDR7 bandwidth: **560.38 GB/s** (256 MiB copy R+W, 83% of 672 GB/s spec).
  - Measured FP16 GEMM: **70.36 TFLOP/s** (`8192²`) → theoretical Blackwell FP4 Tensor Core throughput **~280+ TFLOP/s** (`4×` FP16 peak).
  - Measured PCIe H2D staging: **26.8–28.9 GB/s**.
- **CPU & System RAM:** AMD Ryzen 9 7900X (12C/24T, AVX-512/VNNI/BF16), **29 GiB** DDR5 RAM (`~27 GiB` available idle), measured **56.58 GB/s** DDR5 read at 12 threads.
- **Storage (NVMe SSD):** NVMe SSD (`518 GB` free), **2.8 GB/s** direct read.

## 2. Pinned Engine & Model Pack
- **Engine:** `jesdga95/basalt` **v0.7.0** (`basalt-v0.7.0-linux-x64.tar.gz`, SHA-256 `a07e227d5be05c4e...`), CUDA 13.0 (`sm_120`), linked against verified `libcudart.so.13` / `libcublas.so.13` / `libcublasLt.so.13`.
- **Pack:** `jesdga/Qwen4-35B-A3B-Basalt` (`rev 8d5b27684bcfd9c4...`), `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, SHA-256 `82d6bdee6ec49ecf...`):
  - **Architecture:** Qwen4-35B-A3B (`qwen4exp`, 40 layers: 30 Gated DeltaNet + 10 QSA sparse attention, `H = 2048`, `FF = 512`, `256` routed experts/layer = `10,240` experts, top-8 active + 1 shared expert, 1M native context).
  - **Quantization:** Calibrated **NVFP4** routed experts (GPTQ error-feedback weighted scales; **97.63% top-1 BF16 agreement on code**, **97.76% reasoning**, **93.71% overall**), **INT8** dense projections & output head, **FP8** hyper-connections, **IQ4_NL** PLE n-gram table (`~11.5 GB`, NVMe direct by default), built-in **RadixArk DFlash 2** block drafter (7-token parallel block), MTP drafter, and dynamic vision tower.
  - **Note on alignment:** This prebuilt pack uses the official `Qwen/Qwen4-35B-A3B` weights (not abliterated; abliterated would require converting an abliterated Qwen4 checkpoint via `tools/convert/convert.py`).

## 3. Memory Budget (12 GB VRAM + 29 GiB RAM)

### 3.1 Routed Experts & Base GPU Footprint
- **Per-expert NVFP4 size** (`E2M1` + `UE4M3` per 16 vals = `4.5 bpw = 0.5625 B/w`):
  - `3 × 2048 × 512 × 0.5625 B = 1,769,472 B` (**`1.77 MB` / `1.688 MiB`** per expert).
  - Total routed experts (`10,240`): **`18.12 GB` (`16.88 GiB`)** — nearly identical to Strata Balanced (`18.20 GiB`)!
- **Base GPU footprint (before KV & expert cache):**
  - INT8 dense trunk (`~1.9 GiB`) + INT8 LM head (`~0.48 GiB`) + FP8 HC / BF16 routers (`~0.25 GiB`) + DFlash2 (`~0.50 GiB`) + CUDA context/graphs (`~0.35 GiB`) ≈ **`~3.5 GiB`**.
- **KV cache (10 QSA layers + indexer):**
  - **128K (`131,072`):** `int8` ≈ **`1.45 GiB`**, `k8v4` ≈ **`1.12 GiB`**, `q4_0` ≈ **`0.86 GiB`**.
  - **256K (`262,144`):** `int8` ≈ **`2.89 GiB`**, `k8v4` ≈ **`2.24 GiB`**, `q4_0` ≈ **`1.72 GiB`**.
- **VRAM expert cache (`11.14 GiB` free with desktop):**
  - At `128K`, `int8`, `res=700`: `~5.5 GiB` → **`~3,250` slots (`~32%` of all 10,240 experts)**.
  - At `128K`, `q4_0`, `res=300`: **`~6.5 GiB` → `~3,850` slots (`~38%` of all 10,240 experts!)**.
  - At `256K`, `q4_0`, `res=300`: **`~5.6 GiB` → `~3,300` slots (`~32%` of all 10,240 experts!)**.

### 3.2 Host RAM Budget (`29 GiB` total, `~27 GiB` available)
- Remaining experts in pinned RAM (`--resident-experts`, on by default): `16.88 - 5.5 = 11.4 GiB` (down to **`~10.4 GiB`** with `q4_0` + `res=300`) — **100% page-locked with ~10+ GiB RAM to spare, zero SSD expert spill!**
- `--ple-io ram` probe: if `IQ4_NL` PLE table is `~11.5 GiB` and `--checkpoint-pool-mib 512`, `10.4 + 11.5 + 2.5 ≈ 24.4 GiB` — tight on 29 GiB RAM; will verify exact PLE section size and test only if headroom stays > `2 GiB` with 0 swap!

## 4. First-Principles Throughput Ceilings

### 4.1 Decode Bandwidth Floor (1 token, no speculation)
- **Routed MoE:** `40 × 8 = 320 experts/tok × 1.77 MB = 566 MB/tok` (`42%` less expert traffic per token than Qwen3.8-Flash-Next's `982 MB/tok`!).
  - At `35–38%` VRAM coverage + every-window adaptive swaps (`--adapt-every 1`), expected Zipf VRAM hit rate = **`~68–78%`**.
  - VRAM experts (`~230 × 1.77 MB = 407 MB` @ `560.4 GB/s`): **`0.73 ms`**.
  - Host RAM misses (`~90 × 1.77 MB = 159 MB`) across parallel **PCIe (`28.9 GB/s`) + 12C AVX-512 DDR5 (`56.6 GB/s`)** (`~55–65 GB/s` effective): **`2.4–2.9 ms`**.
- **Non-MoE GPU work:** `~2.5 GB` INT8 trunk/head + `0.13 GB` GDN + `0.04 GB` KV @ `560.4 GB/s` = **`4.76 ms`** bandwidth floor (`~6.5–7.5 ms` practical).
- **Non-speculative decode ceiling:**
  - Ideal bandwidth floor: `4.76 + 0.73 + 2.4 = 7.9 ms` (**`~126 tok/s`**).
  - Practical non-speculative floor: `~10–12 ms` (**`~83–100 tok/s`**).

### 4.2 Speculative Decoding Multiplier (DFlash 2 — 7-token parallel block)
- DFlash 2 drafts 7 tokens in a single parallel pass (`~1–2 ms` on `sm_120`) and amortizes the `~2.5 GB` INT8 dense/head + VRAM experts cleanly across the verify block:
  - **Practical coding/structured ceiling on RTX 5070 12 GB:** **`~130–220 tok/s`**!
  - **Practical chat/thinking ceiling:** **`~95–150 tok/s`**!
  - Compare with RTX 5060 Ti 16 GB reported numbers (`172 tok/s` chat, `334 tok/s` structured): RTX 5070 has **+50% GDDR7 bandwidth** (`672` vs `448 GB/s`) which speeds up the dense trunk & VRAM experts, traded off against ~4 GB fewer VRAM expert slots (~15–20% more host misses).

### 4.3 Prefill Ceiling (Blackwell FP4 Tensor Cores + 12C CPU Share)
- For prompts >= 1,024 tokens, Basalt runs routed experts in native **Blackwell FP4 Tensor Cores** AND shares streamed host experts with our 12-core CPU (`--prefill-cpu-share 0.6`).
- Host expert streaming per chunk (`~10.5 GB` @ `~55–65 GB/s` parallel PCIe+CPU) ≈ `0.17–0.20 s` per chunk; at `chunk = 16384–32768`, 32K prompt takes only `1–2` chunks (`< 0.5 s` host streaming) + FP4 compute (`~3–6 s`) → **practical 32K prefill ceiling `~5,000–9,000+ tok/s`** (`~3.5–6.5 s` for 32K — **2–3.5× faster than Strata Qwen4's `12.4 s`**!).
