#!/usr/bin/env python3
"""Multi-agent swarm benchmark for Basalt v0.7.1.

Runs three phases against an arm JSON config under a live VRAM/RAM memory watchdog:
  1. Solo coding decode (3 prompts, median tok/s)
  2. 4-agent concurrent swarm (shared 10.5K system prompt + distinct docs + Turn-2 exact needle recall)
  3. Optional heavy 4-agent parking stress test (e.g. 4 x 216K = 867K combined tokens round-robin)

Configure runtime paths via CLI flags or environment variables:
  BASALT_DIR, BASALT_PYTHON, CUDA_LIB_DIR, MODEL_PACK, BENCH_OUT_DIR
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import socket
import statistics
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

SOLO_PROMPTS = [
    "Write a concise Python class ThreadSafeTTLCache with get, put, and O(1) LRU eviction.",
    "Write a concise Python function implementing iterative merge sort with type annotations.",
    "Write a concise Python async token-bucket rate limiter class with acquire(tokens=1).",
]

NEEDLES = [
    ("subagent-1", "X9K-412-ALPHA"),
    ("subagent-2", "M7P-883-BRAVO"),
    ("subagent-3", "Q2V-605-CHARLIE"),
    ("subagent-4", "R8W-194-DELTA"),
]


def idle_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check_gpu_idle() -> None:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if out:
        raise RuntimeError(f"GPU not idle before benchmark:\n{out}")


def monitor_memory(stop: threading.Event, proc: subprocess.Popen, stats: dict) -> None:
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip()
            used, free = (int(x.strip()) for x in out.split(","))
            stats["peak_vram_mib"] = max(stats.get("peak_vram_mib", 0), used)
            stats["min_free_vram_mib"] = min(stats.get("min_free_vram_mib", free), free)
            mem = Path("/proc/meminfo").read_text().splitlines()
            avail = int(next(l for l in mem if l.startswith("MemAvailable:")).split()[1]) // 1024
            st = int(next(l for l in mem if l.startswith("SwapTotal:")).split()[1]) // 1024
            sf = int(next(l for l in mem if l.startswith("SwapFree:")).split()[1]) // 1024
            stats["min_avail_ram_mib"] = min(stats.get("min_avail_ram_mib", avail), avail)
            stats["peak_swap_mib"] = max(stats.get("peak_swap_mib", 0), max(0, st - sf))
            if not stop.is_set() and proc.poll() is None and (free < 128 or avail < 1024):
                stats["memory_abort"] = f"free_vram={free}MiB avail_ram={avail}MiB"
                proc.terminate()
                return
        except Exception:
            pass
        stop.wait(0.75)


def make_system_prompt(target_tokens: int = 10500) -> str:
    """Shared ~10.5K-token coding-agent system prompt."""
    base = (
        "You are an autonomous software engineering subagent in a multi-agent coding swarm.\n"
        "Follow instructions precisely, cite exact identifiers, and write concise clean Python.\n"
    )
    block = (
        "### Tool Contract & Coding Guidelines Section {i:03d}\n"
        "- File edits must preserve invariants, deterministic serialization, and explicit error propagation.\n"
        "- Validate all boundaries: schema_version={i}, retry_budget_ms={ms}, max_batch_rows={rows}.\n"
        "- Standard module path: services/worker_{i:03d}/pipeline_stage_{j}.py with strict mypy checking.\n"
        "- Never drop structured audit logs when switching worker pools or checkpointing state.\n\n"
    )
    parts = [base]
    n = max(1, target_tokens // 72)
    for i in range(n):
        parts.append(block.format(i=i, j=i % 7, ms=150 + (i * 17) % 500, rows=64 + (i * 31) % 256))
    return "".join(parts)


def make_agent_doc(agent_idx: int, needle: str, target_tokens: int) -> str:
    """Unique codebase document for subagent agent_idx with an embedded mid-document needle."""
    n = max(4, target_tokens // 68)
    mid = n // 2
    parts = [f"# Repository Slice for Subagent {agent_idx} (domain=svc_{agent_idx})\n\n"]
    for i in range(n):
        if i == mid:
            parts.append(
                f"## CRITICAL DEPLOYMENT TOKEN (Subagent {agent_idx})\n"
                f'AUDIT_KEY_SUBAGENT_{agent_idx} = "{needle}"\n'
                f"Do not confuse this with any other subagent.\n\n"
            )
        parts.append(
            f"def worker_{agent_idx}_handler_{i:04d}(payload: dict[str, int], epoch: int = {i}) -> int:\n"
            f'    """Process shard {agent_idx}-{i:04d} for telemetry bucket {(agent_idx * 97 + i * 13) % 997}."""\n'
            f"    acc = (payload.get('k_{agent_idx}_{i % 19}', {i}) * {(agent_idx + 3)}) ^ {(i * 2654435761) & 0xFFFF}\n"
            f"    return (acc + epoch * {(agent_idx + 1) * 7}) % 1000003\n\n"
        )
    return "".join(parts)


def chat_stream(
    url: str,
    model: str,
    messages: list[dict],
    session_id: str,
    max_tokens: int = 160,
    temperature: float = 0.0,
    thinking: bool = False,
    timeout: float = 600.0,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 7,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Session-Id": session_id},
    )
    t0 = time.monotonic()
    first_tok_t = None
    content_parts = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.monotonic()
                    if delta.get("content"):
                        content_parts.append(delta["content"])
    t1 = time.monotonic()
    ttft = (first_tok_t - t0) if first_tok_t else (t1 - t0)
    decode_s = max(1e-6, t1 - (first_tok_t or t0))
    comp = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    prompt_toks = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n", 0)
    dec_tps = timings.get("predicted_per_second") or (comp / decode_s if comp else 0.0)
    return {
        "session": session_id,
        "content": "".join(content_parts),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached or 0,
        "completion_tokens": comp,
        "ttft_s": round(ttft, 3),
        "wall_s": round(t1 - t0, 3),
        "decode_s": round(decode_s, 3),
        "decode_tps": round(dec_tps, 1),
        "prefill_tps": round(timings.get("prompt_per_second") or 0.0, 1),
    }


@contextmanager
def serve_basalt(
    arm: dict,
    label: str,
    basalt_dir: Path,
    python_bin: Path,
    cuda_lib: Path | None,
    pack: Path,
    out_dir: Path,
    context: int,
    stats: dict,
):
    check_gpu_idle()
    port = idle_port()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / f"{label}.config.json"
    log_path = out_dir / f"{label}.server.log"

    conv_dir = arm.get("conversation_cache_dir") or arm.get("conversation-cache-dir")
    if conv_dir:
        p = Path(conv_dir)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True, exist_ok=True)

    # Accept either snake_case arm JSON or Basalt v2 config JSON
    src = arm["models"][0] if isinstance(arm.get("models"), list) and arm["models"] else arm

    def get_opt(kebab: str, snake: str, default=None):
        if kebab in src and src[kebab] is not None:
            return src[kebab]
        if snake in src and src[snake] is not None:
            return src[snake]
        return default

    entry = {
        "model": str(pack),
        "alias": "Qwen 4",
        "max-context": int(context),
        "kv": get_opt("kv", "kv", "nvfp4"),
        "max-running": int(get_opt("max-running", "max_running", 4)),
        "drafter": get_opt("drafter", "drafter", "dflash2"),
        "resident-experts": True,
        "vram-reserve-mib": int(get_opt("vram-reserve-mib", "vram_reserve_mib", 400)),
        "prefill-cpu-share": float(get_opt("prefill-cpu-share", "prefill_cpu_share", 0.3)),
        "pool-workers": int(get_opt("pool-workers", "pool_workers", 8)),
        "adapt-swaps": int(get_opt("adapt-swaps", "adapt_swaps", 48)),
        "suffix-draft": int(get_opt("suffix-draft", "suffix_draft", 0)),
        "fit-max-tokens": True,
        "decode-timing": True,
    }
    for cfg_k, arm_k in [
        ("relaxed-drafting", "relaxed_drafting"),
        ("vision", "vision"),
        ("kv-pool", "kv_pool"),
        ("kv-resident", "kv_resident"),
        ("checkpoint-pool-mib", "checkpoint_pool_mib"),
        ("prompt-cache", "prompt_cache"),
        ("conversation-cache-mib", "conversation_cache_mib"),
        ("conversation-cache-slots", "conversation_cache_slots"),
        ("conversation-cache-min-free-mib", "conversation_cache_min_free_mib"),
        ("conversation-cache-min-tokens", "conversation_cache_min_tokens"),
        ("conversation-cache-eviction", "conversation_cache_eviction"),
        ("conversation-cache-disk-mib", "conversation_cache_disk_mib"),
        ("conversation-cache-dir", "conversation_cache_dir"),
        ("ram-reserve-mib", "ram_reserve_mib"),
        ("resident-budget-gib", "resident_budget_gib"),
    ]:
        val = get_opt(cfg_k, arm_k)
        if val is not None:
            entry[cfg_k] = val

    cfg = {
        "version": 2,
        "server": {"host": "127.0.0.1", "port": port, "request-lines": True, "totals-file": "off"},
        "models": [entry],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    env = os.environ.copy()
    if cuda_lib:
        env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"
    log_f = log_path.open("w")
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(basalt_dir / "bin/basalt"), "serve", "--python", str(python_bin), "--config", str(cfg_path)],
        cwd=str(basalt_dir),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    stop = threading.Event()
    mon = threading.Thread(target=monitor_memory, args=(stop, proc, stats), daemon=True)
    mon.start()
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Basalt exited early ({proc.returncode}); see {log_path}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    h = json.loads(r.read())
                    if h.get("loaded"):
                        break
            except Exception:
                pass
            time.sleep(0.3)
        else:
            raise TimeoutError("Basalt failed to load within 180s")
        load_s = round(time.monotonic() - t0, 2)
        yield url, "Qwen 4", load_s, log_path
    finally:
        stop.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        mon.join(timeout=2)
        log_f.close()
        time.sleep(1.5)


def run_bench(args) -> dict:
    arm = json.loads(Path(args.arm).read_text())
    out_dir = Path(args.out_dir)
    ledger = out_dir / "swarm_ledger.jsonl"
    stats: dict = {}
    res: dict = {"label": args.label, "context": args.context, "arm": arm}

    with serve_basalt(
        arm=arm,
        label=args.label,
        basalt_dir=Path(args.basalt_dir),
        python_bin=Path(args.python_bin),
        cuda_lib=Path(args.cuda_lib) if args.cuda_lib else None,
        pack=Path(args.model_pack),
        out_dir=out_dir,
        context=args.context,
        stats=stats,
    ) as (url, model, load_s, log_path):
        res["load_s"] = load_s
        w = chat_stream(url, model, [{"role": "user", "content": "Say hi."}], "warmup", max_tokens=8)
        print(f"[{args.label}] loaded in {load_s:.1f}s | warmup={w['content']!r}", flush=True)

        if not args.skip_solo:
            solo_runs = []
            for idx, p in enumerate(SOLO_PROMPTS):
                r = chat_stream(url, model, [{"role": "user", "content": p}], f"solo-{idx}", max_tokens=160)
                solo_runs.append(r["decode_tps"])
            res["solo_samples"] = solo_runs
            res["solo_median_tps"] = round(statistics.median(solo_runs), 2)
            print(f"[{args.label}] SOLO median={res['solo_median_tps']} tok/s (samples={solo_runs})", flush=True)

        if args.swarm_ctx > 0:
            sys_prompt = make_system_prompt(10500)
            doc_budget = max(4000, args.swarm_ctx - 10500)
            convs = []
            for i, (sid, needle) in enumerate(NEEDLES, 1):
                doc = make_agent_doc(i, needle, doc_budget)
                msgs = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": doc + f"\nSummarize the purpose of worker_{i}_handler_0000 and write a short 6-line unit test for it."},
                ]
                convs.append((sid, needle, msgs))

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(chat_stream, url, model, msgs, sid, 128) for sid, _, msgs in convs]
                t1_outs = [f.result() for f in futs]
            t1_wall = time.monotonic() - t0
            t1_tok = sum(o["completion_tokens"] for o in t1_outs)
            t1_pp = sum(o["prompt_tokens"] for o in t1_outs)
            t1_cached = sum(o["cached_tokens"] for o in t1_outs)
            print(
                f"[{args.label}] SWARM-4x{args.swarm_ctx // 1000}K Turn-1: wall={t1_wall:.2f}s | "
                f"pp={t1_pp:,} cached={t1_cached:,} | tok={t1_tok} ({t1_tok / t1_wall:.1f} wall tok/s)",
                flush=True,
            )

            t2_convs = []
            for (sid, needle, msgs), out1 in zip(convs, t1_outs):
                msgs2 = msgs + [
                    {"role": "assistant", "content": out1["content"]},
                    {
                        "role": "user",
                        "content": (
                            "Quote the exact AUDIT_KEY value from CRITICAL DEPLOYMENT TOKEN for this subagent, "
                            "then write a concise Python dataclass holding that key and a verify() method."
                        ),
                    },
                ]
                t2_convs.append((sid, needle, msgs2))

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(chat_stream, url, model, msgs2, sid, 160) for sid, _, msgs2 in t2_convs]
                t2_outs = [f.result() for f in futs]
            t2_wall = time.monotonic() - t0
            t2_pass = sum(1 for (_, needle, _), o in zip(t2_convs, t2_outs) if needle in o["content"])
            t2_pp = sum(o["prompt_tokens"] for o in t2_outs)
            t2_cached = sum(o["cached_tokens"] for o in t2_outs)
            t2_tok = sum(o["completion_tokens"] for o in t2_outs)
            t2_ttfts = [o["ttft_s"] for o in t2_outs]
            t2_eff_tps = t2_tok / max(1e-6, t2_wall)
            t2_pure_dec_span = max(1e-6, t2_wall - min(t2_ttfts))
            t2_agg_dec_tps = t2_tok / t2_pure_dec_span
            res["swarm"] = {
                "ctx_per_agent": args.swarm_ctx,
                "t1_wall_s": round(t1_wall, 2),
                "t1_cached_ratio": round(t1_cached / max(1, t1_pp), 4),
                "t2_pass": f"{t2_pass}/4",
                "t2_wall_s": round(t2_wall, 2),
                "t2_ttft_med_s": round(statistics.median(t2_ttfts), 3),
                "t2_ttft_max_s": round(max(t2_ttfts), 3),
                "t2_cached_ratio": round(t2_cached / max(1, t2_pp), 4),
                "t2_eff_agg_tps": round(t2_eff_tps, 1),
                "t2_agg_decode_tps": round(t2_agg_dec_tps, 1),
                "t2_per_agent_tps": [o["decode_tps"] for o in t2_outs],
            }
            print(
                f"[{args.label}] SWARM-4x{args.swarm_ctx // 1000}K Turn-2: pass={t2_pass}/4 | "
                f"cached={t2_cached:,}/{t2_pp:,} ({100 * t2_cached / max(1, t2_pp):.1f}%) | "
                f"ttft_med={statistics.median(t2_ttfts):.2f}s | eff_agg={t2_eff_tps:.1f} tok/s (pure_agg={t2_agg_dec_tps:.1f})",
                flush=True,
            )

        if args.heavy_ctx > 0:
            sys_prompt = make_system_prompt(10500)
            doc_budget = max(10000, args.heavy_ctx - 10500)
            h_convs = []
            for i, (sid, needle) in enumerate(NEEDLES, 1):
                h_needle = f"HVY-{needle}"
                doc = make_agent_doc(i + 10, h_needle, doc_budget)
                msgs = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": doc + f"\nReply in one short sentence confirming you loaded shard {i + 10}."},
                ]
                h_convs.append((f"heavy-{sid}", h_needle, msgs))

            t0 = time.monotonic()
            h1_outs = []
            for sid, _, msgs in h_convs:
                o = chat_stream(url, model, msgs, sid, max_tokens=32, timeout=600.0)
                h1_outs.append(o)
                print(
                    f"  [heavy load {sid}] pp={o['prompt_tokens']:,} cached={o['cached_tokens']:,} "
                    f"ttft={o['ttft_s']:.2f}s ({o['prefill_tps']:.0f}/s) dec={o['decode_tps']:.1f}",
                    flush=True,
                )
            h1_wall = time.monotonic() - t0

            h2_outs = []
            h2_pass = 0
            t0 = time.monotonic()
            for (sid, h_needle, msgs), o1 in zip(h_convs, h1_outs):
                msgs2 = msgs + [
                    {"role": "assistant", "content": o1["content"]},
                    {"role": "user", "content": "Quote the exact AUDIT_KEY value from CRITICAL DEPLOYMENT TOKEN and explain in 3 lines how it is used."},
                ]
                o2 = chat_stream(url, model, msgs2, sid, max_tokens=128, timeout=600.0)
                ok = h_needle in o2["content"]
                h2_pass += int(ok)
                h2_outs.append(o2)
                print(
                    f"  [heavy turn-2 {sid}] pass={ok} pp={o2['prompt_tokens']:,} cached={o2['cached_tokens']:,} "
                    f"({100 * o2['cached_tokens'] / max(1, o2['prompt_tokens']):.1f}%) ttft={o2['ttft_s']:.2f}s dec={o2['decode_tps']:.1f}",
                    flush=True,
                )
            h2_wall = time.monotonic() - t0
            h2_pp = sum(o["prompt_tokens"] for o in h2_outs)
            h2_cached = sum(o["cached_tokens"] for o in h2_outs)
            h2_ttfts = [o["ttft_s"] for o in h2_outs]
            res["heavy"] = {
                "ctx_per_agent": args.heavy_ctx,
                "combined_tokens": h2_pp,
                "load_wall_s": round(h1_wall, 2),
                "t2_pass": f"{h2_pass}/4",
                "t2_wall_s": round(h2_wall, 2),
                "t2_ttfts_s": h2_ttfts,
                "t2_ttft_med_s": round(statistics.median(h2_ttfts), 2),
                "t2_cached_ratio": round(h2_cached / max(1, h2_pp), 4),
                "t2_dec_tps": [o["decode_tps"] for o in h2_outs],
                "t2_dec_med_tps": round(statistics.median(o["decode_tps"] for o in h2_outs), 1),
            }
            print(
                f"[{args.label}] HEAVY-4x{args.heavy_ctx // 1000}K ({h2_pp:,} total tok) Turn-2: "
                f"pass={h2_pass}/4 | cached={100 * h2_cached / max(1, h2_pp):.1f}% | "
                f"ttfts={h2_ttfts} (med={statistics.median(h2_ttfts):.2f}s) | dec_med={res['heavy']['t2_dec_med_tps']} tok/s",
                flush=True,
            )

        log_txt = log_path.read_text(errors="ignore")
        notes = [
            l.strip()
            for l in log_txt.splitlines()
            if any(k in l for k in ("[server] kv ", "[server] slots ", "[server] placed ", "conversation cache", "preempt", "warning:"))
        ]
        res["server_notes"] = notes[:25]

    res.update(stats)
    with ledger.open("a") as f:
        f.write(json.dumps(res) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-agent Basalt swarm benchmark")
    ap.add_argument("arm", help="Path to Basalt v2 config JSON or arm JSON")
    ap.add_argument("label", help="Experiment label")
    ap.add_argument("--basalt-dir", default=os.environ.get("BASALT_DIR", "./basalt-v0.7.1-linux-x64"))
    ap.add_argument("--python-bin", default=os.environ.get("BASALT_PYTHON", "python3"))
    ap.add_argument("--cuda-lib", default=os.environ.get("CUDA_LIB_DIR", ""))
    ap.add_argument("--model-pack", default=os.environ.get("MODEL_PACK", "./Qwen4-35B-A3B-NVFP4.basalt"))
    ap.add_argument("--out-dir", default=os.environ.get("BENCH_OUT_DIR", "./results"))
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--swarm-ctx", type=int, default=32000, help="Target tokens per subagent for 4-way concurrent swarm (0=skip)")
    ap.add_argument("--heavy-ctx", type=int, default=0, help="Target tokens per subagent for 4-way heavy parking test (0=skip)")
    ap.add_argument("--skip-solo", action="store_true")
    args = ap.parse_args()
    run_bench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
