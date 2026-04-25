"""Parallel real-LLM main experiment.

Uses ThreadPoolExecutor to run N_WORKERS conditions concurrently. Each
worker owns its own agent-LLM client + shares a judge client. Results
are appended to the CSV as each run finishes (thread-safe via a lock).

With N_WORKERS=8 and ~45 s per run, 432 runs complete in ~40 min vs.
5 hours serially. Cost is unchanged (same total API tokens).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from stream_agent.llm import AnthropicLLM, OpenAICompatLLM
from streambench import REVISION_TYPES, RHO_LEVELS, SCENARIOS
from streambench.llm_judge import LLMJudge

from experiments.runner import METHODS, run_one


def _write_row(csv_path: Path, jsonl_path: Path, row: dict, lock: threading.Lock,
               header_written: list[bool]) -> None:
    with lock:
        mode = "a" if header_written[0] else "w"
        with csv_path.open(mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not header_written[0]:
                writer.writeheader()
                header_written[0] = True
            writer.writerow(row)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8,
                    help="Number of concurrent runs.")
    ap.add_argument("--provider", default="anthropic",
                    choices=["anthropic", "openai"])
    ap.add_argument("--judge_provider", default="anthropic",
                    choices=["anthropic", "openai"])
    ap.add_argument("--agent_model", default="claude-haiku-4-5")
    ap.add_argument("--judge_model", default="claude-haiku-4-5")
    ap.add_argument("--agent_temperature", type=float, default=0.2)
    ap.add_argument("--judge_runs", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=20)
    ap.add_argument("--out", default="results/main_real.csv")
    ap.add_argument("--jsonl", default="results/main_real.jsonl")
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--rhos", nargs="*", type=float, default=None)
    ap.add_argument("--revs", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="Skip conditions already present in --out CSV and append new ones.")
    ap.add_argument("--compat_provider", default=None,
                    choices=[None, "anthropic", "openai"],
                    help="LLM provider for Absorber's compatibility check. "
                         "Default: reuse agent provider (no decoupling).")
    ap.add_argument("--compat_model", default=None,
                    help="Model for compatibility check. Requires --compat_provider.")
    ap.add_argument("--compat_api_key", default=None,
                    help="API key for compat LLM (if different from agent's env var).")
    ap.add_argument("--compat_base_url", default=None,
                    help="Base URL for compat LLM (for OpenAI-compat endpoints).")
    args = ap.parse_args()

    if args.provider == "openai" or args.judge_provider == "openai":
        assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY must be set."
    if args.provider == "anthropic" or args.judge_provider == "anthropic":
        assert os.environ.get("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY must be set."

    out_csv = Path(args.out); out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.jsonl)

    done_keys: set[tuple] = set()
    if args.resume and out_csv.exists():
        import pandas as pd
        try:
            prior = pd.read_csv(out_csv)
            for _, r in prior.iterrows():
                done_keys.add((
                    r["scenario"], float(r["rho"]), r["revision_type"],
                    r["method"], int(r["seed"]),
                ))
            print(f"resuming: {len(done_keys)} rows already present in {out_csv}")
            header_written = [True]  # preserve existing header
        except Exception as e:
            print(f"failed to resume ({e}); starting fresh")
            out_csv.unlink(missing_ok=True)
            out_jsonl.unlink(missing_ok=True)
            header_written = [False]
    else:
        if out_csv.exists(): out_csv.unlink()
        if out_jsonl.exists(): out_jsonl.unlink()
        header_written = [False]
    write_lock = threading.Lock()

    scenarios = args.scenarios or list(SCENARIOS.keys())
    rhos = args.rhos or list(RHO_LEVELS)
    revs = args.revs or list(REVISION_TYPES)
    methods = args.methods or list(METHODS.keys())

    # Shared judge instance (the SDK is thread-safe for requests).
    judge = LLMJudge(
        model=args.judge_model,
        n_runs=args.judge_runs,
        provider=args.judge_provider,
    )

    def _make_agent_llm():
        if args.provider == "anthropic":
            return AnthropicLLM(model=args.agent_model, temperature=args.agent_temperature)
        return OpenAICompatLLM(model=args.agent_model, temperature=args.agent_temperature)

    compat_llm_factory = None
    if args.compat_provider is not None:
        assert args.compat_model, "--compat_model required when --compat_provider is set"
        def _make_compat_llm():
            if args.compat_provider == "anthropic":
                return AnthropicLLM(model=args.compat_model, temperature=args.agent_temperature)
            return OpenAICompatLLM(
                model=args.compat_model,
                temperature=args.agent_temperature,
                api_key=args.compat_api_key,
                base_url=args.compat_base_url,
            )
        compat_llm_factory = _make_compat_llm

    # Build the condition list.
    conditions = []
    skipped = 0
    for scenario_name in scenarios:
        for rho in rhos:
            for rev in revs:
                for method_name in methods:
                    for seed in range(args.seeds):
                        key = (scenario_name, float(rho), rev, method_name, seed)
                        if key in done_keys:
                            skipped += 1
                            continue
                        conditions.append({
                            "scenario_name": scenario_name,
                            "rho_level": rho,
                            "revision_type": rev,
                            "method_name": method_name,
                            "seed": seed,
                        })
    total = len(conditions)
    if skipped:
        print(f"skipped {skipped} already-done conditions (resume mode)")
    print(f"Dispatching {total} runs with {args.workers} workers")
    print(f"  agent:  {args.provider} / {args.agent_model}")
    print(f"  judge:  {args.judge_provider} / {args.judge_model}")

    t_start = time.time()
    done = 0
    done_lock = threading.Lock()
    totals = {"agent_tok": 0, "judge_tok": 0}

    def _worker(cond: dict) -> dict:
        res = run_one(
            max_steps=args.max_steps,
            llm_factory=_make_agent_llm,
            compat_llm_factory=compat_llm_factory,
            judge=judge,
            agent_llm_kind="real",
            **cond,
        )
        res["agent_model"] = args.agent_model
        res["judge_model"] = args.judge_model
        return res

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_worker, c) for c in conditions]
        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception as e:
                print(f"RUN FAILED: {e}")
                continue
            _write_row(out_csv, out_jsonl, res, write_lock, header_written)
            with done_lock:
                done += 1
                totals["agent_tok"] += res.get("real_tokens", 0)
                totals["judge_tok"] += res.get("judge_tokens", 0)
                elapsed = time.time() - t_start
                eta = elapsed / done * (total - done) if done else 0
                if done % 4 == 0 or done == total:
                    print(
                        f"[{done}/{total}] "
                        f"{res['scenario']:14s} ρ={res['rho']:.2f} "
                        f"{res['revision_type']:12s} {res['method']:12s} "
                        f"s={res['seed']} Q={res['quality']:.2f} "
                        f"waste={res['wasted_steps']} tok={res['real_tokens']} "
                        f"elapsed={elapsed:6.1f}s eta={eta/60:5.1f}m"
                    )

    elapsed = time.time() - t_start
    print()
    print(f"DONE: {done} runs in {elapsed/60:.1f} min ({elapsed/done:.1f} s/run wall-clock)")
    print(f"  agent tokens:  {totals['agent_tok']:,}")
    print(f"  judge tokens:  {totals['judge_tok']:,}")
    print(f"wrote {out_csv} and {out_jsonl}")


if __name__ == "__main__":
    main()
