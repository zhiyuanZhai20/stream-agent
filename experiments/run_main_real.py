"""Main experimental grid with REAL LLM backend + REAL LLM-as-judge.

Grid: 3 scenarios × 4 rho × 3 revision types × 4 methods × N seeds.
Default N=3 (= 432 runs) as suggested by the user.

Each run consumes:
  * ~6-12 agent LLM calls (one per step)
  * ~0-5 Absorber compat-check calls (only for the Absorber method)
  * 3 judge calls (for the averaged quality score)

Total: ~5-10k API calls for 432 runs. With gpt-4o-mini at $0.15 / $0.60
per 1M input / output tokens, the expected cost is a few US dollars.

The script writes (incrementally) a CSV and JSONL so a mid-run crash
does not lose data.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

from stream_agent.llm import AnthropicLLM, OpenAICompatLLM
from streambench import REVISION_TYPES, RHO_LEVELS, SCENARIOS
from streambench.llm_judge import LLMJudge

from experiments.runner import METHODS, run_one


def _append_row(csv_path: Path, jsonl_path: Path, row: dict, header_written: list[bool]) -> None:
    # CSV: write header on first row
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
    ap.add_argument("--provider", default="anthropic",
                    choices=["anthropic", "openai"],
                    help="Which LLM provider the agent uses.")
    ap.add_argument("--judge_provider", default="anthropic",
                    choices=["anthropic", "openai"],
                    help="Which LLM provider the judge uses.")
    ap.add_argument("--agent_model", default="claude-haiku-4-5",
                    help="Model name for the agent.")
    ap.add_argument("--judge_model", default="claude-haiku-4-5",
                    help="Model name for the quality judge.")
    ap.add_argument("--agent_temperature", type=float, default=0.2)
    ap.add_argument("--judge_runs", type=int, default=3,
                    help="Number of judge evaluations per run (averaged).")
    ap.add_argument("--max_steps", type=int, default=25)
    ap.add_argument("--out", default="results/main_real.csv")
    ap.add_argument("--jsonl", default="results/main_real.jsonl")
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional cap on total runs (0 = full grid).")
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help="Optional subset of scenarios to run.")
    ap.add_argument("--rhos", nargs="*", type=float, default=None,
                    help="Optional subset of rho levels.")
    ap.add_argument("--revs", nargs="*", default=None,
                    help="Optional subset of revision types.")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="Optional subset of methods.")
    args = ap.parse_args()

    if args.provider == "openai" or args.judge_provider == "openai":
        assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY must be set."
    if args.provider == "anthropic" or args.judge_provider == "anthropic":
        assert os.environ.get("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY must be set."

    out_csv = Path(args.out); out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.jsonl)
    # Reset target files so re-runs start clean.
    if out_csv.exists(): out_csv.unlink()
    if out_jsonl.exists(): out_jsonl.unlink()
    header_written = [False]

    scenarios = args.scenarios or list(SCENARIOS.keys())
    rhos = args.rhos or list(RHO_LEVELS)
    revs = args.revs or list(REVISION_TYPES)
    methods = args.methods or list(METHODS.keys())

    judge = LLMJudge(
        model=args.judge_model,
        n_runs=args.judge_runs,
        provider=args.judge_provider,
    )

    def _make_agent_llm():
        if args.provider == "anthropic":
            return AnthropicLLM(model=args.agent_model, temperature=args.agent_temperature)
        return OpenAICompatLLM(model=args.agent_model, temperature=args.agent_temperature)

    total_planned = len(scenarios) * len(rhos) * len(revs) * len(methods) * args.seeds
    if args.limit:
        total_planned = min(total_planned, args.limit)

    # Running tallies for in-flight cost estimation.
    total_agent_tokens = 0
    total_judge_tokens = 0
    done = 0
    t_start = time.time()

    for scenario_name in scenarios:
        for rho in rhos:
            for rev in revs:
                for method_name in methods:
                    for seed in range(args.seeds):
                        if args.limit and done >= args.limit:
                            break
                        res = run_one(
                            scenario_name=scenario_name,
                            rho_level=rho,
                            revision_type=rev,
                            method_name=method_name,
                            seed=seed,
                            max_steps=args.max_steps,
                            llm_factory=_make_agent_llm,
                            judge=judge,
                            agent_llm_kind="real",
                        )
                        total_agent_tokens += res["real_tokens"]
                        total_judge_tokens += res["judge_tokens"]
                        res["agent_model"] = args.agent_model
                        res["judge_model"] = args.judge_model
                        _append_row(out_csv, out_jsonl, res, header_written)
                        done += 1

                        # Progress / cost estimate (gpt-4o-mini rates).
                        in_tok = judge.total_input_tokens  # judge uses only input+output
                        out_tok = judge.total_output_tokens
                        elapsed = time.time() - t_start
                        eta = elapsed / done * (total_planned - done) if done else 0
                        print(
                            f"[{done}/{total_planned}] "
                            f"{scenario_name:16s} ρ={rho:.2f} {rev:12s} "
                            f"{method_name:12s} s={seed} "
                            f"Q={res['quality']:.2f} "
                            f"waste={res['wasted_steps']} "
                            f"tok={res['real_tokens']} "
                            f"calls={res['llm_calls']} "
                            f"elapsed={elapsed:6.1f}s eta={eta/60:5.1f}m"
                        )

    elapsed = time.time() - t_start
    print()
    print(f"DONE: {done} runs in {elapsed/60:.1f} min")
    print(f"  agent tokens:  input+output = {total_agent_tokens}")
    print(f"  judge tokens:  input+output = {total_judge_tokens}")
    print(f"  combined = {total_agent_tokens + total_judge_tokens}")
    print(f"wrote {out_csv} and {out_jsonl}")


if __name__ == "__main__":
    main()
