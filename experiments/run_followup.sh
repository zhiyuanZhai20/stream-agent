#!/bin/bash
# Follow-up runs launched after main_ds grid completes. Uses --resume
# against main_ds.csv so that langgraph_interrupt, new revision types,
# and agent-agnostic subsets are appended instead of overwriting.

set -e

# Set DEEPSEEK_API_KEY and DASHSCOPE_API_KEY in .env or your shell before running.
: "${DEEPSEEK_API_KEY:?DEEPSEEK_API_KEY not set}"
: "${DASHSCOPE_API_KEY:?DASHSCOPE_API_KEY not set}"

export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export OPENAI_BASE_URL="https://api.deepseek.com"

PY=C:/Users/10602/.conda/envs/research/python.exe

echo "=== [A] langgraph_interrupt on main-grid conditions ==="
$PY -u -m experiments.run_main_real_parallel \
  --provider openai --judge_provider openai \
  --agent_model deepseek-chat --judge_model deepseek-chat \
  --workers 8 --seeds 3 --judge_runs 3 --max_steps 50 \
  --methods langgraph_interrupt \
  --scenarios event_planning travel report \
  --rhos 0.25 0.5 0.75 1.0 \
  --revs additive restrictive substitutive \
  --resume \
  --out results/main_ds.csv --jsonl results/main_ds.jsonl

echo "=== [B] new revision types (cancellation, priority_shift) ==="
$PY -u -m experiments.run_main_real_parallel \
  --provider openai --judge_provider openai \
  --agent_model deepseek-chat --judge_model deepseek-chat \
  --workers 8 --seeds 3 --judge_runs 3 --max_steps 50 \
  --methods absorber full_restart naive ignore checkpoint5 oracle langgraph_interrupt \
  --scenarios event_planning travel report \
  --rhos 0.25 0.5 \
  --revs cancellation priority_shift \
  --out results/newrev_ds.csv --jsonl results/newrev_ds.jsonl

echo "=== [C] agent-agnostic: Qwen-max on small grid ==="
export OPENAI_API_KEY="$DASHSCOPE_API_KEY"
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
$PY -u -m experiments.run_main_real_parallel \
  --provider openai --judge_provider openai \
  --agent_model qwen-max --judge_model qwen-max \
  --workers 6 --seeds 3 --judge_runs 3 --max_steps 50 \
  --methods absorber full_restart naive ignore \
  --scenarios event_planning travel \
  --rhos 0.25 0.5 \
  --revs substitutive additive \
  --out results/agentagnostic_qwenmax.csv --jsonl results/agentagnostic_qwenmax.jsonl

echo "=== [D] stats + figures ==="
export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export OPENAI_BASE_URL="https://api.deepseek.com"
$PY -u -m experiments.stats_tests
$PY -u -m experiments.make_figures_v4
$PY -u -m experiments.make_theory_figures

echo "=== ALL FOLLOW-UP DONE ==="
