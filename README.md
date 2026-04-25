# Revisable by Design: A Theory of Streaming LLM Agent Execution

Reference implementation and experiments for the paper *Revisable by Design: A Theory of Streaming LLM Agent Execution* (Zhai, Li, Wang).

Current LLM agents treat execution as a transaction: the user submits a request, the agent works in isolation, and only upon completion does the dialogue resume. This repository accompanies a paper that rejects that assumption and proposes the **stream paradigm**, in which agent execution and user intervention are concurrent processes sharing a bidirectional channel. The core algorithmic contribution is the **Revision Absorber**, a reactive method based on the *Earliest-Conflict Rollback* rule that absorbs mid-execution revisions while wasting an order of magnitude fewer steps than a brute-force full restart.

## Layout

| Path | What it contains |
|---|---|
| [`stream_agent/`](stream_agent/) | Core runtime: ReAct agent, event types, state model, tool registry, four revision-handling methods (Absorber, Full-Restart, Naive, Ignore) |
| [`streambench/`](streambench/) | Benchmark harness: three scenarios (event planning, travel, report), simulated tools with reversibility classes, LLM-as-judge |
| [`experiments/`](experiments/) | Run scripts and figure/table generators that produce every plot in the paper |
| [`results/`](results/) | Canonical CSVs and rendered figures that back each table and figure in the paper. Per-run JSONL logs are git-ignored; regenerate them via the run scripts |
| [`dist/neurips_work/`](dist/neurips_work/) | NeurIPS 2026 submission LaTeX (anonymous, with checklist) |
| [`dist/arxiv_preprint/`](dist/arxiv_preprint/) | arXiv preprint version (de-anonymized, no checklist, no NeurIPS branding) |
| [`REPORT.md`](REPORT.md) | Self-contained experimental report covering all 9,003 controlled runs |

## Quick start

```bash
pip install -r requirements.txt
python demo.py              # 30-second toy run with the deterministic MockLLM backend
```

Reproducing the headline figure (DeepSeek-V3 main grid, ~1,000 runs) requires a `DEEPSEEK_API_KEY` in `.env` and several hours of wall time:

```bash
export DEEPSEEK_API_KEY=sk-...
python -m experiments.run_main_real_parallel --backend deepseek --n_seeds 2
python -m experiments.make_figures_v5     # writes results/figures/
python -m experiments.make_figures_v6     # writes results/figures/ (per-scenario, case study)
```

The figure scripts read CSVs from `results/` and write PDFs/PNGs to `results/figures/`.

## The reversibility taxonomy at a glance

Every agent action is classified as one of:

- **I (Idempotent)** — read-only or commutative; rollback is a no-op (e.g., `search_venue`)
- **R (Reversible)** — has an explicit inverse (e.g., draft writes that can be deleted)
- **K (Compensable)** — externally observable but a compensating action exists (e.g., `cancel_booking` undoes `book_venue`)
- **X (Irreversible)** — no compensation possible (e.g., `make_payment` once funds clear)

The reversibility ratio ρ(T) = |I ∪ R| / |T| is a property of the action space. Proposition 1 in the paper proves the unavoidable adaptation cost is monotonic in ρ — a structural lower bound that no algorithm, including the Absorber, can escape.

## Citation

```bibtex
@misc{zhai2026revisable,
  title  = {Revisable by Design: A Theory of Streaming {LLM} Agent Execution},
  author = {Zhai, Zhiyuan and Li, Ming and Wang, Xin},
  year   = {2026},
  note   = {Preprint}
}
```

## License

TBD — pending author decision.
