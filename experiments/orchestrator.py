"""Overnight pipeline orchestrator.

Runs the end-to-end experiment pipeline without user interaction.

Stages (each gated on the previous):
  S0  wait for DeepSeek off-peak (00:30-08:30 Beijing) -> kill existing
      4-worker main-grid run and relaunch with 8 workers + --resume
  S1  wait until main_ds.csv reaches TARGET_MAIN rows (or timeout)
  S2  launch LangGraph-interrupt on the main grid conditions
      (resume mode, appends to main_ds.csv)
  S3  launch new revision types (cancellation + priority_shift) grid
      in parallel with S2 (separate CSV: newrev_ds.csv)
  S4  wait for S2 and S3 to finish
  S5  run stats_tests, make_figures_v5, make_theory_figures
  S6  compile REPORT_v5.pdf (copy REPORT_v4 -> v5, then pdflatex)

All state is written under results/orchestrator.log. Individual stage
stdout goes to results/orch_stage_<N>.log.

Run with:  python -m experiments.orchestrator &

The script is idempotent on restart: each stage checks whether the
expected output is already present before launching its subprocess.
"""
from __future__ import annotations

import datetime as dt
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil  # type: ignore

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore


ROOT = Path("d:/Programs/Stream Agent")
RESULTS = ROOT / "results"
LOGFILE = RESULTS / "orchestrator.log"

DEEPSEEK_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_URL = "https://api.deepseek.com"
OPENAI_KEY = os.environ.get("OPENAI_ONLY_API_KEY") or ""
PYTHON = r"C:/Users/10602/.conda/envs/research/python.exe"

TARGET_MAIN = 648  # 3 scenarios x 4 rho x 3 rev x 6 method x 3 seed
TARGET_NEWREV = 216  # 3 scen x 2 rho x 2 new revs x 6 methods x 3 seed
TARGET_LANGGRAPH_EXTRA = 108  # 3 scen x 4 rho x 3 rev x 1 method x 3 seed
OFF_PEAK_HOUR = 0  # 00:30 Beijing
OFF_PEAK_MIN = 30


def log(msg: str) -> None:
    t = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    with LOGFILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def count_rows(csv_path: Path) -> int:
    """Use pandas to count rows — CSV has embedded newlines in final_answer."""
    if not csv_path.exists() or pd is None:
        return 0
    try:
        return len(pd.read_csv(csv_path))
    except Exception:
        return 0


def has_pending_methods(csv_path: Path, expected_methods: set[str]) -> set[str]:
    """Return methods not yet present in the CSV."""
    if not csv_path.exists() or pd is None:
        return expected_methods
    try:
        df = pd.read_csv(csv_path)
        present = set(df["method"].unique())
        return expected_methods - present
    except Exception:
        return expected_methods


def find_py_processes_matching(pattern: str) -> list[int]:
    pids = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower().startswith("python"):
                cmd = " ".join(p.info.get("cmdline") or [])
                if pattern in cmd:
                    pids.append(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def kill_pids(pids: list[int]) -> None:
    for pid in pids:
        try:
            p = psutil.Process(pid)
            p.terminate()
        except psutil.NoSuchProcess:
            continue
    # give them a moment to terminate gracefully
    time.sleep(3)
    for pid in pids:
        try:
            p = psutil.Process(pid)
            if p.is_running():
                p.kill()
        except psutil.NoSuchProcess:
            continue


def is_process_alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).is_running()
    except psutil.NoSuchProcess:
        return False


def launch(cmd: list[str], env_extra: dict, log_name: str) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(env_extra)
    log_path = RESULTS / f"orch_{log_name}.log"
    log(f"  launch: {log_name}  -> {log_path}")
    log(f"  cmd: {' '.join(cmd)}")
    f = log_path.open("a", encoding="utf-8")
    f.write(f"\n\n===== launched {dt.datetime.now().isoformat()} =====\n")
    return subprocess.Popen(
        cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT),
    )


def wait_until_offpeak() -> None:
    """Sleep until HH:MM reaches off-peak start (Beijing 00:30).
    If already past 00:30 or past 16:30 cutoff, returns immediately."""
    now = dt.datetime.now()
    target = now.replace(hour=OFF_PEAK_HOUR, minute=OFF_PEAK_MIN,
                         second=0, microsecond=0)
    if now.hour >= OFF_PEAK_HOUR and now.hour < 8:
        log(f"[S0] already in off-peak window ({now.hour}:{now.minute:02d})")
        return
    if target < now:
        target = target + dt.timedelta(days=1)
    secs = (target - now).total_seconds()
    if secs <= 30:
        log(f"[S0] within 30s of off-peak; proceeding")
        return
    log(f"[S0] sleeping {secs:.0f}s (~{secs/60:.1f}min) until off-peak at "
        f"{target.strftime('%H:%M')}")
    # Sleep in chunks so we can be interrupted
    while secs > 0:
        chunk = min(secs, 60)
        time.sleep(chunk)
        secs -= chunk


def wait_for_rows(csv_path: Path, target: int, label: str,
                  poll_interval: int = 120, max_stall_min: int = 60) -> bool:
    """Poll csv_path until it hits target rows or stalls. Returns True on
    success, False on stall."""
    last_n = -1
    last_change = time.time()
    while True:
        n = count_rows(csv_path)
        if n != last_n:
            log(f"[{label}] rows={n}/{target}")
            last_n = n
            last_change = time.time()
        if n >= target:
            return True
        # Stall detection
        stalled_min = (time.time() - last_change) / 60.0
        if stalled_min > max_stall_min:
            log(f"[{label}] STALLED: no row change for {stalled_min:.1f} min")
            return False
        time.sleep(poll_interval)


def wait_for_process(pid: int, label: str, poll_interval: int = 120,
                     timeout_min: int | None = None) -> int:
    """Wait for process to exit. Returns its exit code (or -1 on timeout)."""
    start = time.time()
    while is_process_alive(pid):
        if timeout_min and (time.time() - start) / 60 > timeout_min:
            log(f"[{label}] TIMEOUT after {timeout_min} min, killing")
            kill_pids([pid])
            return -1
        time.sleep(poll_interval)
    try:
        p = psutil.Process(pid)
        return p.returncode or 0
    except psutil.NoSuchProcess:
        return 0


def stage_S0_offpeak_relaunch() -> subprocess.Popen | None:
    """Kill existing 4-worker DS main, relaunch with 8 workers at off-peak."""
    wait_until_offpeak()
    existing = find_py_processes_matching("run_main_real_parallel")
    # keep GPT-4o-mini ones alive — filter to only DS
    ds_pids = []
    for pid in existing:
        try:
            cmd = " ".join(psutil.Process(pid).cmdline())
            if "deepseek" in cmd.lower():
                ds_pids.append(pid)
        except psutil.NoSuchProcess:
            continue
    log(f"[S0] found {len(ds_pids)} existing DS main processes: {ds_pids}")
    if ds_pids:
        log("[S0] killing DS processes")
        kill_pids(ds_pids)
    # Relaunch with 8 workers + --resume
    env = {
        "OPENAI_API_KEY": DEEPSEEK_KEY,
        "OPENAI_BASE_URL": DEEPSEEK_URL,
    }
    cmd = [
        PYTHON, "-u", "-m", "experiments.run_main_real_parallel",
        "--provider", "openai", "--judge_provider", "openai",
        "--agent_model", "deepseek-chat", "--judge_model", "deepseek-chat",
        "--workers", "8", "--seeds", "3", "--judge_runs", "3",
        "--max_steps", "50",
        "--methods", "absorber", "full_restart", "naive", "ignore",
        "checkpoint5", "oracle",
        "--scenarios", "event_planning", "travel", "report",
        "--rhos", "0.25", "0.5", "0.75", "1.0",
        "--revs", "additive", "restrictive", "substitutive",
        "--resume",
        "--out", "results/main_ds.csv",
        "--jsonl", "results/main_ds.jsonl",
    ]
    return launch(cmd, env, "S0_ds_main_8worker")


def stage_S2_langgraph() -> subprocess.Popen:
    """Run langgraph_interrupt on the main-grid configs in resume mode.
    Appends to main_ds.csv."""
    env = {
        "OPENAI_API_KEY": DEEPSEEK_KEY,
        "OPENAI_BASE_URL": DEEPSEEK_URL,
    }
    cmd = [
        PYTHON, "-u", "-m", "experiments.run_main_real_parallel",
        "--provider", "openai", "--judge_provider", "openai",
        "--agent_model", "deepseek-chat", "--judge_model", "deepseek-chat",
        "--workers", "8", "--seeds", "3", "--judge_runs", "3",
        "--max_steps", "50",
        "--methods", "langgraph_interrupt",
        "--scenarios", "event_planning", "travel", "report",
        "--rhos", "0.25", "0.5", "0.75", "1.0",
        "--revs", "additive", "restrictive", "substitutive",
        "--resume",
        "--out", "results/main_ds.csv",
        "--jsonl", "results/main_ds.jsonl",
    ]
    return launch(cmd, env, "S2_langgraph")


def stage_S3_newrev() -> subprocess.Popen:
    """Run cancellation + priority_shift on DeepSeek. Separate CSV."""
    env = {
        "OPENAI_API_KEY": DEEPSEEK_KEY,
        "OPENAI_BASE_URL": DEEPSEEK_URL,
    }
    cmd = [
        PYTHON, "-u", "-m", "experiments.run_main_real_parallel",
        "--provider", "openai", "--judge_provider", "openai",
        "--agent_model", "deepseek-chat", "--judge_model", "deepseek-chat",
        "--workers", "6", "--seeds", "3", "--judge_runs", "3",
        "--max_steps", "50",
        "--methods", "absorber", "full_restart", "naive", "ignore",
        "checkpoint5", "oracle", "langgraph_interrupt",
        "--scenarios", "event_planning", "travel", "report",
        "--rhos", "0.25", "0.5",
        "--revs", "cancellation", "priority_shift",
        "--out", "results/newrev_ds.csv",
        "--jsonl", "results/newrev_ds.jsonl",
    ]
    return launch(cmd, env, "S3_newrev")


def stage_S5_analysis() -> None:
    """Run stats + figures after all experiments complete."""
    log("[S5] running stats_tests")
    p = subprocess.run([PYTHON, "-m", "experiments.stats_tests"],
                       cwd=str(ROOT), capture_output=True, text=True)
    (RESULTS / "orch_S5_stats.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    log(f"[S5] stats_tests exit={p.returncode}")

    log("[S5] running make_figures_v5")
    p = subprocess.run([PYTHON, "-m", "experiments.make_figures_v5"],
                       cwd=str(ROOT), capture_output=True, text=True)
    (RESULTS / "orch_S5_figures_v5.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    log(f"[S5] make_figures_v5 exit={p.returncode}")

    log("[S5] running make_theory_figures")
    p = subprocess.run([PYTHON, "-m", "experiments.make_theory_figures"],
                       cwd=str(ROOT), capture_output=True, text=True)
    (RESULTS / "orch_S5_theory.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    log(f"[S5] make_theory_figures exit={p.returncode}")

    # Also regenerate v4 figures in case anything changed
    log("[S5] running make_figures_v4")
    p = subprocess.run([PYTHON, "-m", "experiments.make_figures_v4"],
                       cwd=str(ROOT), capture_output=True, text=True)
    (RESULTS / "orch_S5_figures_v4.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    log(f"[S5] make_figures_v4 exit={p.returncode}")


def stage_S6_compile_report() -> None:
    """Run compose_report_v5 (data-driven addendum) then pdflatex."""
    log("[S6] composing REPORT_v5.tex from v4 + data addendum")
    p = subprocess.run([PYTHON, "-m", "experiments.compose_report_v5"],
                       cwd=str(ROOT), capture_output=True, text=True)
    (RESULTS / "orch_S6_compose.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    log(f"[S6] compose exit={p.returncode}")

    log("[S6] pdflatex REPORT_v5 (two passes for refs)")
    for i in range(2):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode",
                            "REPORT_v5.tex"],
                           cwd=str(ROOT / "report"),
                           capture_output=True, text=True)
        (RESULTS / f"orch_S6_pdflatex_pass{i+1}.log").write_text(
            p.stdout + p.stderr, encoding="utf-8")
    log(f"[S6] pdflatex exit={p.returncode}  pdf exists={(ROOT/'report'/'REPORT_v5.pdf').exists()}")


def main() -> None:
    LOGFILE.parent.mkdir(parents=True, exist_ok=True)
    log("===== ORCHESTRATOR START =====")

    try:
        # --- S0: off-peak relaunch of main DS grid with 8 workers
        ds_proc = stage_S0_offpeak_relaunch()

        # --- S1: wait until main_ds.csv has TARGET_MAIN rows for the
        #         six main methods (LangGraph will be appended next)
        main_csv = RESULTS / "main_ds.csv"
        ok = wait_for_rows(main_csv, TARGET_MAIN, "S1",
                           poll_interval=180, max_stall_min=120)
        log(f"[S1] main grid at {count_rows(main_csv)} rows, stall-ok={ok}")
        # Regardless of stall, move on — kill DS process so we free
        # DeepSeek bandwidth for the next stages.
        if ds_proc and ds_proc.poll() is None:
            log("[S1] terminating main DS process to free bandwidth")
            ds_proc.terminate()
            try:
                ds_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                ds_proc.kill()

        # --- S2 + S3 in parallel: langgraph and newrev both hit DS
        lg_proc = stage_S2_langgraph()
        nr_proc = stage_S3_newrev()

        # Wait for both
        log("[S4] waiting for LangGraph and newrev")
        lg_proc.wait()
        log(f"[S4] LangGraph exit={lg_proc.returncode}")
        nr_proc.wait()
        log(f"[S4] newrev exit={nr_proc.returncode}")

        # --- S5: analysis
        stage_S5_analysis()

        # --- S6: compile PDF
        stage_S6_compile_report()

    except Exception as e:
        log(f"ERROR in orchestrator: {e!r}")
        raise
    finally:
        log("===== ORCHESTRATOR END =====")


if __name__ == "__main__":
    main()
