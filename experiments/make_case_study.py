"""Clean case-study schematic showing how each method responds.

The figure is manually sized so that the 15-step plan fits with
readable labels. Labels rotated vertically. Minimal in-cell text."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt


FIGDIR = Path("results/figures")
FIGDIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "figure.dpi": 150,
})


# Short labels for each step (8-char limit for tight layout).
STEPS = [
    ("search",   "I"),
    ("reviews",  "I"),
    ("compare",  "I"),
    ("s_cater",  "I"),
    ("r_cater",  "I"),
    ("w_plan",   "R"),
    ("budget",   "R"),
    ("guests",   "R"),
    ("proposal", "K"),
    ("book_v",   "K"),
    ("order",    "K"),
    ("invite",   "K"),
    ("remind",   "K"),
    ("deposit",  "X"),
    ("fin_pay",  "X"),
]

INJECTION_AT = 9  # after send_proposal at index 8

CLASS_COLOR = {
    "I": "#bee5b0",
    "R": "#b0c4e5",
    "K": "#ffd99b",
    "X": "#f4a6a6",
}
DISCARDED = "#cccccc"
COMP = "#ff9f40"
NEW_SPEC = "#c7a6f4"
STALE = "#f8c3c3"
INJ_COLOR = "#d62728"


def _box(ax, x: float, y: float, label: str, fill: str, text_color: str = "black",
         hatch: str | None = None, border: str = "#555", lw: float = 0.7) -> None:
    rect = patches.FancyBboxPatch((x, y), 0.9, 0.95,
                                  boxstyle="round,pad=0.02,rounding_size=0.08",
                                  linewidth=lw, edgecolor=border,
                                  facecolor=fill, hatch=hatch)
    ax.add_patch(rect)
    if label:
        ax.text(x + 0.45, y + 0.48, label, ha="center", va="center",
                fontsize=10, color=text_color, rotation=90)


def _method_banner(ax, y: float, name: str, q_text: str) -> None:
    ax.text(-0.5, y + 0.48, name, ha="right", va="center",
            fontsize=14.5, fontweight="bold")
    if q_text:
        ax.text(-0.5, y - 0.05, q_text, ha="right", va="center",
                fontsize=12, color="#444")


def _q_tag(ax, x: float, y: float, q: float) -> None:
    ax.text(x, y + 0.48, f"$Q={q:.2f}$",
            ha="left", va="center",
            fontsize=15, fontweight="bold", color="#222")


def render() -> None:
    fig, ax = plt.subplots(figsize=(14, 5.2))

    row_h = 1.0
    gap = 0.2
    # Order: Oracle (upper bound) > Absorber (ours) > Full-Restart (brute) >
    # Naive (append, no rollback) > Ignore (lower bound).
    y = {"oracle": 5*(row_h+gap), "absorber": 4*(row_h+gap),
         "fullrestart": 3*(row_h+gap), "naive": 2*(row_h+gap),
         "ignore": 1*(row_h+gap)}

    # ----- Oracle: revision known at t=0; plan full trajectory under merged spec -----
    yy = y["oracle"]
    for i in range(15):
        name, _ = STEPS[i]
        _box(ax, i, yy, name, NEW_SPEC,
             text_color="#3a1d74", border="#5a2ea0", lw=1.0)
    _method_banner(ax, yy, "Oracle", "$t{=}0$ spec")
    _q_tag(ax, 15.2, yy, 4.00)

    # ----- Absorber: keep 0..7, compensate 8, redo 8..14 -----
    yy = y["absorber"]
    for i in range(8):
        name, cls = STEPS[i]
        _box(ax, i, yy, name, CLASS_COLOR[cls])
    _box(ax, 8, yy, "proposal", CLASS_COLOR["K"],
         hatch="xx", text_color="#666")
    _box(ax, 9.1, yy, "comp", COMP, border="#8b4500", lw=1.0, text_color="white")
    for j, i in enumerate(range(8, 15)):
        name, _ = STEPS[i]
        _box(ax, 10.2 + j, yy, name + "'", NEW_SPEC,
             text_color="#3a1d74", border="#5a2ea0", lw=1.0)
    _method_banner(ax, yy, "Absorber\n(ours)", "wasted $=$ 1")
    _q_tag(ax, 17.4, yy, 3.00)

    # ----- Full-Restart: discard 0..8, redo 0..14 -----
    yy = y["fullrestart"]
    for i in range(9):
        name, _ = STEPS[i]
        _box(ax, i, yy, name, DISCARDED, hatch="//",
             text_color="#666", border="#888")
    _box(ax, 9.1, yy, "comp", COMP, border="#8b4500", lw=1.0, text_color="white")
    for j, i in enumerate(range(0, 15)):
        name, _ = STEPS[i]
        _box(ax, 10.2 + j, yy, name + "'", NEW_SPEC,
             text_color="#3a1d74", border="#5a2ea0", lw=1.0)
    _method_banner(ax, yy, "Full\nRestart", "wasted $=$ 17")
    _q_tag(ax, 25.4, yy, 1.67)

    # ----- Naive: keep 0..7 + stale proposal @8, continue 9..14 under new spec
    # (no rollback, no compensation -> inconsistent world state).
    yy = y["naive"]
    for i in range(8):
        name, cls = STEPS[i]
        _box(ax, i, yy, name, CLASS_COLOR[cls])
    # Step 8 proposal committed under OLD spec but never compensated.
    _box(ax, 8, yy, "proposal", STALE,
         text_color="#7a1e1e", border="#a03030", lw=1.0)
    # Steps 9..14 executed under new spec, but world state inconsistent with
    # the uncompensated proposal at step 8.
    for j, i in enumerate(range(9, 15)):
        name, _ = STEPS[i]
        _box(ax, 9 + j, yy, name + "'", NEW_SPEC,
             text_color="#3a1d74", border="#5a2ea0", lw=1.0)
    _method_banner(ax, yy, "Naive", "no rollback")
    _q_tag(ax, 15.2, yy, 1.00)

    # ----- Ignore: 0..14 under old spec -----
    yy = y["ignore"]
    for i in range(15):
        name, _ = STEPS[i]
        _box(ax, i, yy, name, STALE,
             text_color="#5a0a0a", border="#a03030", lw=0.9)
    _method_banner(ax, yy, "Ignore", "spec violated")
    _q_tag(ax, 15.2, yy, 1.00)

    # ----- Injection marker: subtle annotation block (no dominant full-
    # height red line). A small tag above the Absorber row points down to
    # the injection position with a thin arrow; the line does not cross
    # Oracle's row. -----
    inj_bottom = y["ignore"] - 0.15
    inj_top = y["absorber"] + row_h - 0.05
    ax.plot([INJECTION_AT, INJECTION_AT], [inj_bottom, inj_top],
            color="#a04040", linewidth=0.9, linestyle=":",
            alpha=0.8, zorder=10)
    # Annotation placed to the right of the injection line (not above) so it
    # does not collide with the Oracle row at the top. Arrow points left-down
    # from the text bbox to the injection point.
    ax.annotate(
        "inject $\\phi$\n(indoor dinner $\\to$ outdoor BBQ)",
        xy=(INJECTION_AT, inj_top),
        xytext=(INJECTION_AT + 3.5, inj_top + 0.5),
        ha="left", va="center",
        fontsize=13, color="#7a1e1e",
        bbox=dict(boxstyle="round,pad=0.35",
                  facecolor="#fae3e3", edgecolor="#a04040", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#a04040", lw=1.0,
                        shrinkA=0, shrinkB=1),
        zorder=11,
    )

    ax.set_xlim(-4.5, 27.5)
    ax.set_ylim(0.3, y["oracle"] + row_h + 0.9)
    ax.set_xticks([]); ax.set_yticks([])

    # Legend
    handles = [
        patches.Patch(color=CLASS_COLOR["I"], label="I (idempotent)"),
        patches.Patch(color=CLASS_COLOR["R"], label="R (reversible)"),
        patches.Patch(color=CLASS_COLOR["K"], label="K (compensable)"),
        patches.Patch(color=CLASS_COLOR["X"], label="X (irreversible)"),
        patches.Patch(color=DISCARDED, hatch="//", label="discarded (wasted)"),
        patches.Patch(color=COMP, label="compensation"),
        patches.Patch(color=NEW_SPEC, label="re-planned under new spec"),
        patches.Patch(color=STALE, label="stale / under old spec"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=4,
              frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.12))

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"fig_case_study.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_case_study.[png|pdf]")


if __name__ == "__main__":
    render()
