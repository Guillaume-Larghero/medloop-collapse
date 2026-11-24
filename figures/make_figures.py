#!/usr/bin/env python3
"""make_figures.py — every figure panel of the paper. `--set main` (main text) or `--set supp`
(supplement), `--panels` selects panels (`--list` lists them). """
from __future__ import annotations
import sys  # noqa: E402  (used by the dispatcher)

# ── main-text panels (--set main) ──
"""
Main-text panels. Each panel is an independent function that writes ONE PNG; multi-panel layouts are
assembled by hand.

Data flow
---------
All numeric values come from the JSON outputs of analysis/dynamics.py, analysis/long_horizon.py,
analysis/profiles.py and analysis/identity.py. Nothing is hardcoded except path defaults.

Required JSON contents
----------------------
analysis_results.json:
    "B".lambda_sys_final              (scalar)
    "B".lyapunov_per_anchor           (dict: sid -> list of length K+1)
    "B".monotone_V_frac               (scalar)
    "B".basin_radius_p95              (scalar)
    "n_trajectories"                   (scalar)

identity_retrieval/main/identity_retrieval.json:
    "sweep_image_to_real_image" / "sweep_text_to_real_report":
        per_k[k].{gap, gap_boot95, gap_null95, gap_perm_p, R@1, R@1_wilson95,
                  R@10, R@10_wilson95, chance_R@1, chance_R@10, gallery_size}
        decay_fractions.{k_50, k_25, k_10}.point

block_K_results.json:
    "n_studies", "probe_iters"
    "iter_<k>".hard.{entropy_bits, distinct_profiles, top_n_coverage, top_profiles}
    "iter_<k>".mode_purity, "iter_<k>".empty_breakdown

long_horizon_results.json:
    "A".image / "A".text / "<K>".tortuosity_mean
    "J".image / "J".text / autocorr_late_mean, lags, random_pair_autocorr,
        tau_mix_iters

Usage
-----
    python figures/make_figures.py --set main --panels all
    python figures/make_figures.py --set main --panels Figure4B,Figure4A
    python figures/make_figures.py --set main --panels all \\
        --block_k        ...block_K_results.json \\
        --analysis_json  ...analysis_results.json \\
        --long_horizon   ...long_horizon_results.json \\
        --retrieval_json ...identity_retrieval.json

Panels (paper figure in brackets)
---------------------------------
    Figure2A / Figure2B / Figure2C / Figure2D   CheXpert profile distributions at GT and k = 1, 10, 100   [Figure 2]
    Figure3A / Figure3B           mode lift at K = 10 / K = 100 (legend Figure3AB_legend.png)        [Figure 3A,B]
    Figure3C                   own-vs-other cosine gap to the real study vs k,
                            bootstrap band + permutation-null band                       [Figure 3C]
    Figure3D                   R@10 and R@1 retrieval of the real study vs k, chance         [Figure 3D]
    Figure4A                   H(K) two-regime entropy curve (legend Figure4A_legend.png)       [Figure 4A]
    Figure4B                   per-anchor λ_a(k) traces + cohort mean + λ_sys(k)             [Figure 4B]
    Figure4C                   tortuosity vs K                                               [Figure 4C]
    Figure4D                   position autocorrelation vs lag                               [Figure 4D]
    Figure5A                   empty-profile class composition                               [Figure 5A]
    Figure5B                   per-OCV-category cohort fraction across K                     [Figure 5B]
"""


# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42  # TrueType fonts in PDF output
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import numpy as np

from style import (
    apply_style, new_panel, save_panel, save_legend_variants,
    PANEL_FULL_W, PANEL_HALF_W, PANEL_DEFAULT_H, PANEL_TALL_H, PANEL_SHORT_H,
    C_GT, C_ITER0, C_ITERK,
    C_IMG, C_TXT,
    C_LSYS, C_LANC, C_LANC_LIGHT,
    C_OOV_DOMINANT, C_OOV_FIBROSIS, C_OOV_SCOLIOSIS, C_OOV_OTHER,
    C_NORMAL, C_RESIDUAL,
    C_ELEVATOR, C_AMPLIFIED, C_PRESERVED, C_DIFFUSE, C_NOVEL,
    C_ANNOT, C_PRED, C_ZERO, C_NULL,
    shorten_label,
)


# ════════════════════════════════════════════════════════════════════════════
#  Path defaults only — everything numeric comes from the JSONs
# ════════════════════════════════════════════════════════════════════════════
_AN = str(repo_config.ANALYSIS_DIR)
DEFAULTS = {
    "block_k":        _AN + "/block_K_results.json",
    "analysis_json":  _AN + "/analysis_results.json",
    "long_horizon":   _AN + "/long_horizon_results.json",
    "retrieval_json": _AN + "/identity_retrieval/main/identity_retrieval.json",
    "out_dir":        _AN + "/figures",
}


# ════════════════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════════════════

def _load_json(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required data file missing: {p}")
    with open(p) as f:
        return json.load(f)


def _save(fig, out_dir, name, also_pdf=True):
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.02)
    if also_pdf:
        fig.savefig(out_dir / f"{name}.pdf", format="pdf",
                    bbox_inches="tight", pad_inches=0.02)
    # panels with an in-axes legend also get <name>_naked.png and <name>_legend.png
    extra = save_legend_variants(fig, out_dir, name, also_pdf=also_pdf, pad=0.02)
    plt.close(fig)
    print(f"  → {png.name}" + (f"  (+ {', '.join(extra)})" if extra else ""))


def _bootstrap_mean_ci(values, n_boot=5000, ci=0.95, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    n = len(values)
    boot = np.array([float(np.mean(values[rng.integers(0, n, size=n)]))
                     for _ in range(n_boot)])
    return (float(np.mean(values)),
            float(np.percentile(boot, 100 * (1 - ci) / 2)),
            float(np.percentile(boot, 100 * (1 + ci) / 2)))


def _entropy_curve(block_k):
    ks = np.asarray(block_k["probe_iters"], dtype=int)
    H = np.array([block_k[f"iter_{k}"]["hard"]["entropy_bits"] for k in ks])
    distinct = np.array([block_k[f"iter_{k}"]["hard"]["distinct_profiles"] for k in ks])
    return ks, H, distinct


def _detect_k_contract(ks, H, floor_window=(50, 100), floor_tolerance=1.05):
    mask = (ks >= floor_window[0]) & (ks <= floor_window[1])
    if not mask.any():
        return int(ks[int(np.argmin(H))])
    H_floor = float(np.median(H[mask]))
    threshold = H_floor * floor_tolerance
    candidates = ks[H <= threshold]
    if len(candidates) == 0:
        return int(ks[int(np.argmin(H))])
    return int(candidates.min())


def _load_lyapunov(cfg):
    """Pull all Lyapunov data from analysis_results.json. Fail loudly if
    Block B is missing — no fallback.

    Returns a dict with:
        per_anchor              : dict sid -> np.array of length K+1
        traj_array              : np.array of shape (n_anchors, K+1)
        K_max                   : int
        n_anchors               : int
        lambda_sys_per_k        : np.array of length K+1, cross-anchor cohort
                                  Lyapunov trajectory (None if not in JSON)
        lambda_sys_final        : float, asymptotic cohort FTLE at K_max
        lambda_a_final_per_anchor : np.array length n_anchors
        lambda_a_final_mean / _lo / _hi : bootstrap mean and 95% CI
        monotone_frac, basin_radius_p95 : auxiliary scalars
    """
    aj = _load_json(cfg["analysis_json"])
    if "B" not in aj or "lyapunov_per_anchor" not in aj["B"]:
        raise RuntimeError(
            f"Block B not found in {cfg['analysis_json']}.\n"
            "  → run analysis/dynamics.py with --blocks B."
        )
    B = aj["B"]
    per_anchor = {sid: np.asarray(v, dtype=float)
                  for sid, v in B["lyapunov_per_anchor"].items()}
    sids = sorted(per_anchor.keys())
    arrs = np.stack([per_anchor[s] for s in sids])  # (n_anchors, K+1)
    K_max = arrs.shape[1] - 1
    n_anchors = arrs.shape[0]

    # λ_sys trajectory (lambda_sys_per_k, written by analysis/dynamics.py block B).
    lambda_sys_per_k = None
    if "lambda_sys_per_k" in B:
        lambda_sys_per_k = np.asarray(B["lambda_sys_per_k"], dtype=float)

    lam_a_final = arrs[:, K_max]
    lam_final_mean, lam_final_lo, lam_final_hi = _bootstrap_mean_ci(lam_a_final)

    return {
        "sids":                       sids,
        "per_anchor":                 per_anchor,
        "traj_array":                 arrs,
        "K_max":                      K_max,
        "n_anchors":                  n_anchors,
        "lambda_sys_per_k":           lambda_sys_per_k,
        "lambda_sys_final":           float(B["lambda_sys_final"]),
        "lambda_a_final_per_anchor":  lam_a_final,
        "lambda_a_final_mean":        lam_final_mean,
        "lambda_a_final_lo":          lam_final_lo,
        "lambda_a_final_hi":          lam_final_hi,
        "monotone_frac":              float(B.get("monotone_V_frac", 0.0)),
        "basin_radius_p95":           float(B.get("basin_radius_p95", float("nan"))),
        "n_traj":                     int(aj.get("n_trajectories", -1)),
    }


# ════════════════════════════════════════════════════════════════════════════
#  Fig 1 — Profile distributions
# ════════════════════════════════════════════════════════════════════════════
 
EMPTY_LABEL = "OCV"
OCV_COLOR   = "#E8B83C"
HATCH_STYLE = "////"
HATCH_LW    = 0.6
EMPTY_KEYS  = {"", "{}"}   # raw labels treated as the empty CheXpert profile
 
 
def _profile_panel(ax, level_label, hard, default_color, *,
                   top_n=10, xmax=None,
                   future_top4_labels=None, mark_future=False):
    import matplotlib as mpl
    profiles = hard["top_profiles"][:top_n]
    raw_labels = [tp["label"] for tp in profiles]
    fracs = np.array([tp["fraction"] for tp in profiles])
    display_labels = [EMPTY_LABEL if l in EMPTY_KEYS else l for l in raw_labels]
    bar_colors = [OCV_COLOR if l in EMPTY_KEYS else default_color for l in raw_labels]
    other = max(0.0, 1.0 - fracs.sum())
    display_labels.append("other")
    fracs = np.append(fracs, other)
    bar_colors.append("#BBBBBB")
    raw_with_other = raw_labels + ["__other__"]
    y_pos = np.arange(len(fracs))[::-1]
    bars = ax.barh(y_pos, fracs, height=0.72, color=bar_colors, edgecolor="none")
 
    # Mark bars whose profile is in the K=100 top-4 with red striations.
    # Bump the hatch line width so striations are visible on small bars.
    if mark_future and future_top4_labels:
        future_set = set(future_top4_labels)
        old_hlw = mpl.rcParams.get("hatch.linewidth", 1.0)
        mpl.rcParams["hatch.linewidth"] = 1.2
        try:
            for bar, raw in zip(bars, raw_with_other):
                if raw in future_set:
                    bar.set_hatch(HATCH_STYLE)
                    bar.set_edgecolor(C_ITERK)
                    bar.set_linewidth(HATCH_LW)
        finally:
            mpl.rcParams["hatch.linewidth"] = old_hlw
    ax.set_yticks(y_pos)
    ax.set_yticklabels([shorten_label(l, 26) for l in display_labels])
    ax.tick_params(axis="y", which="both", length=0)
    if xmax is None:
        xmax = max(0.30, fracs.max() * 1.18)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Fraction of cohort")
    for bar, f in zip(bars, fracs):
        if f > 0.001:
            ax.text(bar.get_width() + xmax * 0.012,
                    bar.get_y() + bar.get_height() / 2,
                    f"{100*f:.1f}%", va="center", ha="left", fontsize=7)
    ax.set_title(
        f"{level_label}\n"
        f"$N_{{\\rm distinct}}{{=}}{hard['distinct_profiles']}$, "
        f"$H{{=}}{hard['entropy_bits']:.2f}$ bits, "
        f"top-1$\\,$=$\\,${100*hard['top_n_coverage']['top1']:.1f}%",
        fontsize=9,
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.25, linewidth=0.4)
 
 
def _fig1_one(level_key, level_title, color, cfg, out_dir, fname):
    bk = _load_json(cfg["block_k"])
    future_top4 = [tp["label"] for tp in bk["iter_100"]["hard"]["top_profiles"][:4]]
    fig, ax = new_panel(width=PANEL_HALF_W + 0.6, height=PANEL_DEFAULT_H + 0.4)
    _profile_panel(ax, level_title, bk[level_key]["hard"], color,
                   future_top4_labels=future_top4,
                   mark_future=(level_key != "iter_100"))
    fig.tight_layout()
    _save(fig, out_dir, fname, cfg["pdf"])
 
 
def Figure2A(cfg, out_dir):
    _fig1_one("gt", "Ground truth", C_GT, cfg, out_dir, "Figure2A")
 
def Figure2B(cfg, out_dir):
    _fig1_one("iter_1", "Iteration 1", C_ITER0, cfg, out_dir, "Figure2B")
 
def Figure2C(cfg, out_dir):
    _fig1_one("iter_10", "Iteration 10", C_ITER0, cfg, out_dir, "Figure2C")
 
def Figure2D(cfg, out_dir):
    _fig1_one("iter_100", "Iteration 100", C_ITERK, cfg, out_dir, "Figure2D")


# ════════════════════════════════════════════════════════════════════════════
#  Fig 2 — Mode purity
# ════════════════════════════════════════════════════════════════════════════

CLASS_STYLE = {
    "elevator-music (inflated, anchor-independent)":
        dict(label="Attractor",  color=C_ELEVATOR,  marker="o"),
    "amplified-but-faithful":
        dict(label="Amplified",  color=C_AMPLIFIED, marker="s"),
    "preserved (faithful to GT)":
        dict(label="Preserved",  color=C_PRESERVED, marker="D"),
    "novel_mode (no GT prevalence; entirely loop-induced)":
        dict(label="Novel",      color=C_NOVEL,     marker="^"),
}
CLASS_ORDER = list(CLASS_STYLE.keys())

LIFT_FLOOR = 0.10   # log-axis floor for modes with match_rate = 0
NOVEL_Y    = 0.04   # y-position for novel-mode band


def _mode_purity_panel(ax, mode_purity, n_total, probe_k, add_labels=False):
    main  = [e for e in mode_purity if e.get("prev_GT", 0) > 0]
    novel = [e for e in mode_purity if e.get("prev_GT", 0) == 0]

    by_class = {c: [] for c in CLASS_ORDER}
    for e in main:
        if e["classification"] in by_class:
            by_class[e["classification"]].append(e)

    max_size = max((e["size_K"] for e in mode_purity), default=10)
    rng = np.random.default_rng(42)

    # Track plotted positions and labels for optional annotation pass.
    label_records = []  # list of (x, y, label_str)

    # Main scatter — log-jitter the lift=0 (floor-clipped) points so that
    # different categories at the floor don't stack perfectly on top of each other.
    for cls in CLASS_ORDER:
        es = by_class[cls]
        if not es:
            continue
        sizes = np.array([e["size_K"] for e in es], dtype=float)
        raw_lifts = np.array([e["lift"] for e in es], dtype=float)
        is_clipped = raw_lifts <= 0
        plotted = np.where(
            is_clipped,
            LIFT_FLOOR * np.exp(rng.uniform(-0.20, 0.20, size=len(raw_lifts))),
            np.maximum(raw_lifts, LIFT_FLOOR),
        )
        s_marker = 30 + 1.2 * sizes
        sty = CLASS_STYLE[cls]
        ax.scatter(sizes, plotted, s=s_marker, c=sty["color"], marker=sty["marker"],
                   alpha=0.78, edgecolor="white", linewidth=0.7, zorder=4)
        if add_labels:
            for x_pt, y_pt, e in zip(sizes, plotted, es):
                label_str = e.get("label", "?")
                # Truncate very long composite labels to keep the diagnostic plot legible.
                if len(label_str) > 28:
                    label_str = label_str[:25] + "..."
                label_records.append((float(x_pt), float(y_pt), label_str))

    if novel:
        sizes_n = np.array([e["size_K"] for e in novel], dtype=float)
        s_n = 30 + 1.2 * sizes_n
        y_n = NOVEL_Y * np.exp(rng.uniform(-0.20, 0.20, size=len(sizes_n)))
        sty = CLASS_STYLE["novel_mode (no GT prevalence; entirely loop-induced)"]
        ax.scatter(sizes_n, y_n, s=s_n, c=sty["color"], marker=sty["marker"],
                   alpha=0.78, edgecolor="white", linewidth=0.7, zorder=4)
        ax.axhspan(NOVEL_Y * 0.5, NOVEL_Y * 2.0, color="#888", alpha=0.05, zorder=1)
        if add_labels:
            for x_pt, y_pt, e in zip(sizes_n, y_n, novel):
                label_str = e.get("label", "?")
                if len(label_str) > 28:
                    label_str = label_str[:25] + "..."
                label_records.append((float(x_pt), float(y_pt), label_str))

    # Chance line — geometric only, no text
    ax.axhline(1.0, color="#444", ls="--", lw=0.8, alpha=0.6, zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, max_size * 1.6)
    all_lifts = [max(e.get("lift", LIFT_FLOOR), LIFT_FLOOR) for e in main]
    ymax = max(all_lifts + [10]) * 2.5
    ax.set_ylim(NOVEL_Y * 0.3, ymax)
    ax.set_xlabel(f"Number of studies in mode at iter-{probe_k}  ($N{{=}}{n_total}$, log scale)")
    ax.set_ylabel(r"Enrichment $= \mathrm{match}/\mathrm{prev}_{\rm GT}$  (log)")
    ax.set_title(f"K={probe_k}: large attractors recruit studies at chance — study-independent")

    # Optional annotation pass — drawn last so labels sit above all markers.
    if add_labels:
        for x_pt, y_pt, label_str in label_records:
            ax.annotate(
                label_str,
                xy=(x_pt, y_pt),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=6,
                color="#222",
                alpha=0.95,
                zorder=6,
            )


def _save_mode_purity_legend(out_dir, cfg):
    """Combined legend for Figure3A/Figure3B — class markers, mode-size scale,
    and reference markers (chance line, novel-modes band)."""
    fig = plt.figure(figsize=(3.4, 3.8))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Section 1 — Classes
    y = 0.97
    ax.text(0.04, y, "Class", fontweight="bold", fontsize=10.5, va="top")
    for cls, sty in CLASS_STYLE.items():
        y -= 0.07
        ax.scatter(0.12, y, s=85, c=sty["color"], marker=sty["marker"],
                   alpha=0.78, edgecolor="white", linewidth=0.7)
        ax.text(0.22, y, sty["label"], fontsize=9.5, va="center")

    # Section 2 — Mode size scale
    y -= 0.10
    ax.text(0.04, y, "Mode size  (marker area)", fontweight="bold",
            fontsize=10.5, va="top")
    y -= 0.10
    for i, n_mode in enumerate([5, 30, 100]):
        s_marker = 30 + 1.2 * n_mode
        x = 0.14 + 0.22 * i
        ax.scatter(x, y, s=s_marker, c="#888", marker="o",
                   alpha=0.5, edgecolor="white", linewidth=0.7)
        ax.text(x, y - 0.07, f"n = {n_mode}", fontsize=9, ha="center", va="top")

    # Section 3 — Reference markers
    y -= 0.18
    ax.text(0.04, y, "Reference", fontweight="bold", fontsize=10.5, va="top")
    y -= 0.07
    ax.plot([0.08, 0.20], [y, y], color="#444", ls="--", lw=0.9)
    ax.text(0.22, y, "chance level  (lift = 1)", fontsize=9.5, va="center")
    y -= 0.07
    ax.add_patch(plt.Rectangle((0.08, y - 0.020), 0.12, 0.040,
                               color="#888", alpha=0.20))
    ax.text(0.22, y, r"novel modes  (prev$_{\rm GT}\!=\!0$)",
            fontsize=9.5, va="center")

    fig.savefig(out_dir / "Figure3AB_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "Figure3AB_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → Figure3AB_legend.png")


def Figure3A(cfg, out_dir):
    bk = _load_json(cfg["block_k"])
    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.7)
    _mode_purity_panel(ax, bk["iter_10"]["mode_purity"], bk["n_studies"], probe_k=10)
    fig.tight_layout()
    _save(fig, out_dir, "Figure3A", cfg["pdf"])
    _save_mode_purity_legend(out_dir, cfg)


def Figure3B(cfg, out_dir):
    bk = _load_json(cfg["block_k"])
    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.7)
    _mode_purity_panel(ax, bk["iter_100"]["mode_purity"], bk["n_studies"], probe_k=100)
    fig.tight_layout()
    _save(fig, out_dir, "Figure3B", cfg["pdf"])


# ════════════════════════════════════════════════════════════════════════════
#  Figure 3C,D — patient identity (retrieval against the real study)
#
#  The trajectory-memory MI at k=0, MI(z_0; z_0), is the KSG estimator's self-information
#  constant psi(N)-psi(4), not a measurement; FigureS1 shows the patient-anchored MI.
#  Data: analysis/identity.py (full sweep over k).
#  Convention: k=0 is the first round trip; the reference is the real study.
# ════════════════════════════════════════════════════════════════════════════

PROBE_KS = (0, 1, 2, 5, 10, 20, 30, 50, 70, 100)   # markers drawn at these k only


def _retrieval_sweep(rj, channel):
    """Per-k arrays of one channel ('image' | 'text') of identity_retrieval.json."""
    key = "sweep_image_to_real_image" if channel == "image" else "sweep_text_to_real_report"
    sw = rj[key]
    rows = [s for s in sw["per_k"] if s is not None]
    f = lambda name: np.array([s[name] for s in rows], dtype=float)   # noqa: E731
    return {
        "k": np.array([s["k"] for s in rows], dtype=int),
        "gap": f("gap"), "gap_lo": f("gap_boot95")[:, 0], "gap_hi": f("gap_boot95")[:, 1],
        "null_lo": f("gap_null95")[:, 0], "null_hi": f("gap_null95")[:, 1], "p": f("gap_perm_p"),
        "R1": f("R@1"), "R1_lo": f("R@1_wilson95")[:, 0], "R1_hi": f("R@1_wilson95")[:, 1],
        "R10": f("R@10"), "R10_lo": f("R@10_wilson95")[:, 0], "R10_hi": f("R@10_wilson95")[:, 1],
        "own_cos": f("mean_own_cos"), "other_cos": f("mean_other_cos"),
        "chance_R1": float(rows[0]["chance_R@1"]), "chance_R10": float(rows[0]["chance_R@10"]),
        "N": int(rows[0]["gallery_size"]), "decay": sw["decay_fractions"],
    }


def _k_axis(ax, k_max=100):
    """Iteration axis: linear between 0 and 1, logarithmic beyond. The decay
    happens within the first ~20 iterations; the plateau lasts to 100."""
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.5)
    ticks = [t for t in (0, 1, 2, 5, 10, 20, 50, 100) if t <= k_max]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-0.12, k_max * 1.25)
    ax.set_xlabel("Iteration $k$ ($k{=}0$: first round trip)")


def _k_curve(ax, k, y, color, marker, label, ls="-", lw=1.5, band=None,
             alpha_band=0.15, mfc=None, ms=3.8, zorder=3):
    """Line over every k, markers at the probe iterations only, optional band."""
    if band is not None:
        ax.fill_between(k, band[0], band[1], color=color, alpha=alpha_band, lw=0,
                        zorder=zorder - 1)
    ax.plot(k, y, ls=ls, lw=lw, color=color, zorder=zorder)
    m = np.isin(k, PROBE_KS)
    ax.plot(k[m], y[m], ls="none", marker=marker, ms=ms, color=color,
            mfc=color if mfc is None else mfc, mec=color, mew=0.9,
            zorder=zorder + 1, label=label)


def _null_band(ax, k, lo_list, hi_list, label="Chance (permutation, 95%)"):
    lo = np.min(np.vstack(lo_list), axis=0)
    hi = np.max(np.vstack(hi_list), axis=0)
    ax.fill_between(k, lo, hi, color=C_NULL, alpha=0.28, lw=0, zorder=1, label=label)


def Figure3C(cfg, out_dir):
    """Own-vs-other cosine gap between iterate k and the patient's real study
    (patient-bootstrap 95% band) against the permutation null (real studies
    shuffled across patients). Both channels decay with a half-life of 2-3
    iterations and sit inside the null band from k~50."""
    rj = _load_json(cfg["retrieval_json"])
    im, tx = _retrieval_sweep(rj, "image"), _retrieval_sweep(rj, "text")

    fig, ax = new_panel(width=PANEL_HALF_W + 0.3, height=PANEL_DEFAULT_H + 0.2)
    _null_band(ax, im["k"], [im["null_lo"], tx["null_lo"]], [im["null_hi"], tx["null_hi"]])
    _k_curve(ax, im["k"], im["gap"], C_IMG, "o", "Generated image",
             band=(im["gap_lo"], im["gap_hi"]))
    _k_curve(ax, tx["k"], tx["gap"], C_TXT, "s", "Generated report",
             band=(tx["gap_lo"], tx["gap_hi"]))
    ax.axhline(0, color=C_NULL, lw=0.6, zorder=0)

    d_im, d_tx = im["decay"], tx["decay"]
    txt = (f"half-life: $k{{=}}{d_im['k_50']['point']}$ (image), "
           f"${d_tx['k_50']['point']}$ (report)\n"
           f"10% level: $k{{=}}{d_im['k_10']['point']}$, ${d_tx['k_10']['point']}$")
    ax.text(0.98, 0.66, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=6.8, color=C_ANNOT)

    _k_axis(ax, int(im["k"].max()))
    ax.set_ylabel("Patient-specific similarity\n($\\Delta$ cosine)")
    ax.set_ylim(-0.03, max(im["gap"].max(), tx["gap"].max()) * 1.35)
    ax.set_title("Similarity to the patient's real study", fontsize=9)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.grid(True, alpha=0.3, lw=0.4)
    fig.tight_layout()
    _save(fig, out_dir, "Figure3C", cfg["pdf"])


def Figure3D(cfg, out_dir):
    """Retrieval of the patient's real study among all N real studies: R@10
    (Wilson 95% band) for the image and the report channel, against chance
    (10/N). R@1 is reported in Table 1 and Table S1."""
    rj = _load_json(cfg["retrieval_json"])
    im, tx = _retrieval_sweep(rj, "image"), _retrieval_sweep(rj, "text")
    pct = 100.0

    fig, ax = new_panel(width=PANEL_HALF_W + 0.3, height=PANEL_DEFAULT_H + 0.2)
    _k_curve(ax, im["k"], pct * im["R10"], C_IMG, "o", "Generated image",
             band=(pct * im["R10_lo"], pct * im["R10_hi"]))
    _k_curve(ax, tx["k"], pct * tx["R10"], C_TXT, "s", "Generated report",
             band=(pct * tx["R10_lo"], pct * tx["R10_hi"]))
    ax.axhline(pct * im["chance_R10"], color=C_NULL, lw=0.8, ls=":", zorder=2,
               label=f"Chance ({pct * im['chance_R10']:.1f}%)")
    _k_axis(ax, int(im["k"].max()))
    ax.set_ylabel("Real study retrieved\nin top 10 (%)")
    ax.set_ylim(0, pct * max(im["R10"].max(), tx["R10"].max()) * 1.12)
    ax.set_title("Retrieval of the patient's real study", fontsize=9)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.grid(True, alpha=0.3, lw=0.4)
    fig.tight_layout()
    _save(fig, out_dir, "Figure3D", cfg["pdf"])


# ════════════════════════════════════════════════════════════════════════════
#  Fig 4 — OCV (out-of-CheXpert-vocabulary) / COPD attractor
# ════════════════════════════════════════════════════════════════════════════

EMPTY_CATS = [
    ("COPD/emphysema",                  "COPD / emphysema",            C_OOV_DOMINANT),
    ("pulmonary fibrosis/ILD",          "Pulmonary fibrosis / ILD",    C_OOV_FIBROSIS),
    ("scoliosis/kyphosis",              "Scoliosis / kyphosis",        C_OOV_SCOLIOSIS),
    ("__OOV_OTHER__",                   "Other OCV findings",          C_OOV_OTHER),
    ("__VOCAB_MISS__",                  "CheXpert-vocab miss",         "#A48EB6"),
    ("explicit-normal (CheXpert miss)", "Explicit-normal miss",        C_NORMAL),
    ("other-unclassified",              "Residual unclassified",       C_RESIDUAL),
]
OOV_OTHER_MEMBERS = [
    "aortic elongation/tortuosity", "metastatic disease/multiple nodules",
    "bullae", "hiatal hernia", "pleural thickening/plaques",
    "calcified granuloma (old)", "volume loss",
]
VOCAB_MISS_MEMBERS = [
    "mass/nodule (likely Lung Lesion miss)",
    "sternotomy/post-surgical (likely SD miss)",
]


def _empty_counts(eb):
    raw = eb["primary_category_counts"]
    out = {
        "COPD/emphysema":                  raw.get("COPD/emphysema", 0),
        "pulmonary fibrosis/ILD":          raw.get("pulmonary fibrosis/ILD", 0),
        "scoliosis/kyphosis":              raw.get("scoliosis/kyphosis", 0),
        "__OOV_OTHER__":   sum(raw.get(k, 0) for k in OOV_OTHER_MEMBERS),
        "__VOCAB_MISS__":  sum(raw.get(k, 0) for k in VOCAB_MISS_MEMBERS),
        "explicit-normal (CheXpert miss)": raw.get("explicit-normal (CheXpert miss)", 0),
        "other-unclassified":              raw.get("other-unclassified", 0),
    }
    accounted = {"COPD/emphysema", "pulmonary fibrosis/ILD", "scoliosis/kyphosis",
                 "explicit-normal (CheXpert miss)", "other-unclassified"} \
                | set(OOV_OTHER_MEMBERS) | set(VOCAB_MISS_MEMBERS)
    leftover = set(raw.keys()) - accounted
    out["other-unclassified"] += sum(raw[k] for k in leftover)
    return out


def Figure5A(cfg, out_dir):
    bk = _load_json(cfg["block_k"])
    iters_wanted = [0, 1, 5, 10, 30, 50, 70, 100]
    iters = [k for k in bk["probe_iters"] if k in iters_wanted]
    n_total = bk["n_studies"]

    cat_keys, cat_labels, cat_colors = zip(*EMPTY_CATS)
    counts = np.zeros((len(iters), len(cat_keys)), dtype=int)
    for i, k in enumerate(iters):
        ext = _empty_counts(bk[f"iter_{k}"]["empty_breakdown"])
        for j, ck in enumerate(cat_keys):
            counts[i, j] = ext[ck]
    fracs = counts / float(n_total)

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_TALL_H + 0.3)
    x = np.arange(len(iters))
    bottom = np.zeros(len(iters))
    for j, (lbl, col) in enumerate(zip(cat_labels, cat_colors)):
        ax.bar(x, fracs[:, j], bottom=bottom, width=0.62, color=col,
               edgecolor="white", linewidth=0.5, label=lbl)
        bottom += fracs[:, j]

    for xi, top in zip(x, bottom):
        ax.text(xi, top + 0.004, f"{100*top:.1f}%",
                ha="center", va="bottom", fontsize=8, color="#444")

    ax.set_xticks(x)
    ax.set_xticklabels([f"$k{{=}}{i}$" for i in iters])
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel(f"Fraction of cohort ($N{{=}}{n_total}$)")
    ax.set_title("Composition of the OCV (empty CheXpert-profile) class")
    ax.set_ylim(0, bottom.max() * 1.18)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5),
              fontsize=7.5, frameon=False, handlelength=1.0,
              handletextpad=0.5, borderaxespad=0.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, out_dir, "Figure5A", cfg["pdf"])


def Figure5B(cfg, out_dir):
    bk = _load_json(cfg["block_k"])
    iters = bk["probe_iters"]
    n_total = bk["n_studies"]
    cat_keys, cat_labels, cat_colors = zip(*EMPTY_CATS)
    counts = np.zeros((len(iters), len(cat_keys)), dtype=int)
    for i, k in enumerate(iters):
        ext = _empty_counts(bk[f"iter_{k}"]["empty_breakdown"])
        for j, ck in enumerate(cat_keys):
            counts[i, j] = ext[ck]
    fracs = counts / float(n_total)

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.5)
    for j, (lbl, col) in enumerate(zip(cat_labels, cat_colors)):
        lw = 1.7 if cat_keys[j] == "COPD/emphysema" else 1.0
        ms = 5 if cat_keys[j] == "COPD/emphysema" else 3.5
        ax.plot(iters, fracs[:, j], marker="o", ms=ms, lw=lw, color=col, label=lbl)
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("Fraction of cohort")
    ax.set_title("Per-OCV-category cohort fraction across $K{=}100$")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5),
              fontsize=7.5, frameon=False, handlelength=1.5,
              handletextpad=0.5, borderaxespad=0.5)
    fig.tight_layout()
    _save(fig, out_dir, "Figure5B", cfg["pdf"])


# ════════════════════════════════════════════════════════════════════════════
#  Fig 5 — Two-timescale Lyapunov
#
#  Headline scalar: saturated log-dispersion C = mean over k in [lo, hi] of
#  k * λ_a(k). Physically: log of asymptotic seed-spread ratio. C > 0 ⇔
#  bounded attractor with finite local volume. k-independent (averaged).
# ════════════════════════════════════════════════════════════════════════════

def Figure4B(cfg, out_dir):
    """Combined two-timescale Lyapunov panel:
      - 20 per-anchor λ_a(k) traces (light red, transparent)
      - Cohort mean λ_a(k) (bold red)  — within-anchor (same anchor, diff seeds)
      - λ_sys(k) (bold blue)           — cross-anchor pairwise divergence
    All on the same axes. y-axis is symmetric-log (linthresh=0.005) so the
    near-zero λ_sys trajectory is visible alongside the larger per-anchor
    transient. No legend in the panel; saved separately as Figure4B_legend.png.
    """
    L = cfg["lyapunov"]
    arrs = L["traj_array"]
    K = L["K_max"]
    ks = np.arange(K + 1)
    mean_a = arrs.mean(axis=0)
    sys_t = L["lambda_sys_per_k"]

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.7)

    for row in arrs:
        ax.plot(ks[1:], row[1:], color=C_LANC_LIGHT, lw=0.7, alpha=0.55, zorder=2)

    ax.plot(ks[1:], mean_a[1:], color=C_LANC, lw=2.0,
            marker="o", ms=2.8, zorder=4)

    if sys_t is not None:
        ax.plot(ks[1:], sys_t[1:], color=C_LSYS, lw=2.0,
                marker="s", ms=2.8, zorder=4)
    else:
        print("  WARNING: lambda_sys_per_k missing — only asymptotic point shown.")
        ax.scatter([K], [L["lambda_sys_final"]], color=C_LSYS, s=45,
                   marker="s", zorder=4)

    ax.axhline(0, color=C_ZERO, lw=0.7, ls="--", alpha=0.6)

    from matplotlib.ticker import FuncFormatter, FixedLocator
    ax.set_yscale("symlog", linthresh=0.01, linscale=0.6)
    arr_max = float(np.nanmax(arrs[:, 1:]))
    sys_min = float(np.nanmin(sys_t[1:])) if sys_t is not None else L["lambda_sys_final"]
    ax.set_ylim(min(sys_min * 1.6, -0.005), arr_max * 1.15)
    # Major ticks at 0.5, 0.1, 0.01, 0, and the lambda_sys final value
    yticks = [0.5, 0.1, 0.01, 0.0]
    if sys_min < -0.005:
        yticks.append(round(sys_min, 4))
    ax.yaxis.set_major_locator(FixedLocator(sorted(set(yticks))))
    ax.yaxis.set_minor_locator(FixedLocator([]))   # suppress minor-tick clutter
    def _fmt_dec(v, _):
        if abs(v) < 1e-9:  return "0"
        if abs(v) < 0.01:  return f"{v:.4f}".rstrip("0").rstrip(".")
        if abs(v) < 1:     return f"{v:.2f}".rstrip("0").rstrip(".")
        return f"{v:.1f}"
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_dec))

    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel(r"Finite-time Lyapunov exponent  (symlog)")
    ax.set_title("Two-timescale Lyapunov: within-anchor divergence above, cohort contraction below")
    ax.set_xlim(0, K)
    fig.tight_layout()
    _save(fig, out_dir, "Figure4B", cfg["pdf"])
    _save_lyapunov_legend(out_dir, cfg)


def _save_lyapunov_legend(out_dir, cfg):
    """Standalone legend + numerical summary for Figure4B."""
    L = cfg["lyapunov"]
    K = L["K_max"]
    n_anchors = L["n_anchors"]
    n_pos = int(np.sum(L["lambda_a_final_per_anchor"] > 0))

    fig = plt.figure(figsize=(3.8, 3.4))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.97
    ax.text(0.04, y, "Curves", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.09
    ax.plot([0.06, 0.20], [y, y], color=C_LANC_LIGHT, lw=0.9, alpha=0.7)
    ax.text(0.23, y, f"Per-anchor $\\bar\\lambda_a(k)$  ({n_anchors} traces)",
            fontsize=9.5, va="center")

    y -= 0.09
    ax.plot([0.06, 0.20], [y, y], color=C_LANC, lw=2.2)
    ax.scatter([0.13], [y], color=C_LANC, s=22, marker="o", zorder=3)
    ax.text(0.23, y, r"Cohort mean $\langle\bar\lambda_a\rangle(k)$  (within-anchor)",
            fontsize=9.5, va="center")

    y -= 0.09
    if L["lambda_sys_per_k"] is not None:
        ax.plot([0.06, 0.20], [y, y], color=C_LSYS, lw=2.2)
        ax.scatter([0.13], [y], color=C_LSYS, s=22, marker="s", zorder=3)
    else:
        ax.scatter([0.13], [y], color=C_LSYS, s=40, marker="s")
    ax.text(0.23, y, r"$\lambda_{\rm sys}(k)$  (cross-anchor pairwise)",
            fontsize=9.5, va="center")

    y -= 0.09
    ax.plot([0.06, 0.20], [y, y], color=C_ZERO, lw=0.8, ls="--")
    ax.text(0.23, y, "zero", fontsize=9, va="center", color="#666")

    y -= 0.13
    ax.text(0.04, y, f"At $K{{=}}{K}$", fontweight="bold", fontsize=10.5, va="top")
    y -= 0.08
    ax.text(0.06, y,
            rf"$\langle\bar\lambda_a\rangle = {L['lambda_a_final_mean']:+.4f}$",
            fontsize=9.5, va="center")
    y -= 0.07
    ax.text(0.06, y,
            rf"95% CI $[{L['lambda_a_final_lo']:+.4f},\,{L['lambda_a_final_hi']:+.4f}]$",
            fontsize=8.5, va="center", color="#555")
    y -= 0.07
    ax.text(0.06, y,
            f"{n_pos}/{n_anchors} anchors with $\\bar\\lambda_a > 0$",
            fontsize=8.5, va="center", color="#555")
    y -= 0.09
    ax.text(0.06, y,
            rf"$\lambda_{{\rm sys}} = {L['lambda_sys_final']:+.4f}$",
            fontsize=9.5, va="center")
    y -= 0.07
    ax.text(0.06, y,
            rf"$V(z)$ monotone-decreasing fraction: ${L['monotone_frac']:.2f}$",
            fontsize=8.5, va="center", color="#555")

    fig.savefig(out_dir / "Figure4B_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "Figure4B_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → Figure4B_legend.png")


def Figure4C(cfg, out_dir):
    """Path tortuosity T = path length / endpoint distance, vs probe K.
    Plotted as median ± IQR (P25–P75 band) for both modalities. Median is
    robust to anchor-level L/D blow-ups that crush the mean (when a
    trajectory accidentally lands near its origin, individual anchor T
    can spike by orders of magnitude — see tortuosity_n_outliers_5x).

    Linear growth in K = bounded random-walk fingerprint.
    """
    lh = _load_json(cfg["long_horizon"])
    if "A" not in lh:
        raise RuntimeError("Block A not in long_horizon_results.json.")
    img = lh["A"]["image"]; txt = lh["A"]["text"]
    ks = np.array(sorted(int(k) for k in img.keys()))

    sample = img[str(ks[0])]
    if "tortuosity_median" not in sample:
        raise RuntimeError(
            "tortuosity_median missing from long_horizon_results.json.\n"
            "  → run analysis/long_horizon.py --blocks A "
            "(writes median, p25, p75, p10, p90)."
        )

    def _pull(d, key):
        return np.array([d[str(k)][key] for k in ks])

    T_img_med, T_img_p25, T_img_p75 = (_pull(img, k) for k in
                                       ["tortuosity_median", "tortuosity_p25", "tortuosity_p75"])
    T_txt_med, T_txt_p25, T_txt_p75 = (_pull(txt, k) for k in
                                       ["tortuosity_median", "tortuosity_p25", "tortuosity_p75"])

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.4)

    ax.fill_between(ks, T_img_p25, T_img_p75, color=C_IMG, alpha=0.15, lw=0,
                    label="Image IQR (P25–P75)")
    ax.fill_between(ks, T_txt_p25, T_txt_p75, color=C_TXT, alpha=0.15, lw=0,
                    label="Text IQR (P25–P75)")
    ax.plot(ks, T_img_med, marker="o", ms=4, lw=1.6, color=C_IMG, label="Image median")
    ax.plot(ks, T_txt_med, marker="s", ms=4, lw=1.6, color=C_TXT, label="Text median")

    ax.axhline(1, color="#666", lw=0.7, ls="--", alpha=0.6)


    ymax = float(max(T_img_p75.max(), T_txt_p75.max())) * 1.18
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Iteration $K$ (probe endpoint)")
    ax.set_ylabel(r"Tortuosity $T = $ path length $/$ endpoint distance")
    ax.set_title("Tortuosity grows linearly with horizon: bounded random-walk fingerprint")
    ax.set_xticks([k for k in [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] if k <= ks.max()])
    ax.legend(loc="lower right", fontsize=7.5, ncol=2, columnspacing=1.0)
    ax.grid(False)
    fig.tight_layout()
    _save(fig, out_dir, "Figure4C", cfg["pdf"])


# ════════════════════════════════════════════════════════════════════════════
#  Fig 6 — Long-horizon dynamics  (no Lyapunov-prediction overlays)
# ════════════════════════════════════════════════════════════════════════════

def Figure4A(cfg, out_dir):
    """H(K) two-regime entropy: fast contraction phase, then stochastic
    mixing floor. Panel only — legend (regime shading + reference markers)
    saved separately as Figure4A_legend.png.
    """
    bk = _load_json(cfg["block_k"])
    ks, H, distinct = _entropy_curve(bk)
    N = bk["n_studies"]

    K_contract = _detect_k_contract(ks, H, floor_window=(50, 100), floor_tolerance=1.05)
    mask_floor = (ks >= 50) & (ks <= ks.max())   # floor window: probe iterations k >= 50 (after K_contract)
    H_floor_med = float(np.median(H[mask_floor])) if mask_floor.any() else float(H.min())
    H_floor_lo  = float(H[mask_floor].min())     if mask_floor.any() else float(H.min())
    H_floor_hi  = float(H[mask_floor].max())     if mask_floor.any() else float(H.min())

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.7)
    H_lo = float(min(H.min() - 0.3, H_floor_lo - 0.2))
    H_hi = float(H[0] + 0.3)

    ax.axvspan(0, K_contract, color=C_LSYS, alpha=0.07, zorder=0)
    ax.axvspan(K_contract, ks.max(), color=C_LANC, alpha=0.07, zorder=0)
    ax.axhspan(H_floor_lo, H_floor_hi, color="#888", alpha=0.10, zorder=0,
               xmin=K_contract / ks.max(), xmax=1.0)

    ax.axvline(K_contract, color=C_LANC, lw=1.4, ls="-", alpha=0.7, zorder=2)
    ax.plot(ks, H, marker="o", ms=4, lw=1.4, color="#222", zorder=4)
    ax.plot([K_contract, ks.max()], [H_floor_med, H_floor_med],
            color="#666", lw=0.8, ls="-.", zorder=3, alpha=0.7)

    ax.set_xlabel("Iteration $K$")
    ax.set_ylabel("Profile entropy $H(K)$ [bits]")
    ax.set_title("Two regimes: fast contraction, then stochastic mixing floor")
    ax.set_xlim(-2, ks.max() + 2)
    ax.set_ylim(H_lo, H_hi)
    fig.tight_layout()
    _save(fig, out_dir, "Figure4A", cfg["pdf"])

    _save_entropy_legend(out_dir, cfg, K_contract, H_floor_med,
                         H_floor_lo, H_floor_hi, N, ks.max())


def _save_entropy_legend(out_dir, cfg, K_contract, H_floor_med,
                         H_floor_lo, H_floor_hi, N, K_max):
    fig = plt.figure(figsize=(3.6, 2.6))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.95
    ax.text(0.04, y, "Curve & regimes", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color="#222", lw=1.6, marker="o", ms=4)
    ax.text(0.23, y, "Profile entropy $H(K)$", fontsize=9.5, va="center")

    y -= 0.11
    ax.add_patch(plt.Rectangle((0.06, y - 0.025), 0.14, 0.05,
                               color=C_LSYS, alpha=0.20))
    ax.text(0.23, y, "Fast contraction phase", fontsize=9.5, va="center")

    y -= 0.11
    ax.add_patch(plt.Rectangle((0.06, y - 0.025), 0.14, 0.05,
                               color=C_LANC, alpha=0.20))
    ax.text(0.23, y, "Stochastic mixing floor", fontsize=9.5, va="center")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color=C_LANC, lw=1.6)
    ax.text(0.23, y, fr"$K_{{\rm contract}} = {K_contract}$", fontsize=9.5, va="center")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color="#666", lw=0.9, ls="-.")
    ax.text(0.23, y, f"Floor median $= {H_floor_med:.2f}$ bits",
            fontsize=9.5, va="center")

    y -= 0.13
    ax.text(0.04, y, f"$N{{=}}{N}$, $K_{{\\max}}{{=}}{K_max}$",
            fontsize=8.5, va="top", color="#555")
    y -= 0.08
    ax.text(0.04, y, f"floor range: $[{H_floor_lo:.2f},\\,{H_floor_hi:.2f}]$ bits",
            fontsize=8.5, va="top", color="#555")

    fig.savefig(out_dir / "Figure4A_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "Figure4A_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → Figure4A_legend.png")


def Figure4D(cfg, out_dir):
    """Block-J late-window autocorrelation vs lag, image and text modalities.
    Random baseline = autocorrelation between two unrelated trajectory steps
    in the same embedding space (cosine-similarity floor in high-dim).
    τ_mix = smallest lag where autocorrelation reaches the baseline.
    Panel only — legend saved separately as Figure4D_legend.png.
    """
    lh = _load_json(cfg["long_horizon"])
    if "J" not in lh:
        raise RuntimeError("Block J not in long_horizon_results.json.")
    J_img = lh["J"]["image"]; J_txt = lh["J"]["text"]
    lags = np.asarray(J_img["lags"], dtype=int)
    ac_img = np.asarray(J_img["autocorr_late_mean"], dtype=float)
    ac_txt = np.asarray(J_txt["autocorr_late_mean"], dtype=float)
    rb_img = float(J_img["random_pair_autocorr"])
    rb_txt = float(J_txt["random_pair_autocorr"])
    tau_img = J_img.get("tau_mix_iters")
    tau_txt = J_txt.get("tau_mix_iters")

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.5)
    ax.plot(lags, ac_img, marker="o", ms=3.5, lw=1.4, color=C_IMG)
    ax.plot(lags, ac_txt, marker="s", ms=3.5, lw=1.4, color=C_TXT)
    ax.axhline(rb_img, color=C_IMG, lw=0.8, ls=":", alpha=0.65)
    ax.axhline(rb_txt, color=C_TXT, lw=0.8, ls=":", alpha=0.65)
    if tau_img is not None:
        ax.axvline(int(tau_img), color=C_IMG, lw=0.9, ls="-.", alpha=0.7)
    if tau_txt is not None:
        ax.axvline(int(tau_txt), color=C_TXT, lw=0.9, ls="-.", alpha=0.7)

    ax.set_xlabel("Lag $\\ell$ (iterations)")
    ax.set_ylabel("Late-window autocorrelation")
    ax.set_title("Step-to-step memory persists well above random baseline")
    ax.set_xlim(0, lags.max() + 2)
    ax.set_ylim(0, max(float(ac_img.max()), float(ac_txt.max())) * 1.1)
    fig.tight_layout()
    _save(fig, out_dir, "Figure4D", cfg["pdf"])

    _save_autocorr_legend(out_dir, cfg, rb_img, rb_txt, tau_img, tau_txt,
                          lags.max())


def _save_autocorr_legend(out_dir, cfg, rb_img, rb_txt, tau_img, tau_txt, max_lag):
    fig = plt.figure(figsize=(3.6, 2.8))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.95
    ax.text(0.04, y, "Curves", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color=C_IMG, lw=1.6)
    ax.scatter([0.13], [y], color=C_IMG, s=20, marker="o", zorder=3)
    ax.text(0.23, y, "Image autocorrelation", fontsize=9.5, va="center")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color=C_TXT, lw=1.6)
    ax.scatter([0.13], [y], color=C_TXT, s=20, marker="s", zorder=3)
    ax.text(0.23, y, "Text autocorrelation",  fontsize=9.5, va="center")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color=C_IMG, lw=0.9, ls=":")
    ax.text(0.23, y, f"Image random baseline ({rb_img:.2f})",
            fontsize=9, va="center")

    y -= 0.10
    ax.plot([0.06, 0.20], [y, y], color=C_TXT, lw=0.9, ls=":")
    ax.text(0.23, y, f"Text random baseline ({rb_txt:.2f})",
            fontsize=9, va="center")

    y -= 0.11
    ax.plot([0.13, 0.13], [y - 0.02, y + 0.02], color="#666", lw=0.9, ls="-.")
    ax.text(0.23, y, r"Mixing time $\tau_{\rm mix}$", fontsize=9.5, va="center")

    y -= 0.13
    img_str = (f"$\\tau_{{\\rm mix}}^{{\\rm img}} = {int(tau_img)}$"
               if tau_img is not None else
               f"$\\tau_{{\\rm mix}}^{{\\rm img}} > {max_lag}$")
    txt_str = (f"$\\tau_{{\\rm mix}}^{{\\rm txt}} = {int(tau_txt)}$"
               if tau_txt is not None else
               f"$\\tau_{{\\rm mix}}^{{\\rm txt}} > {max_lag}$")
    ax.text(0.04, y, img_str, fontsize=9.5, va="top", color=C_IMG)
    y -= 0.08
    ax.text(0.04, y, txt_str, fontsize=9.5, va="top", color=C_TXT)

    fig.savefig(out_dir / "Figure4D_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "Figure4D_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → Figure4D_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  Registry & dispatcher
# ════════════════════════════════════════════════════════════════════════════

PANELS = {
    "Figure2A": Figure2A,
    "Figure2B": Figure2B,
    "Figure2C": Figure2C,
    "Figure2D": Figure2D,
    "Figure3A": Figure3A,
    "Figure3B": Figure3B,
    "Figure3C": Figure3C,
    "Figure3D": Figure3D,
    "Figure5A": Figure5A,
    "Figure5B": Figure5B,
    "Figure4B": Figure4B,
    "Figure4C": Figure4C,
    "Figure4A": Figure4A,
    "Figure4D": Figure4D,
}

# Panels that need Lyapunov data preloaded
LYAP_PANELS = {"Figure4B"}


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", default="all",
                   help='"all" or comma-separated panel keys')
    p.add_argument("--out_dir",       default=DEFAULTS["out_dir"])
    p.add_argument("--block_k",       default=DEFAULTS["block_k"])
    p.add_argument("--analysis_json", default=DEFAULTS["analysis_json"])
    p.add_argument("--long_horizon",  default=DEFAULTS["long_horizon"])
    p.add_argument("--retrieval_json", default=DEFAULTS["retrieval_json"],
                   help="identity_retrieval.json of the main run (Figure3C, Figure3D)")
    p.add_argument("--pdf", action="store_true",
                   help="Also save PDF copies alongside PNGs")
    p.add_argument("--list", action="store_true", help="List panels and exit")
    args = p.parse_args()

    if args.list:
        for k in PANELS:
            print(f"  {k}")
        return

    apply_style()

    cfg = {
        "block_k":        args.block_k,
        "analysis_json":  args.analysis_json,
        "long_horizon":   args.long_horizon,
        "retrieval_json": args.retrieval_json,
        "pdf":            args.pdf,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.panels == "all":
        keys = list(PANELS.keys())
    else:
        keys = [k.strip() for k in args.panels.split(",") if k.strip()]
        unknown = [k for k in keys if k not in PANELS]
        if unknown:
            print(f"ERROR: unknown panel(s): {unknown}")
            print(f"Available: {list(PANELS.keys())}")
            sys.exit(1)

    # Pre-load Lyapunov data once if any panel needs it
    if any(k in LYAP_PANELS for k in keys):
        cfg["lyapunov"] = _load_lyapunov(cfg)
        L = cfg["lyapunov"]
        K = L["K_max"]
        print(f"[main] Lyapunov summary (from analysis_results.json Block B):")
        print(f"  K_max                                  = {K}")
        print(f"  n_anchors                              = {L['n_anchors']}")
        print(f"  λ_sys final  (cross-anchor, K={K})   = {L['lambda_sys_final']:+.4f}")
        if L["lambda_sys_per_k"] is not None:
            sys_t = L["lambda_sys_per_k"]
            print(f"  λ_sys trajectory length              = {len(sys_t)}  "
                  f"(min {sys_t[1:].min():+.4f}, max {sys_t[1:].max():+.4f})")
        else:
            print(f"  λ_sys trajectory                     = MISSING "
                  f"(run analysis/dynamics.py --blocks B)")
        print(f"  <λ_a> at K={K}                       = {L['lambda_a_final_mean']:+.4f}  "
              f"95% CI [{L['lambda_a_final_lo']:+.4f}, {L['lambda_a_final_hi']:+.4f}]  "
              f"({int(np.sum(L['lambda_a_final_per_anchor']>0))}/{L['n_anchors']} positive)")
        print(f"  monotone V(z) fraction                 = {L['monotone_frac']:.4f}")
        print(f"  basin radius (95th pct)                = {L['basin_radius_p95']:.3f}")

    print(f"[main] Generating {len(keys)} panel(s) → {out_dir}")
    for k in keys:
        print(f"[{k}]")
        try:
            PANELS[k](cfg, out_dir)
        except Exception as e:
            print(f"  ✗ FAILED: {type(e).__name__}: {e}")
    print(f"[main] Done.")


"""
Supplementary panels (--set supp) and the main-text panels drawn from supplementary data. Each panel is one
PNG; legends are saved separately where possible.

Panels (paper item in brackets)
-------------------------------
    Figure5C     log-fold change vs GT, 14 CheXpert labels × probe K           [Figure 5C]
    Figure5D      selected label positive-rate trajectories                     [Figure 5D]
    Figure6BC            reader matching accuracy (left) and taxonomy agreement (right)  [Figure 6B,C]
    Figure6DE               MedCLIP-XR-512 vs BiomedCLIP: normalised gap, R@10 vs chance   [Figure 6D,E]
    Figure6FG             MAIRA-2 vs CheXagent-2-3b loop on the same 100 anchors          [Figure 6F,G]
    FigureS1             dependence on the real study and on the first output vs k       [Figure S1]
    FigureS2          KSG calibration on synthetic Gaussians + kNN sensitivity        [Figure S2]
    FigureS3         divergence-rate estimator vs horizon, synthetic and medical     [Figure S3]
    FigureS4     cosine to the anchor under guidance s ∈ {2, 7}, steps T ∈ {25, 50} [Figure S4]
    FigureS5                gap statistic, Bernoulli vs column-permutation null            [Figure S5]
    FigureS6     silhouette / gap / HDBSCAN at 256-d, PCA-20, PCA-50             [Figure S6]
    FigureS7   GT pathology vs embedding clusters, permutation test            [Figure S7]
    FigureS8           finding frequencies, GT vs K = 100 empty-profile reports       [Figure S8]
    FigureS9        kNN distance to the observer training embeddings              [Figure S9]
    FigureS9_exemplar      exemplar trajectories + cohort kNN histograms (needs the run   [Figure S9]
                                 folder and the reference corpus: --main_dir, --ref_dir)
    FigureS10A       distance from the first iterate z_0 vs K                      [Figure S10]
    FigureS10B             step size ‖z_K − z_{K-1}‖ vs K                                 [Figure S10]
    FigureS11        late-window position autocorrelation and kNN-Jaccard vs lag    [Figure S11]

Usage
-----
    python figures/make_figures.py --set supp --panels all
    python figures/make_figures.py --set supp --panels Figure5C,Figure5D
    python figures/make_figures.py --set supp --panels FigureS9_exemplar \\
        --main_dir $RESULTS_DIR/chexgen_long \\
        --ref_dir  $REF_EMB_DIR
"""


# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse
import json
import os
import sys
import pickle
from glob import glob
from pathlib import Path

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42  # TrueType fonts in PDF output
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import numpy as np

from style import (
    apply_style, new_panel, save_legend_variants,
    PANEL_FULL_W, PANEL_HALF_W, PANEL_DEFAULT_H,
    C_GT, C_ITER0, C_ITERK,
    C_IMG, C_TXT,
    C_ALT_OBS_IMG, C_ALT_OBS_TXT, C_ALT_GEN_IMG, C_ALT_GEN_TXT, C_NEUTRAL,
    C_LSYS, C_LANC, C_LANC_LIGHT,
    C_OOV_DOMINANT, C_OOV_FIBROSIS, C_OOV_SCOLIOSIS, C_OOV_OTHER,
    C_NORMAL, C_RESIDUAL,
    C_ELEVATOR, C_AMPLIFIED, C_PRESERVED, C_DIFFUSE, C_NOVEL,
    C_ANNOT, C_PRED, C_ZERO, C_NULL,
    shorten_label,
)


# ════════════════════════════════════════════════════════════════════════════
#  Path defaults
# ════════════════════════════════════════════════════════════════════════════
_AN = str(repo_config.ANALYSIS_DIR)
_RS = str(repo_config.RESULTS_DIR)
DEFAULTS_supp = {
    "block_k":        _AN + "/block_K_results.json",
    "analysis_json":  _AN + "/analysis_results.json",
    "long_horizon":   _AN + "/long_horizon_results.json",
    "geom_summary":   _AN + "/I_geometry_summary.json",
    "mi_calibration": _AN + "/mi_calibration.json",
    "lyap_synthetic": _AN + "/lyapunov_synthetic.json",
    "sweep_cfg":      _RS + "/chexgen_cfg_sweep/sweep_summary.json",
    "sweep_step":     _RS + "/chexgen_step_sweep/sweep_summary.json",
    "retrieval_json":            _AN + "/identity_retrieval/main/identity_retrieval.json",
    "retrieval_biomedclip_json": _AN + "/identity_retrieval/biomedclip/identity_retrieval.json",
    "retrieval_chexagent_json":  _AN + "/identity_retrieval/chexagent/identity_retrieval.json",
    "retrieval_shared100_json":  _AN + "/identity_retrieval/shared100/identity_retrieval.json",
    "clinician_json": _AN + "/reader_study/results.json",
    "out_dir":        _AN + "/figures_supp",
    "main_dir":       _RS + "/chexgen_long",                   # trajectory dir (only for the UMAP panel)
    "ref_dir":        str(repo_config.REF_EMB_DIR),           # reference embeddings (only for the UMAP panel)
}


# ════════════════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════════════════

def _load_json_supp(path):
    with open(path) as f:
        return json.load(f)


def _save_supp(fig, out_dir, name, also_pdf=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.1)
    if also_pdf:
        fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.1)
    # panels with an in-axes legend also get <name>_naked.png and <name>_legend.png
    extra = save_legend_variants(fig, out_dir, name, also_pdf=also_pdf, pad=0.1)
    plt.close(fig)
    print(f"  → {png.name}" + (f"  (+ {', '.join(extra)})" if extra else ""))


def _bootstrap_mean_ci_supp(values, n_boot=5000, ci=0.95, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    arr = np.asarray(values, dtype=float)
    means = np.array([rng.choice(arr, size=len(arr), replace=True).mean()
                      for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    return float(arr.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


# ════════════════════════════════════════════════════════════════════════════
#  S1 — Trajectory geometry per K (Block A)
# ════════════════════════════════════════════════════════════════════════════

def _block_a_per_k(lh, modality, field):
    img = lh["A"][modality]
    ks = np.array(sorted(int(k) for k in img.keys()))
    vals = np.array([img[str(k)][field] for k in ks])
    return ks, vals


def FigureS10A(cfg, out_dir):
    """Distance from the first iterate, d_K = ‖z_K − z_0‖ (Block A of
    analysis/long_horizon.py; z_0 is the first generated state, NOT the real
    study), vs K. Plateaus around k≈5–10 in both modalities."""
    lh = _load_json_supp(cfg["long_horizon"])
    if "A" not in lh:
        raise RuntimeError("Block A missing in long_horizon_results.json")

    ks, d_img_mean = _block_a_per_k(lh, "image", "d_K_mean")
    _,  d_img_std  = _block_a_per_k(lh, "image", "d_K_std")
    _,  d_txt_mean = _block_a_per_k(lh, "text",  "d_K_mean")
    _,  d_txt_std  = _block_a_per_k(lh, "text",  "d_K_std")

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.4)
    ax.fill_between(ks, d_img_mean - d_img_std, d_img_mean + d_img_std,
                    color=C_IMG, alpha=0.15, lw=0)
    ax.fill_between(ks, d_txt_mean - d_txt_std, d_txt_mean + d_txt_std,
                    color=C_TXT, alpha=0.15, lw=0)
    ax.plot(ks, d_img_mean, marker="o", ms=3.5, lw=1.5, color=C_IMG, label="Image")
    ax.plot(ks, d_txt_mean, marker="s", ms=3.5, lw=1.5, color=C_TXT, label="Text")
    ax.set_xlabel("Iteration $K$")
    ax.set_ylabel(r"$\|z_K - z_0\|_2$  ($z_0$: first iterate)")
    ax.set_title("Distance from the first iterate saturates by $K\\!\\sim\\!10$, then stays bounded")
    ax.set_xticks([k for k in [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] if k <= ks.max()])
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(False)
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS10A", cfg["pdf"])


def FigureS10B(cfg, out_dir):
    """Per-iteration step size ‖z_K − z_{K-1}‖. Tiny, bounded, signals random
    walk on the attractor not free diffusion."""
    lh = _load_json_supp(cfg["long_horizon"])
    if "A" not in lh:
        raise RuntimeError("Block A missing in long_horizon_results.json")

    ks, s_img_mean = _block_a_per_k(lh, "image", "step_K_mean")
    _,  s_img_std  = _block_a_per_k(lh, "image", "step_K_std")
    _,  s_txt_mean = _block_a_per_k(lh, "text",  "step_K_mean")
    _,  s_txt_std  = _block_a_per_k(lh, "text",  "step_K_std")

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.4)
    ax.fill_between(ks, s_img_mean - s_img_std, s_img_mean + s_img_std,
                    color=C_IMG, alpha=0.15, lw=0)
    ax.fill_between(ks, s_txt_mean - s_txt_std, s_txt_mean + s_txt_std,
                    color=C_TXT, alpha=0.15, lw=0)
    ax.plot(ks, s_img_mean, marker="o", ms=3.5, lw=1.5, color=C_IMG, label="Image")
    ax.plot(ks, s_txt_mean, marker="s", ms=3.5, lw=1.5, color=C_TXT, label="Text")
    ax.set_xlabel("Iteration $K$")
    ax.set_ylabel(r"Step size  $\|z_K - z_{K-1}\|_2$")
    ax.set_title("Per-iteration step size: small and bounded across the horizon")
    ax.set_xticks([k for k in [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] if k <= ks.max()])
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(False)
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS10B", cfg["pdf"])


# ════════════════════════════════════════════════════════════════════════════
#  S2 — Per-pathology survival hierarchy (block_K_results)
# ════════════════════════════════════════════════════════════════════════════

def _build_pathology_matrix(bk):
    """Returns labels (M,), probe_ks (T,), and matrix M of shape (M, T) where
    M[i,k] = positive_rate of label i at probe-K probe_ks[k]. Plus gt rates."""
    labels = bk["label_names"]
    probe_ks = sorted(int(k) for k in bk["probe_iters"])
    mat = np.zeros((len(labels), len(probe_ks)))
    for j, k in enumerate(probe_ks):
        sl = bk[f"iter_{k}"]["single_label"]
        for i, lbl in enumerate(labels):
            mat[i, j] = sl.get(lbl, {}).get("positive_rate", 0.0)
    gt_rates = np.array([bk["gt"]["single_label"].get(lbl, {}).get("positive_rate", 0.0)
                         for lbl in labels])
    return np.array(labels), np.array(probe_ks), mat, gt_rates


def Figure5C(cfg, out_dir):
    """log2(positive_rate / GT_rate) per pathology per probe-K. Red ⇒ inflated;
    blue ⇒ depleted. Sorted by inflation at the largest K."""
    bk = _load_json_supp(cfg["block_k"])
    labels, ks, mat, gt = _build_pathology_matrix(bk)
    eps = 1e-3
    log_fold = np.log2((mat + eps) / (gt[:, None] + eps))   # (M, T)

    # Sort by max log-fold across iterations (most-inflated first)
    order = np.argsort(-log_fold[:, -1])
    labels_s = labels[order]
    log_fold_s = log_fold[order]
    gt_s = gt[order]

    vmax = float(np.nanmax(np.abs(log_fold_s)))
    vmax = min(vmax, 4.0)   # cap for legibility

    fig, ax = new_panel(width=PANEL_FULL_W + 1.0, height=PANEL_DEFAULT_H + 1.5)
    im = ax.imshow(log_fold_s, aspect="auto", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax,
                   extent=[ks[0] - 0.5, ks[-1] + 0.5,
                           len(labels_s) - 0.5, -0.5])
    ax.set_yticks(range(len(labels_s)))
    ax.set_yticklabels([f"{l}  (GT={100*gt_s[i]:.0f}%)" for i, l in enumerate(labels_s)],
                       fontsize=8)
    ax.set_xlabel("Iteration $K$")
    ax.set_xticks([k for k in [0, 5, 10, 20, 30, 50, 70, 100] if k <= ks.max()])
    ax.set_title(r"Per-pathology survival vs ground truth   $\log_2(\mathrm{rate}_K\,/\,\mathrm{rate}_{\mathrm{GT}})$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\log_2$ fold change", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save_supp(fig, out_dir, "Figure5C", cfg["pdf"])


def Figure5D(cfg, out_dir):
    """Selected pathology positive-rate trajectories vs K, with GT references.
    Legend saved separately as Figure5D_legend.png to keep the panel clean."""
    bk = _load_json_supp(cfg["block_k"])
    labels, ks, mat, gt = _build_pathology_matrix(bk)

    final_fold = np.log2((mat[:, -1] + 1e-3) / (gt + 1e-3))
    order = np.argsort(-final_fold)
    keep = [int(order[0]), int(order[1]), int(order[-1]), int(order[-2])]
    canon = ["Cardiomegaly", "Support Devices", "Lung Opacity"]
    for c in canon:
        if c in labels.tolist():
            keep.append(labels.tolist().index(c))
    keep = list(dict.fromkeys(keep))[:7]

    palette = ["#C73E1D", "#E69138", "#2E7D87", "#7E4196", "#5D8C4F", "#21295C", "#888888"]

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.6)
    for j, idx in enumerate(keep):
        rates = mat[idx]
        ax.plot(ks, rates, marker="o", ms=3, lw=1.4,
                color=palette[j % len(palette)])
        ax.axhline(gt[idx], color=palette[j % len(palette)],
                   ls="--", lw=1.0, alpha=0.75)
    ax.set_xlabel("Iteration $K$")
    ax.set_ylabel("Cohort positive rate")
    ax.set_title("Per-pathology survival trajectories: amplification, decay, novelty")
    ax.set_xticks([k for k in [0, 5, 10, 20, 30, 50, 70, 100] if k <= ks.max()])
    ax.grid(False)
    fig.tight_layout()
    _save_supp(fig, out_dir, "Figure5D", cfg["pdf"])

    _save_pathology_curves_legend(out_dir, cfg, labels, gt, keep, palette)


def _save_pathology_curves_legend(out_dir, cfg, labels, gt, keep, palette):
    """Standalone legend for Figure5D — pathology name + GT prevalence."""
    fig = plt.figure(figsize=(3.8, 2.4))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.94
    y -= 0.10
    for j, idx in enumerate(keep):
        c = palette[j % len(palette)]
        ax.plot([0.06, 0.18], [y, y], color=c, lw=1.6)
        ax.scatter([0.12], [y], s=18, color=c, marker="o", zorder=3)
        ax.text(0.22, y, f"{labels[idx]}",
                fontsize=8.5, va="center")
        y -= 0.085
    y -= 0.02
    ax.plot([0.06, 0.18], [y, y], color="#666", ls="--", lw=1.0, alpha=0.75)
    ax.text(0.22, y, "GT prevalence (dashed)", fontsize=8.5, va="center", color="#444")

    fig.savefig(out_dir / "Figure5D_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "Figure5D_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → Figure5D_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S3 — Extended persistence (Block J)
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
#  S4 — Per-anchor Lyapunov scatter (Block B)
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
#  S5 — Cluster structure robustness (Block C)
# ════════════════════════════════════════════════════════════════════════════

def FigureS6(cfg, out_dir):
    """Best-K, silhouette score, and HDBSCAN noise across three dimensionality
    settings. Shows that no dimensionality recovers strong discrete clusters
    in embedding space — basins are content-defined, not geometric.
    Legend saved separately as FigureS6_legend.png."""
    aj = _load_json_supp(cfg["analysis_json"])
    if "C" not in aj or "configs" not in aj["C"]:
        raise RuntimeError("Block C configs missing in analysis_results.json")
    configs = aj["C"]["configs"]

    config_order = ["raw_256d_cos", "pca20_euc", "pca50_euc"]
    config_labels = ["Raw 256-d\n(cosine)", "PCA-20\n(euclidean)", "PCA-50\n(euclidean)"]

    best_K_sil = [configs[c]["best_K_sil"] for c in config_order]
    best_sil   = [configs[c]["best_sil_score"] for c in config_order]
    best_K_gap = [configs[c]["best_K_gap"] for c in config_order]
    hdb_n      = [configs[c]["hdb_n_clusters"] for c in config_order]
    hdb_noise  = [configs[c]["hdb_pct_noise"] for c in config_order]

    fig, axes = plt.subplots(1, 3, figsize=(PANEL_FULL_W + 3.0, PANEL_DEFAULT_H + 1.0))

    x = np.arange(len(config_order))
    width = 0.4

    # Panel 1 — best K (silhouette and gap)
    ax = axes[0]
    ax.bar(x - width/2, best_K_sil, width, color=C_IMG, alpha=0.75,
           edgecolor="white")
    ax.bar(x + width/2, best_K_gap, width, color=C_TXT, alpha=0.75,
           edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(config_labels, fontsize=8)
    ax.set_ylabel("Best cluster count")
    ax.set_title("Best $K$ (silhouette / gap)", fontsize=9.5)
    ax.grid(False)

    # Panel 2 — silhouette score (low = weak cluster structure)
    ax = axes[1]
    bars = ax.bar(x, best_sil, width=0.55, color=C_LANC, alpha=0.78,
                  edgecolor="white")
    for b, v in zip(bars, best_sil):
        ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.2f}",
                ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(config_labels, fontsize=8)
    ax.set_ylabel("Best silhouette score")
    ax.set_ylim(0, max(0.5, max(best_sil) * 1.25))
    ax.set_title("Silhouette: weak partitioning everywhere", fontsize=9.5)
    ax.axhline(0.5, color="#888", lw=0.6, ls="--", alpha=0.4)
    ax.text(0.98, 0.95, "0.5 = strong clusters",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color="#888", style="italic")
    ax.grid(False)

    # Panel 3 — HDBSCAN noise
    ax = axes[2]
    ax.bar(x - width/2, hdb_n, width, color=C_LSYS, alpha=0.75,
           edgecolor="white")
    ax2 = ax.twinx()
    ax2.bar(x + width/2, hdb_noise, width, color=C_RESIDUAL, alpha=0.75,
            edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(config_labels, fontsize=8)
    ax.set_ylabel("HDBSCAN $n_{\\mathrm{clusters}}$", fontsize=9)
    ax2.set_ylabel("HDBSCAN noise %", fontsize=9)
    ax2.set_ylim(0, max(60, max(hdb_noise) * 1.2))
    ax.set_title("HDBSCAN: high noise fraction", fontsize=9.5)
    ax.grid(False); ax2.grid(False)

    fig.suptitle("Embedding-space cluster structure is weak across dimensionality choices",
                 fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_supp(fig, out_dir, "FigureS6", cfg["pdf"])

    _save_cluster_dim_legend(out_dir, cfg)


def _save_cluster_dim_legend(out_dir, cfg):
    """Standalone legend covering the three FigureS6 panels."""
    fig = plt.figure(figsize=(3.6, 2.6))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.95
    ax.text(0.04, y, "Bar colors", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.10
    ax.add_patch(plt.Rectangle((0.06, y - 0.03), 0.14, 0.06,
                               color=C_IMG, alpha=0.78))
    ax.text(0.23, y, "Best $K$ by silhouette", fontsize=9, va="center")

    y -= 0.10
    ax.add_patch(plt.Rectangle((0.06, y - 0.03), 0.14, 0.06,
                               color=C_TXT, alpha=0.78))
    ax.text(0.23, y, "Best $K$ by gap statistic", fontsize=9, va="center")

    y -= 0.10
    ax.add_patch(plt.Rectangle((0.06, y - 0.03), 0.14, 0.06,
                               color=C_LANC, alpha=0.78))
    ax.text(0.23, y, "Best silhouette score", fontsize=9, va="center")

    y -= 0.10
    ax.add_patch(plt.Rectangle((0.06, y - 0.03), 0.14, 0.06,
                               color=C_LSYS, alpha=0.78))
    ax.text(0.23, y, "HDBSCAN $n_{\\mathrm{clusters}}$", fontsize=9, va="center")

    y -= 0.10
    ax.add_patch(plt.Rectangle((0.06, y - 0.03), 0.14, 0.06,
                               color=C_RESIDUAL, alpha=0.78))
    ax.text(0.23, y, "HDBSCAN noise %", fontsize=9, va="center")

    y -= 0.12
    ax.plot([0.06, 0.20], [y, y], color="#888", ls="--", lw=0.8)
    ax.text(0.23, y, "Silhouette 0.5 = strong", fontsize=8.5,
            va="center", color="#666", style="italic")

    fig.savefig(out_dir / "FigureS6_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS6_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS6_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S6 — Basin × pathology null result (Block F)
# ════════════════════════════════════════════════════════════════════════════

def FigureS7(cfg, out_dir):
    """Permutation test (Block F) on whether embedding-space basins preserve
    GT pathology profile. Full cohort vs stable subset. Negligible effect
    sizes corroborate §5.2: large modes are loop-induced, not patient-derived.
    Legend saved separately as FigureS7_legend.png."""
    aj = _load_json_supp(cfg["analysis_json"])
    if "F" not in aj:
        raise RuntimeError("Block F missing in analysis_results.json")
    F = aj["F"]
    T_full   = F.get("perm_full_T")
    p_full   = F.get("perm_full_p")
    d_full   = F.get("perm_full_d")
    T_stab   = F.get("perm_stable_T")
    p_stab   = F.get("perm_stable_p")
    d_stab   = F.get("perm_stable_d", None)
    n_full   = F.get("perm_full_T") is not None and (F.get("n_with_positives") or 1054)
    n_stable = F.get("n_stable")

    fig, axes = plt.subplots(1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.6))

    # ─── Panel 1 — bar chart of effect sizes ────────────────────────────────
    ax = axes[0]
    metrics = []
    full_vals = []
    stab_vals = []
    if T_full is not None and T_stab is not None:
        metrics.append(r"perm $T$")
        full_vals.append(T_full); stab_vals.append(T_stab)
    if d_full is not None:
        metrics.append(r"Cohen's $d$")
        full_vals.append(d_full); stab_vals.append(d_stab if d_stab is not None else 0.0)

    x = np.arange(len(metrics))
    width = 0.38
    ax.bar(x - width/2, full_vals, width, color=C_LSYS, alpha=0.78,
           edgecolor="white")
    ax.bar(x + width/2, stab_vals, width, color=C_LANC, alpha=0.78,
           edgecolor="white")

    # Value labels: above positive bars, below negative bars (no overlap)
    label_offset = 0.0006
    for i, v in enumerate(full_vals):
        offset = label_offset if v >= 0 else -label_offset
        va = "bottom" if v >= 0 else "top"
        ax.text(x[i] - width/2, v + offset, f"{v:.4f}",
                ha="center", va=va, fontsize=7.5)
    for i, v in enumerate(stab_vals):
        offset = label_offset if v >= 0 else -label_offset
        va = "bottom" if v >= 0 else "top"
        ax.text(x[i] + width/2, v + offset, f"{v:.4f}",
                ha="center", va=va, fontsize=7.5)

    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.axhline(0, color="#666", lw=0.5)
    ax.set_ylabel(r"Effect size  ($\bar{d}_{\mathrm{same}} - \bar{d}_{\mathrm{diff}}$)")
    ax.set_title("Permutation test: basins do not preserve GT profile",
                 fontsize=9.5)
    # Symmetric y-limit padding so labels fit cleanly above/below bars
    all_vals = full_vals + stab_vals
    if all_vals:
        ymin = min(all_vals); ymax = max(all_vals)
        pad = max(abs(ymin), abs(ymax)) * 0.45
        ax.set_ylim(ymin - pad, ymax + pad if ymax > 0 else pad)
    ax.grid(False)

    # ─── Panel 2 — permutation p-values ─────────────────────────────────────
    ax = axes[1]
    items = []
    vals  = []
    if p_full is not None:
        items.append(r"perm $p$" + "\n(full)"); vals.append(p_full)
    if p_stab is not None:
        items.append(r"perm $p$" + "\n(stable)"); vals.append(p_stab)
    bars = ax.bar(range(len(items)), vals, width=0.55,
                  color=[C_LSYS, C_LANC, C_AMPLIFIED][:len(items)],
                  alpha=0.78, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(items))); ax.set_xticklabels(items, fontsize=8)
    ax.axhline(0.05, color="#888", ls="--", lw=0.6, alpha=0.5)
    ax.text(0.98, 0.96, r"$\alpha = 0.05$",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color="#888", style="italic")
    ax.set_ylabel("Value")
    ax.set_title("Significance", fontsize=9.5)
    ax.set_ylim(0, max(1.05, max(vals) * 1.2) if vals else 1.0)
    ax.grid(False)

    fig.suptitle(
        "Embedding-space basins are not patient-specific (null finding)",
        fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_supp(fig, out_dir, "FigureS7", cfg["pdf"])

    _save_basin_pathology_legend(out_dir, cfg, n_stable)


def _save_basin_pathology_legend(out_dir, cfg, n_stable):
    """Standalone legend for FigureS7 — bar colors and effect-size convention."""
    fig = plt.figure(figsize=(3.6, 2.7))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.92
    ax.text(0.04, y, "Bar colors", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.13
    ax.add_patch(plt.Rectangle((0.06, y - 0.035), 0.14, 0.07,
                               color=C_LSYS, alpha=0.78))
    ax.text(0.23, y, "Full cohort (n = 1054 with positives)",
            fontsize=9, va="center")

    y -= 0.13
    ax.add_patch(plt.Rectangle((0.06, y - 0.035), 0.14, 0.07,
                               color=C_LANC, alpha=0.78))
    ax.text(0.23, y,
            (f"Stable trajectory subset (n = {n_stable})"
             if n_stable is not None else "Stable trajectory subset"),
            fontsize=9, va="center")
    y -= 0.06
    ax.text(0.23, y,
            "(distance to the real image drifts up early,\n"
            " then settles: late mean step smaller than early)",
            fontsize=7, va="top", color="#555", style="italic")
    y -= 0.09   # room for the two explanation lines

    y -= 0.16
    ax.text(0.04, y,
            (r"Sign convention: $T = \bar{d}_{\mathrm{same}} - "
             r"\bar{d}_{\mathrm{diff}}$" + "\n"
             r"Negative $T$ $\Rightarrow$ within-basin distances are not "
             r"smaller than between-basin distances $\Rightarrow$ basins "
             r"carry no GT-pathology signal."),
            fontsize=8, va="top", color="#444", style="italic")

    fig.savefig(out_dir / "FigureS7_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS7_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS7_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S7 — Modality asymmetry quantitative (cohort summary, JSON-only)
# ════════════════════════════════════════════════════════════════════════════

def FigureS9(cfg, out_dir):
    """Cohort-level asymmetric drift summary from I_geometry_summary.json:
    image kNN-to-training shrinks (drift IN), text kNN-to-training grows
    (drift OUT). Plus cohort MIPD contraction. Same iter-0 vs iter-K data
    used for the UMAP exemplar panel below."""
    geom_path = cfg.get("geom_summary")
    if not geom_path or not os.path.exists(geom_path):
        raise RuntimeError(
            f"I_geometry_summary.json not found at {geom_path}.\n"
            "  → run analysis_knn_alignment.py to produce it.")
    G = _load_json_supp(geom_path)
    img = G["image"]; txt = G["text"]

    fig, axes = plt.subplots(1, 2, figsize=(PANEL_FULL_W + 0.5, PANEL_DEFAULT_H + 1.0))

    # Panel 1 — kNN-to-training: drift IN vs OUT
    ax = axes[0]
    labels = ["Image", "Text"]
    iter0 = [img["knn_iter_0"], txt["knn_iter_0"]]
    iterK = [img["knn_iter_K"], txt["knn_iter_K"]]
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(x - width/2, iter0, width, color="#A0A0A0", alpha=0.65,
           edgecolor="white")
    ax.bar(x + width/2, iterK, width,
           color=[C_IMG, C_TXT], alpha=0.85,
           edgecolor="white")
    for xi, d0, dK in zip(x, iter0, iterK):
        ax.annotate("", xy=(xi + width/2, dK), xytext=(xi - width/2, d0),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.0))
        delta = dK - d0
        direction = "OUT" if delta > 0 else "IN"
        ax.text(xi, max(d0, dK) * 1.10,
                f"Δ={delta:+.3f}\n({direction})",
                ha="center", fontsize=8.5, fontweight="bold",
                color=(C_TXT if delta > 0 else C_IMG))
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean cosine distance to 10-NN in training")
    ax.set_title("kNN-to-training: image IN, text OUT", fontsize=9.5)
    ax.set_ylim(0, max(iter0 + iterK) * 1.45)
    ax.grid(False)

    # Panel 2 — cohort contraction (MIPD shrinks for both modalities)
    ax = axes[1]
    iter0_m = [img["mipd_iter_0"], txt["mipd_iter_0"]]
    iterK_m = [img["mipd_iter_K"], txt["mipd_iter_K"]]
    ax.bar(x - width/2, iter0_m, width, color="#A0A0A0", alpha=0.65,
           edgecolor="white")
    ax.bar(x + width/2, iterK_m, width,
           color=[C_IMG, C_TXT], alpha=0.85,
           edgecolor="white")
    for xi, d0, dK in zip(x, iter0_m, iterK_m):
        ax.annotate("", xy=(xi + width/2, dK), xytext=(xi - width/2, d0),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.0))
        delta = dK - d0
        ax.text(xi, max(d0, dK) * 1.07,
                f"Δ={delta:+.3f}",
                ha="center", fontsize=8.5, fontweight="bold",
                color="#444")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean intra-cohort pairwise distance (MIPD)")
    ax.set_title("Cohort contraction: both modalities shrink", fontsize=9.5)
    ax.set_ylim(0, max(iter0_m + iterK_m) * 1.30)
    ax.grid(False)

    fig.suptitle(
        "Asymmetric drift: ChexGen pulls images IN, MAIRA-2 pushes text OUT",
        fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_supp(fig, out_dir, "FigureS9", cfg["pdf"])


# ════════════════════════════════════════════════════════════════════════════
#  S8 — Modality asymmetry exemplar UMAP (REQUIRES HPC TRAJECTORY DATA)
# ════════════════════════════════════════════════════════════════════════════

def _load_hpc_trajectories(main_dir, modality, K_max=10):
    """Load per-study (anchor, trajectory) embeddings from HPC main_dir.
    Returns sids list, A (N, D), Z (N, K+1, D)."""
    main_dir = Path(main_dir)
    suffix_anchor = f"anchor_{modality}_embed.npy"
    suffix_iter   = f"{modality}_embed_iter_"

    candidate_dirs = sorted([d for d in main_dir.iterdir() if d.is_dir()])
    sids, A_list, Z_list = [], [], []
    for d in candidate_dirs:
        a_path = d / suffix_anchor
        if not a_path.exists():
            continue
        iter_paths = [d / f"{suffix_iter}{k:03d}.npy" for k in range(K_max + 1)]
        if not all(p.exists() for p in iter_paths):
            continue
        try:
            A_list.append(np.load(a_path))
            Z_list.append(np.stack([np.load(p) for p in iter_paths], axis=0))
            sids.append(d.name)
        except Exception:
            continue
    if not sids:
        raise RuntimeError(f"No complete studies found under {main_dir} for modality={modality}")
    return sids, np.stack(A_list), np.stack(Z_list)


def _knn_distance_to_training(query_2d, ref_2d, k=10):
    """For each query point, distance to its k-th nearest training neighbor in
    UMAP space. Smaller = closer to dense training region. Returns (Q,) array."""
    from sklearn.neighbors import NearestNeighbors
    knn = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(ref_2d)
    dists, _ = knn.kneighbors(query_2d)
    return dists[:, -1]


def _knn_cosine_distance_to_training_256d(query, ref_256, k=10):
    """For each query point in 256-d, MEAN cosine distance to its k nearest
    training neighbors. This is the same metric Block I uses to detect
    modality-asymmetric drift; it survives in 256-d but collapses to noise
    in the UMAP-2D projection. Smaller = closer to training distribution.
    Returns (Q,) array."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize
    q_n   = normalize(query)
    ref_n = normalize(ref_256)
    knn = NearestNeighbors(n_neighbors=k, metric="cosine",
                           algorithm="brute", n_jobs=-1).fit(ref_n)
    dists, _ = knn.kneighbors(q_n)
    return dists.mean(axis=1)


def _pick_modality_asymmetry_traj_256d(Z_traj, A_emb, ref_256, role):
    """Pick exemplar trajectory using 256-d cosine kNN distance to the
    training distribution. The 2D UMAP picker (fallback) can fail because
    UMAP collapses the modality-asymmetric drift signal; this picker uses
    the same metric as Block I.

    role='image_in':  iter-0 starts far from training core (high d), iter-K close (low d)
    role='text_out':  iter-0 starts close (low d), iter-K far (high d)
    """
    d0 = _knn_cosine_distance_to_training_256d(A_emb,             ref_256, k=10)
    dK = _knn_cosine_distance_to_training_256d(Z_traj[:, -1, :],  ref_256, k=10)
    if role == "image_in":
        score = d0 - dK
    elif role == "text_out":
        score = dK - d0
    else:
        raise ValueError(f"unknown role {role}")

    # Monotone-drift filter using ALL intermediate iterations.
    K_iters = Z_traj.shape[1]
    d_full = np.zeros((len(Z_traj), K_iters))
    for k_ in range(K_iters):
        d_full[:, k_] = _knn_cosine_distance_to_training_256d(
            Z_traj[:, k_, :], ref_256, k=10)
    monotone = np.zeros(len(Z_traj))
    for i in range(len(Z_traj)):
        if role == "image_in":
            ok = (d_full[i, 1:] <= d_full[i, 0]).sum() / (K_iters - 1)
        else:
            ok = (d_full[i, 1:] >= d_full[i, 0]).sum() / (K_iters - 1)
        monotone[i] = ok
    combined = score * (monotone > 0.6).astype(float)
    rank = np.argsort(combined)[::-1]
    best = int(rank[0])
    return best, float(d0[best]), float(dK[best]), d_full[best]


def _pick_modality_asymmetry_traj(Z_traj, A_emb, reducer, ref_2d, role):
    """UMAP-2D fallback picker for when 256-d reference embeddings are missing.
    A fallback; not needed when the 256-d reference embeddings are present."""
    A_2d = reducer.transform(A_emb)
    K_2d = reducer.transform(Z_traj[:, -1, :])
    d0 = _knn_distance_to_training(A_2d,  ref_2d, k=10)
    dK = _knn_distance_to_training(K_2d,  ref_2d, k=10)
    if role == "image_in":
        score = d0 - dK
    elif role == "text_out":
        score = dK - d0
    else:
        raise ValueError(f"unknown role {role}")

    K_iters = Z_traj.shape[1]
    inter_2d = np.stack([reducer.transform(Z_traj[:, k, :]) for k in range(K_iters)],
                        axis=1)
    monotone_score = np.zeros(len(Z_traj))
    for i in range(len(Z_traj)):
        d_per_iter = _knn_distance_to_training(inter_2d[i], ref_2d, k=10)
        if role == "image_in":
            ok = (d_per_iter[1:] <= d_per_iter[0] + 0.5).sum() / (K_iters - 1)
        else:
            ok = (d_per_iter[1:] >= d_per_iter[0] - 0.5).sum() / (K_iters - 1)
        monotone_score[i] = ok
    combined = score * (monotone_score > 0.6).astype(float)
    rank = np.argsort(combined)[::-1]
    best = int(rank[0])
    return best, float(d0[best]), float(dK[best])


def FigureS9_exemplar(cfg, out_dir):
    """Image and text exemplar trajectories + cohort 256-d cosine kNN
    histograms — drifting INTO and OUT of the MedCLIP training distribution.

    Splits into 5 PNGs (matches the main-figure convention of separable
    sub-panels): 4 panels + 1 unified legend.

        FigureS9_exemplar_image_traj.png    image exemplar UMAP trajectory
        FigureS9_exemplar_image_hist.png    image cohort 256-d kNN histogram
        FigureS9_exemplar_text_traj.png     text exemplar UMAP trajectory
        FigureS9_exemplar_text_hist.png     text cohort 256-d kNN histogram
        FigureS9_exemplar_legend.png        unified legend covering all 4 panels

    Story: ChexGen pulls images toward its training prior (image kNN-cos
    shrinks); MAIRA-2 pushes text outside MedCLIP's text training manifold
    (text kNN-cos grows). The asymmetry signal lives in 256-d cosine
    geometry — the UMAP-2D projection compresses it away, so we use
    256-d cosine kNN for the cohort histograms and UMAP-2D only for the
    visual exemplar trajectory.

    Requires HPC trajectory data:
        --main_dir $RESULTS_DIR/chexgen_long        per-study .npy files
        --ref_dir  $REF_EMB_DIR                     img/txt embeddings + UMAP reducers
    """
    main_dir = cfg.get("main_dir")
    ref_dir = cfg.get("ref_dir")
    if not (main_dir and ref_dir and os.path.isdir(main_dir) and os.path.isdir(ref_dir)):
        raise RuntimeError(
            "FigureS9_exemplar requires --main_dir and --ref_dir "
            "(per-study trajectory .npy files + reference embeddings + UMAP reducers).\n"
            "  Skipping: this panel must be generated on the HPC where the data lives.")
    ref_dir = Path(ref_dir)

    print("  loading reference embeddings + UMAP reducers ...")
    ref_img_256 = np.load(ref_dir / "img_embeds.npy")
    ref_txt_256 = np.load(ref_dir / "txt_embeds.npy")
    ref_img_2d  = np.load(ref_dir / "umap_img_2d.npy")
    ref_txt_2d  = np.load(ref_dir / "umap_txt_2d.npy")
    with open(ref_dir / "umap_img.pkl", "rb") as f: reducer_img = pickle.load(f)
    with open(ref_dir / "umap_txt.pkl", "rb") as f: reducer_txt = pickle.load(f)

    print("  loading per-study trajectory embeddings ...")
    K_max_load = int(cfg.get("asym_K_load", 10))
    sids_img, A_img, Z_img = _load_hpc_trajectories(main_dir, "img", K_max=K_max_load)
    sids_txt, A_txt, Z_txt = _load_hpc_trajectories(main_dir, "text", K_max=K_max_load)
    print(f"  loaded {len(sids_img)} image trajectories, {len(sids_txt)} text trajectories"
          f" (K_max={K_max_load})")

    have_256d = (ref_img_256 is not None) and (ref_txt_256 is not None)
    if have_256d:
        i_img, d0_img, dK_img, _ = _pick_modality_asymmetry_traj_256d(
            Z_img, A_img, ref_img_256, role="image_in")
        i_txt, d0_txt, dK_txt, _ = _pick_modality_asymmetry_traj_256d(
            Z_txt, A_txt, ref_txt_256, role="text_out")
        metric_label = "256-d cosine"
    else:
        print("  WARNING: falling back to UMAP-2D picker (256-d ref embeddings missing)")
        i_img, d0_img, dK_img = _pick_modality_asymmetry_traj(
            Z_img, A_img, reducer_img, ref_img_2d, role="image_in")
        i_txt, d0_txt, dK_txt = _pick_modality_asymmetry_traj(
            Z_txt, A_txt, reducer_txt, ref_txt_2d, role="text_out")
        metric_label = "UMAP-2D euclidean (FALLBACK)"

    print(f"  image-IN  exemplar: idx={i_img} ({sids_img[i_img][:8]})  "
          f"d_kNN(iter 0)={d0_img:.3f} → d_kNN(iter K)={dK_img:.3f} ({metric_label})")
    print(f"  text-OUT  exemplar: idx={i_txt} ({sids_txt[i_txt][:8]})  "
          f"d_kNN(iter 0)={d0_txt:.3f} → d_kNN(iter K)={dK_txt:.3f} ({metric_label})")

    # UMAP-project the chosen exemplar trajectories
    A_img_2d    = reducer_img.transform(A_img[i_img][None, :])[0]
    traj_img_2d = reducer_img.transform(Z_img[i_img])
    A_txt_2d    = reducer_txt.transform(A_txt[i_txt][None, :])[0]
    traj_txt_2d = reducer_txt.transform(Z_txt[i_txt])

    # Cohort-level kNN distances. Use 256-d cosine if available (real signal).
    if have_256d:
        cohort_d0_img = _knn_cosine_distance_to_training_256d(A_img,            ref_img_256, k=10)
        cohort_dK_img = _knn_cosine_distance_to_training_256d(Z_img[:, -1, :], ref_img_256, k=10)
        cohort_d0_txt = _knn_cosine_distance_to_training_256d(A_txt,            ref_txt_256, k=10)
        cohort_dK_txt = _knn_cosine_distance_to_training_256d(Z_txt[:, -1, :], ref_txt_256, k=10)
        x_axis_label = "Mean cosine distance to 10-NN in training distribution"
    else:
        A_img_all_2d = reducer_img.transform(A_img)
        K_img_all_2d = reducer_img.transform(Z_img[:, -1, :])
        cohort_d0_img = _knn_distance_to_training(A_img_all_2d, ref_img_2d, k=10)
        cohort_dK_img = _knn_distance_to_training(K_img_all_2d, ref_img_2d, k=10)
        A_txt_all_2d = reducer_txt.transform(A_txt)
        K_txt_all_2d = reducer_txt.transform(Z_txt[:, -1, :])
        cohort_d0_txt = _knn_distance_to_training(A_txt_all_2d, ref_txt_2d, k=10)
        cohort_dK_txt = _knn_distance_to_training(K_txt_all_2d, ref_txt_2d, k=10)
        x_axis_label = "Distance to 10-NN in UMAP-2D space (FALLBACK)"

    med_d0_img, med_dK_img = float(np.median(cohort_d0_img)), float(np.median(cohort_dK_img))
    med_d0_txt, med_dK_txt = float(np.median(cohort_d0_txt)), float(np.median(cohort_dK_txt))
    delta_img = med_dK_img - med_d0_img
    delta_txt = med_dK_txt - med_d0_txt
    print(f"  cohort image: median {med_d0_img:.3f} → {med_dK_img:.3f}  "
          f"(Δ={delta_img:+.3f}; {'IN' if delta_img < 0 else 'OUT'})")
    print(f"  cohort text : median {med_d0_txt:.3f} → {med_dK_txt:.3f}  "
          f"(Δ={delta_txt:+.3f}; {'OUT' if delta_txt > 0 else 'IN'})")

    # Color palette — match the main MI cliff figure conventions
    C_IMG_MI = "#21295C"   # accent paper blue (image)
    C_TXT_MI = "#C73E1D"   # warning soft red (text)
    C_TRAIN  = "#B8C5D6"
    C_ANCHOR = "#FFD166"
    C_MUTED  = "#A0A0A0"
    K_n = traj_img_2d.shape[0]

    # ─── Trajectory panels (clean, no inline legend) ─────────────────────────
    def _render_traj(traj_2d, anchor_2d, ref_2d, color, title, fname, rng_seed):
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
        sub = np.random.default_rng(rng_seed).choice(
            len(ref_2d), size=min(20000, len(ref_2d)), replace=False)
        ax.scatter(ref_2d[sub, 0], ref_2d[sub, 1], s=3,
                   c=C_TRAIN, alpha=0.35, rasterized=True)
        for k in range(K_n):
            alpha = 0.30 + 0.70 * (k / max(K_n - 1, 1))
            size  = 30 + 90 * (k / max(K_n - 1, 1))
            ax.scatter(traj_2d[k, 0], traj_2d[k, 1],
                       s=size, c=color, alpha=alpha,
                       edgecolors="white", linewidths=0.7, zorder=4)
        ax.plot(traj_2d[:, 0], traj_2d[:, 1], "-",
                color=color, lw=2.2, alpha=0.7, zorder=3)
        ax.scatter(anchor_2d[0], anchor_2d[1], s=380, marker="*",
                   c=C_ANCHOR, edgecolors=color, linewidths=2.4, zorder=5)
        ax.scatter(traj_2d[-1, 0], traj_2d[-1, 1], s=180, marker="s",
                   c=color, edgecolors="white", linewidths=2.0, zorder=5)
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        _save_supp(fig, out_dir, fname, cfg["pdf"])

    _render_traj(traj_img_2d, A_img_2d, ref_img_2d, C_IMG_MI,
                 "Image trajectory drifts INTO MedCLIP training distribution",
                 "FigureS9_exemplar_image_traj", rng_seed=0)
    _render_traj(traj_txt_2d, A_txt_2d, ref_txt_2d, C_TXT_MI,
                 "Text trajectory drifts OUT of MedCLIP training distribution",
                 "FigureS9_exemplar_text_traj", rng_seed=1)

    # ─── Histogram panels (clean, no inline legend) ──────────────────────────
    def _render_hist(d0, dK, color, title_prefix, n_total, delta, fname):
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        bins = np.linspace(0, max(d0.max(), dK.max()) * 1.05, 35)
        med0, medK = float(np.median(d0)), float(np.median(dK))
        ax.hist(d0, bins=bins, color=C_MUTED, alpha=0.55, edgecolor="white")
        ax.hist(dK, bins=bins, color=color,   alpha=0.75, edgecolor="white")
        ax.axvline(med0, color=C_MUTED, ls="--", lw=1.5)
        ax.axvline(medK, color=color,   ls="--", lw=1.5)
        ax.set_xlabel(x_axis_label, fontsize=10)
        ax.set_ylabel("Trajectories")
        direction = "OUT" if delta > 0 else "IN"
        ax.set_title(
                     f"Δmedian = {delta:+.3f}, drifts {direction}",
                     fontsize=12)
        ax.grid(False)
        fig.tight_layout()
        _save_supp(fig, out_dir, fname, cfg["pdf"])

    _render_hist(cohort_d0_img, cohort_dK_img, C_IMG_MI,
                 "Image", len(cohort_d0_img), delta_img, "FigureS9_exemplar_image_hist")
    _render_hist(cohort_d0_txt, cohort_dK_txt, C_TXT_MI,
                 "Text",  len(cohort_d0_txt), delta_txt, "FigureS9_exemplar_text_hist")

    # ─── Unified legend (covers all 4 panels) ────────────────────────────────
    _save_asym_legend(out_dir, cfg, C_IMG_MI, C_TXT_MI,
                      C_TRAIN, C_ANCHOR, C_MUTED, K_n)


def _save_asym_legend(out_dir, cfg, C_IMG_MI, C_TXT_MI,
                      C_TRAIN, C_ANCHOR, C_MUTED, K_n):
    """Standalone legend covering both trajectory and histogram panels."""
    fig = plt.figure(figsize=(4.5, 4.8))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.97
    ax.text(0.04, y, "Trajectory panels", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.075
    ax.scatter([0.13], [y], s=22, c=C_TRAIN, alpha=0.6)
    ax.text(0.23, y, "Training distribution", fontsize=9, va="center")

    y -= 0.075
    ax.scatter([0.13], [y], s=200, marker="*", c=C_ANCHOR,
               edgecolors="#444", linewidths=1.2)
    ax.text(0.23, y, "Anchor (iter 0)", fontsize=9, va="center")

    y -= 0.075
    for i, k in enumerate([0.0, 0.33, 0.66, 1.0]):
        ax.scatter([0.07 + i*0.035], [y], s=24 + 80*k,
                   c=C_IMG_MI, alpha=0.30 + 0.70*k,
                   edgecolors="white", linewidths=0.6)
    ax.text(0.27, y, "Image iter $1{\\ldots}K{-}1$", fontsize=9, va="center", color=C_IMG_MI)

    y -= 0.075
    for i, k in enumerate([0.0, 0.33, 0.66, 1.0]):
        ax.scatter([0.07 + i*0.035], [y], s=24 + 80*k,
                   c=C_TXT_MI, alpha=0.30 + 0.70*k,
                   edgecolors="white", linewidths=0.6)
    ax.text(0.27, y, "Text iter $1{\\ldots}K{-}1$", fontsize=9, va="center", color=C_TXT_MI)

    y -= 0.075
    ax.scatter([0.13], [y], s=80, marker="s", c=C_IMG_MI,
               edgecolors="white", linewidths=1.4)
    ax.text(0.23, y, f"Image endpoint (iter {K_n-1})", fontsize=9, va="center", color=C_IMG_MI)

    y -= 0.075
    ax.scatter([0.13], [y], s=80, marker="s", c=C_TXT_MI,
               edgecolors="white", linewidths=1.4)
    ax.text(0.23, y, f"Text endpoint (iter {K_n-1})", fontsize=9, va="center", color=C_TXT_MI)

    # Histogram conventions
    y -= 0.10
    ax.text(0.04, y, "Histogram panels", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.075
    ax.add_patch(plt.Rectangle((0.06, y - 0.022), 0.14, 0.044,
                               color=C_MUTED, alpha=0.55))
    ax.text(0.23, y, "Iter 0 cohort", fontsize=9, va="center")

    y -= 0.075
    ax.add_patch(plt.Rectangle((0.06, y - 0.022), 0.14, 0.044,
                               color=C_IMG_MI, alpha=0.75))
    ax.text(0.23, y, f"Image iter {K_n-1} cohort", fontsize=9, va="center", color=C_IMG_MI)

    y -= 0.075
    ax.add_patch(plt.Rectangle((0.06, y - 0.022), 0.14, 0.044,
                               color=C_TXT_MI, alpha=0.75))
    ax.text(0.23, y, f"Text iter {K_n-1} cohort", fontsize=9, va="center", color=C_TXT_MI)

    y -= 0.075
    ax.plot([0.06, 0.20], [y, y], color=C_MUTED, ls="--", lw=1.5)
    ax.text(0.23, y, "Iter 0 median", fontsize=9, va="center")

    y -= 0.07
    ax.plot([0.06, 0.20], [y, y], color="#444", ls="--", lw=1.5)
    ax.text(0.23, y, "Iter K median (in modality color)", fontsize=9, va="center")

    fig.savefig(out_dir / "FigureS9_exemplar_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS9_exemplar_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS9_exemplar_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S_oov_inflation — OOV inflation factor table (Block K)
# ════════════════════════════════════════════════════════════════════════════
#
# Per-OOV-category GT prevalence vs K=100 cohort prevalence with inflation
# factor (= K100_frac / GT_frac). Tests whether 12.5% COPD is inflation
# relative to the cohort by extracting the GT prevalence of every
# OOV category from the FINDINGS column of the cohort and comparing to
# the loop's iter-100 prevalence.
#
# The story: the loop SELECTIVELY amplifies diffuse parenchymal templates
# (COPD ~3.5x, pleural plaques ~3.6x, pulmonary fibrosis ~2.3x) and
# EXTINGUISHES focal/anatomically-anchored findings (catheters, pacemakers,
# sternotomy wires, all going to ~0%). This asymmetry is the empirical
# fingerprint of the image-side mode-seeking mechanism: ChexGen's prior
# over generated images is biased toward diffuse parenchymal patterns,
# and MAIRA-2 then templates these into the corresponding OOV phrasings.

def FigureS8(cfg, out_dir):
    """Per-OOV-category GT prevalence vs K=100 prevalence, with inflation
    factors. Shows the loop's selective amplification of diffuse parenchymal
    OOV templates and suppression of focal/device-related findings.
    Legend saved separately as FigureS8_legend.png."""
    bk = _load_json_supp(cfg["block_k"])
    infl_table = bk.get("oov_inflation_table")
    if not infl_table:
        raise RuntimeError("oov_inflation_table missing in block_K_results.json")
    K_max = max(bk["probe_iters"])
    K_max_str = str(K_max)
    n_cohort = bk["n_studies"]

    # Collect per-category numbers, drop categories that are 0 at both
    # GT and K=100 (truly empty taxonomy slots that contribute nothing).
    rows = []
    for cat, row in infl_table.items():
        it = row["iters"][K_max_str]
        if row["gt_count"] == 0 and it["iter_count"] == 0:
            continue
        rows.append({
            "cat":          cat,
            "gt_count":     row["gt_count"],
            "gt_frac":      row["gt_fraction"],
            "iter_count":   it["iter_count"],
            "iter_frac":    it["iter_fraction"],
            "inflation":    it["inflation"],
        })
    # Sort by K=100 fraction descending so amplified categories appear at top
    rows.sort(key=lambda r: -r["iter_frac"])
    # Cap to top-12 for readability
    rows = rows[:12]

    cats = [shorten_label(r["cat"], 30) for r in rows]
    gt_pct = np.array([100 * r["gt_frac"] for r in rows])
    it_pct = np.array([100 * r["iter_frac"] for r in rows])
    infl_v = np.array([r["inflation"] for r in rows])

    # Color the iter-K bar by regime: amplified / preserved / suppressed.
    def _color(infl):
        if not np.isfinite(infl):
            return C_AMPLIFIED
        if infl >= 1.5:
            return C_AMPLIFIED
        if infl <= 0.5:
            return C_ELEVATOR
        return C_PRESERVED
    bar_colors = [_color(v) for v in infl_v]

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 1.6)
    y = np.arange(len(cats))
    ax.barh(y - 0.2, gt_pct, height=0.36, color=C_GT, alpha=0.7,
            edgecolor="white", lw=0.4)
    ax.barh(y + 0.2, it_pct, height=0.36, color=bar_colors, alpha=0.85,
            edgecolor="white", lw=0.4)

    # Inflation factor annotations to the right
    x_max = max(gt_pct.max(), it_pct.max())
    for i, infl in enumerate(infl_v):
        if not np.isfinite(infl):
            txt = r"$\infty$"
        elif infl == 0:
            txt = r"0.00$\times$"
        else:
            txt = rf"{infl:.2f}$\times$"
        ax.text(x_max * 1.04, y[i], txt, fontsize=7.5,
                va="center", color=C_ANNOT)

    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel(rf"Cohort prevalence (% of $N{{=}}{n_cohort}$)")
    ax.set_xlim(0, x_max * 1.20)
    ax.set_title(
        rf"OCV inflation: GT vs $K{{=}}{K_max}$ "
        rf"(inflation factor at right of each pair)"
    )

    ax.grid(axis="x", alpha=0.3, lw=0.4)
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS8", cfg["pdf"])
    _save_oov_inflation_legend(out_dir, cfg)


def _save_oov_inflation_legend(out_dir, cfg):
    """Standalone legend for FigureS8."""
    fig = plt.figure(figsize=(3.4, 1.9))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.92
    ax.text(0.04, y, "Bars (per category)", fontweight="bold",
            fontsize=10.5, va="top")

    y -= 0.16
    ax.add_patch(plt.Rectangle((0.06, y - 0.04), 0.14, 0.08,
                                color=C_GT, alpha=0.7))
    ax.text(0.23, y, "GT prevalence", fontsize=9, va="center")

    y -= 0.16
    ax.add_patch(plt.Rectangle((0.06, y - 0.04), 0.14, 0.08,
                                color=C_AMPLIFIED, alpha=0.85))
    ax.text(0.23, y, r"Amplified at $K{=}100$ ($> 1.5\times$ GT)",
            fontsize=9, va="center")

    y -= 0.16
    ax.add_patch(plt.Rectangle((0.06, y - 0.04), 0.14, 0.08,
                                color=C_PRESERVED, alpha=0.85))
    ax.text(0.23, y, r"Preserved at $K{=}100$ ($0.5$--$1.5\times$ GT)",
            fontsize=9, va="center")

    y -= 0.16
    ax.add_patch(plt.Rectangle((0.06, y - 0.04), 0.14, 0.08,
                                color=C_ELEVATOR, alpha=0.85))
    ax.text(0.23, y, r"Suppressed at $K{=}100$ ($< 0.5\times$ GT)",
            fontsize=9, va="center")

    fig.savefig(out_dir / "FigureS8_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS8_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS8_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S_mi_calibration — MI estimator validation (synthetic + kNN sweep)
# ════════════════════════════════════════════════════════════════════════════
#
# Two-panel:
#   (left)  Synthetic Gaussian calibration. Run the SAME MI estimator (KSG
#           with shared-PCA-20, kNN=5) at the SAME (N=1008, d=256) regime
#           on synthetic data with known I(X;Y), reading off:
#             - the estimator FLOOR at I=0 (~0.007 nats)
#             - the bias curve relative to identity
#           Two paper values are overlaid as horizontal reference lines: the
#           patient-anchored image MI at k=0 (MI(z_0; real image))
#           and the trajectory-memory image MI at k=1 (MI(z_1; z_0)). Both
#           sit 15-25x above the estimator floor. MI(z_0; z_0) =
#           psi(N) - psi(kNN+1) is the estimator's self-information constant
#           and is not drawn.
#   (right) kNN sensitivity at k=1. MI(z_1; z_0) for image and text under
#           kNN in {3,5,10,20}. Spread is <6%, so the value is robust to the
#           estimator hyperparameter choice.

def FigureS2(cfg, out_dir):
    """MI estimator calibration on synthetic Gaussian + kNN sensitivity.
    Legend saved separately as FigureS2_legend.png."""
    if not os.path.exists(cfg["mi_calibration"]):
        raise RuntimeError(f"mi_calibration.json not found at {cfg['mi_calibration']}")
    mc = _load_json_supp(cfg["mi_calibration"])
    aj = _load_json_supp(cfg["analysis_json"])

    rows = mc["rows"]
    true_mi = np.array([r["target_per_dim_MI_nats"] for r in rows])
    est_mean = np.array([r["estimated_MI_mean"] for r in rows])
    est_std = np.array([r["estimated_MI_std"] for r in rows])

    # patient-anchored MI at k=0 (Block E "MI_img_gt_per_k") and
    # trajectory-memory MI at k=1 (MI_img_per_k[1]); MI_img_per_k[0] is the
    # self-MI constant and is deliberately not used.
    paper_gt0_img = float(aj["E"]["MI_img_gt_per_k"][0])
    paper_iter1_img = float(aj["E"]["MI_img_per_k"][1])

    fig, axes = plt.subplots(
        1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.4),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
    )

    # ── Left: calibration curve ─────────────────────────────────────────────
    ax = axes[0]
    x_ref = np.linspace(0, max(true_mi) * 1.05, 100)
    ax.plot(x_ref, x_ref, color="#888", ls="--", lw=0.8, zorder=1)
    ax.errorbar(true_mi, est_mean, yerr=est_std, fmt="o", ms=5,
                color=C_IMG, ecolor=C_IMG, elinewidth=0.8, capsize=2.5,
                zorder=4)
    ax.axhline(paper_gt0_img, color=C_ITER0, ls=":", lw=0.8,
               alpha=0.9, zorder=2)
    ax.axhline(paper_iter1_img, color=C_ITERK, ls=":", lw=0.8,
               alpha=0.7, zorder=2)

    ax.set_xlabel("True per-dim MI (nats)")
    ax.set_ylabel("Estimated per-dim MI (nats)")
    ax.set_title(
        rf"Synthetic Gaussian calibration"
        rf" ($N{{=}}{mc['N']}$, $d{{=}}{mc['d']}$, kNN$={mc['knn']}$)", fontsize=9,
    )
    ax.grid(True, alpha=0.3, lw=0.4)
    ax.set_xlim(-0.2, max(true_mi) * 1.05)

    # Inset: the low-MI regime where the paper's values live (the calibration
    # rows up to ~5.6 nats were chosen to bracket the former "iter-0" value).
    lo_max = 0.6
    m_lo = true_mi <= lo_max
    if m_lo.sum() >= 3 and max(true_mi) > 2 * lo_max:
        axin = ax.inset_axes([0.11, 0.56, 0.33, 0.38])   # upper-left corner is empty
        x_lo = np.linspace(0, lo_max, 20)
        axin.plot(x_lo, x_lo, color="#888", ls="--", lw=0.7, zorder=1)
        axin.errorbar(true_mi[m_lo], est_mean[m_lo], yerr=est_std[m_lo], fmt="o",
                      ms=3.5, color=C_IMG, ecolor=C_IMG, elinewidth=0.7,
                      capsize=2, zorder=4)
        axin.axhline(paper_gt0_img, color=C_ITER0, ls=":", lw=0.8, alpha=0.9)
        axin.axhline(paper_iter1_img, color=C_ITERK, ls=":", lw=0.8, alpha=0.7)
        axin.set_xlim(-0.02, lo_max)
        axin.set_ylim(-0.02, max(lo_max, paper_iter1_img * 1.3))
        axin.tick_params(labelsize=6, length=2)
        axin.grid(True, alpha=0.3, lw=0.4)
        axin.set_title("zoom: MI $\\leq$ %.1f nats" % lo_max, fontsize=6.5, pad=2)

    # ── Right: kNN sensitivity at k=1 (trajectory-memory MI) ────────────────
    ax = axes[1]
    sweep = aj.get("E", {}).get("MI_iter1_knn_sweep", {})
    floor_val = est_mean[0]  # I_true=0 row
    if sweep:
        kns = sorted(sweep["image"].keys(), key=int)
        kn_int = [int(k) for k in kns]
        mi_img_v = [sweep["image"][k] for k in kns]
        mi_txt_v = [sweep["text"][k] for k in kns]
        ax.plot(kn_int, mi_img_v, "o-", color=C_IMG, ms=6, lw=1.4)
        ax.plot(kn_int, mi_txt_v, "s-", color=C_TXT, ms=6, lw=1.4)
        ax.axhline(floor_val, color="#888", ls=":", lw=0.7, alpha=0.7)
        ax.set_xlabel("KSG kNN parameter")
        ax.set_ylabel(r"MI($z^{(1)};z^{(0)}$) (nats)")
        ax.set_title("kNN sensitivity at $k{=}1$")
        ax.set_xticks(kn_int)
        ax.grid(True, alpha=0.3, lw=0.4)
        ax.set_ylim(0, max(max(mi_img_v), max(mi_txt_v)) * 1.4)
    else:
        ax.text(0.5, 0.5, "MI_iter1_knn_sweep not available",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="#888")
        ax.set_axis_off()

    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS2", cfg["pdf"])
    _save_mi_calibration_legend(out_dir, cfg, paper_gt0_img,
                                  paper_iter1_img, floor_val)


def _save_mi_calibration_legend(out_dir, cfg, paper_gt0_img,
                                  paper_iter1_img, floor_val):
    """Standalone legend covering both panels of FigureS2."""
    fig = plt.figure(figsize=(3.8, 2.4))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.96
    ax.text(0.04, y, "Left panel (calibration)",
            fontweight="bold", fontsize=10.5, va="top")

    y -= 0.13
    ax.plot([0.06, 0.20], [y, y], color="#888", ls="--", lw=0.9)
    ax.text(0.23, y, r"Identity ($I_{\rm est} = I_{\rm true}$)",
            fontsize=8.5, va="center")

    y -= 0.10
    ax.errorbar([0.13], [y], yerr=[0.012], fmt="o", ms=5,
                color=C_IMG, ecolor=C_IMG, elinewidth=0.7, capsize=2)
    ax.text(0.23, y, "KSG estimator (mean $\\pm$ SD, 10 reps)",
            fontsize=8.5, va="center")

    y -= 0.10
    ax.plot([0.06, 0.20], [y, y], color=C_ITER0, ls=":", lw=0.9)
    ax.text(0.23, y, f"Image MI($z^{{(0)}}$; real image) = {paper_gt0_img:.2f} nats",
            fontsize=8.5, va="center")

    y -= 0.10
    ax.plot([0.06, 0.20], [y, y], color=C_ITERK, ls=":", lw=0.9)
    ax.text(0.23, y, f"Image MI($z^{{(1)}}$; $z^{{(0)}}$) = {paper_iter1_img:.2f} nats",
            fontsize=8.5, va="center")

    y -= 0.16
    ax.text(0.04, y, "Right panel (kNN sweep)",
            fontweight="bold", fontsize=10.5, va="top")

    y -= 0.10
    ax.plot([0.06, 0.20], [y, y], color=C_IMG, lw=1.4)
    ax.scatter([0.13], [y], color=C_IMG, s=22, marker="o", zorder=3)
    ax.text(0.23, y, r"Image MI($z^{(1)}$; $z^{(0)}$)", fontsize=8.5, va="center")

    y -= 0.10
    ax.plot([0.06, 0.20], [y, y], color=C_TXT, lw=1.4)
    ax.scatter([0.13], [y], color=C_TXT, s=22, marker="s", zorder=3)
    ax.text(0.23, y, r"Text MI($z^{(1)}$; $z^{(0)}$)", fontsize=8.5, va="center")

    y -= 0.10
    ax.plot([0.06, 0.20], [y, y], color="#888", ls=":", lw=0.9)
    ax.text(0.23, y,
            f"Estimator floor at $I{{=}}0$ ({floor_val:.4f} nats)",
            fontsize=8.5, va="center")

    fig.savefig(out_dir / "FigureS2_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS2_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS2_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S_lyap_saturation — Estimator saturation under bounded support
# ════════════════════════════════════════════════════════════════════════════
#
# This panel CHARACTERIZES the saturation behavior of the finite-separation
# divergence-rate estimator under bounded support, on a synthetic system
# (coupled logistic, r=4, c=0.1) where the analytical Lyapunov exponent is
# known to be λ_true = ln(2) ≈ 0.6931. It is NOT a validation that our
# estimator equals the classical exponent; it shows that the estimator
# DECAYS monotonically with horizon as the trajectories occupy the basin,
# which is exactly the bounded-support behavior described in §3.2.
#
# The paper's per-anchor curve from Block B (chest X-ray loop) is plotted
# on the right with the same axes, showing the same monotonic decay
# pattern. This makes the bounded-support framing of the paper's absolute
# numbers self-evident.
#
# The framing is: same estimator, two systems with different physics,
# both produce the same monotonic decay because both have bounded support.
# We do not extract a "correct" Lyapunov exponent from either; we use
# the SIGNS and STABILITY across k as the inferentially meaningful
# quantities (per the rephrasing in §3.2 and §5.3).

def FigureS3(cfg, out_dir):
    """Finite-separation divergence-rate estimator: saturation under
    bounded support, on synthetic and paper data side by side.
    Legend saved separately as FigureS3_legend.png."""
    if not os.path.exists(cfg["lyap_synthetic"]):
        raise RuntimeError(f"lyapunov_synthetic.json not found at {cfg['lyap_synthetic']}")
    ls = _load_json_supp(cfg["lyap_synthetic"])
    aj = _load_json_supp(cfg["analysis_json"])

    fig, axes = plt.subplots(
        1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.4),
        sharex=False,
    )

    # ── Left: synthetic system (coupled logistic) ─────────────────────────
    ax = axes[0]
    lam_true = ls["lambda_true_analytical"]
    lam_a_per_k = np.array(ls["lambda_a_cohort_mean_per_k"])
    lam_sys_per_k = np.array(ls["lambda_sys_per_k"])
    K_synth = len(lam_a_per_k) - 1
    ks = np.arange(K_synth + 1)

    ax.axhline(lam_true, color="#222", ls="--", lw=1.1, alpha=0.75, zorder=3)
    ax.plot(ks[1:], lam_a_per_k[1:], "-", color=C_LANC, lw=1.6, zorder=4)
    ax.plot(ks[1:], lam_sys_per_k[1:], "-", color=C_LSYS, lw=1.4, zorder=4)
    ax.axhline(0, color=C_ZERO, lw=0.6, ls="-", alpha=0.4, zorder=1)

    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("Finite-time divergence rate")
    ax.set_title(
        rf"Synthetic: coupled logistic ($r{{=}}{ls['args']['r']}$, "
        rf"$c{{=}}{ls['args']['c']}$)", fontsize=9,
    )
    ax.grid(True, alpha=0.3, lw=0.4)
    ax.set_xlim(0, K_synth)

    # ── Right: paper data (chest X-ray loop) ──────────────────────────────
    ax = axes[1]
    paper_lsys = np.array(aj["B"]["lambda_sys_per_k"])
    K_paper = len(paper_lsys) - 1
    ks_p = np.arange(K_paper + 1)

    per_anchor = aj["B"]["lyapunov_per_anchor"]
    sids = sorted(per_anchor.keys())
    arrs = np.stack([np.asarray(per_anchor[s], dtype=float) for s in sids])
    per_anchor_mean = arrs.mean(axis=0)

    ax.plot(ks_p[1:], per_anchor_mean[1:], "-", color=C_LANC, lw=1.6, zorder=4)
    ax.plot(ks_p[1:], paper_lsys[1:], "-", color=C_LSYS, lw=1.4, zorder=4)
    ax.axhline(0, color=C_ZERO, lw=0.6, ls="-", alpha=0.4, zorder=1)

    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("")   # same quantity as the left panel; a label here collides with its title
    ax.set_title("Chest X-ray loop (paper data)")
    ax.grid(True, alpha=0.3, lw=0.4)
    ax.set_xlim(0, K_paper)

    fig.suptitle(
        "Same estimator, two bounded-support systems: monotonic decay of "
        r"$\bar\lambda_a$ with horizon",
        fontsize=8.5, y=1.02,
    )
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS3", cfg["pdf"])
    _save_lyap_saturation_legend(out_dir, cfg, lam_true)


def _save_lyap_saturation_legend(out_dir, cfg, lam_true):
    """Standalone legend covering both panels of FigureS3."""
    fig = plt.figure(figsize=(3.6, 1.9))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.92
    ax.text(0.04, y, "Curves (both panels)", fontweight="bold",
            fontsize=10.5, va="top")

    y -= 0.16
    ax.plot([0.06, 0.20], [y, y], color=C_LANC, lw=1.8)
    ax.text(0.23, y,
            r"Estimator $\bar\lambda_a$ (cohort mean, within-anchor)",
            fontsize=8.5, va="center")

    y -= 0.16
    ax.plot([0.06, 0.20], [y, y], color=C_LSYS, lw=1.6)
    ax.text(0.23, y,
            r"Estimator $\lambda_{\rm sys}$ (cross-anchor pairwise)",
            fontsize=8.5, va="center")

    y -= 0.16
    ax.plot([0.06, 0.20], [y, y], color="#222", ls="--", lw=1.0)
    ax.text(0.23, y,
            rf"Classical $\lambda = \ln 2 \approx {lam_true:.3f}$ "
            r"(left panel only)",
            fontsize=8.5, va="center")

    y -= 0.16
    ax.plot([0.06, 0.20], [y, y], color=C_ZERO, lw=0.8)
    ax.text(0.23, y, "zero", fontsize=8.5, va="center", color="#666")

    fig.savefig(out_dir / "FigureS3_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS3_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS3_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S_perm_gap — Permutation null gap statistic
# ════════════════════════════════════════════════════════════════════════════
#
# Compares the Bernoulli null (marginal-matched, ignores label
# correlations) and the column-independent permutation null (preserves
# marginals, destroys correlations) for the soft-clustering gap statistic
# at K=10 and K=100, i.e. whether the K_c=4 -> K_c=2 reduction depends on
# the choice of null. The permutation null at K=100
# returns K_c=2 (matches Bernoulli), while at K=10 it returns K_c=3
# (Bernoulli returned K_c=4). The K=100 collapse is therefore robust to
# null choice; the intermediate K=10 cluster count is mildly null-sensitive.

def FigureS5(cfg, out_dir):
    """Bernoulli vs permutation null gap statistic at K=10 and K=100.

    Note: the Bernoulli soft-cluster gap is computed at K=0 and K=100, the
    permutation null at K=10 and K=100. The K=10 panel therefore shows the permutation curve alone; the K=100
    panel shows both curves and is the direct robustness check.
    Legend saved separately as FigureS5_legend.png.
    """
    bk = _load_json_supp(cfg["block_k"])
    perm = bk.get("gap_perm_null")
    if not perm:
        raise RuntimeError("gap_perm_null missing in block_K_results.json")

    fig, axes = plt.subplots(
        1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.3),
        sharey=False,
    )

    best_perm_per_iter = {}
    best_bern_per_iter = {}

    for ax, k_probe_str in zip(axes, ["iter_10", "iter_100"]):
        k_probe = int(k_probe_str.split("_")[1])
        soft = bk.get(f"iter_{k_probe}", {}).get("soft")
        permres = perm.get(k_probe_str)
        if not permres:
            ax.text(0.5, 0.5, f"perm null missing at {k_probe_str}",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        ks_perm = sorted([int(k) for k in permres["per_k"].keys()])
        gap_perm_v = [permres["per_k"][str(k)]["gap"] for k in ks_perm]
        gap_perm_se = [permres["per_k"][str(k)]["gap_se"] for k in ks_perm]
        best_perm = permres["best_k_gap"]
        best_perm_per_iter[k_probe] = best_perm

        ax.errorbar(ks_perm, gap_perm_v, yerr=gap_perm_se, fmt="s-",
                    color=C_OOV_DOMINANT, ecolor=C_OOV_DOMINANT,
                    elinewidth=0.7, capsize=2, ms=4, lw=1.2, zorder=4)

        if soft is not None and "per_k" in soft:
            per_k_soft = soft["per_k"]
            ks_b = sorted([int(k) for k in per_k_soft.keys()])
            gap_b = [per_k_soft[str(k)]["gap"] for k in ks_b]
            gap_b_se = [per_k_soft[str(k)]["gap_se"] for k in ks_b]
            best_b = soft.get("best_k_gap")
            best_bern_per_iter[k_probe] = best_b
            ax.errorbar(ks_b, gap_b, yerr=gap_b_se, fmt="o-",
                        color=C_LSYS, ecolor=C_LSYS,
                        elinewidth=0.7, capsize=2, ms=4, lw=1.2, zorder=4)
        else:
            ax.text(
                0.98, 0.04,
                "Bernoulli null not computed at this iter",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.5, color="#888", style="italic",
            )

        # Annotate best-K values directly on the panel (varies per panel,
        # so does not belong in a global legend)
        anno_lines = [rf"Permutation null: best $K_c{{=}}{best_perm}$"]
        if k_probe in best_bern_per_iter:
            anno_lines.append(
                rf"Bernoulli null: best $K_c{{=}}{best_bern_per_iter[k_probe]}$"
            )
        ax.text(
            0.98, 0.98, "\n".join(anno_lines),
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor="#CCC", lw=0.5),
        )

        ax.axhline(0, color=C_ZERO, lw=0.5, ls="--", alpha=0.4, zorder=1)
        ax.set_xlabel(r"Cluster count $K_c$")
        ax.set_ylabel("Gap statistic")
        ax.set_title(rf"Probe iteration $K{{=}}{k_probe}$")
        ax.grid(True, alpha=0.3, lw=0.4)

    fig.suptitle("Soft-cluster gap statistic: Bernoulli vs permutation null",
                  fontsize=9, y=1.02)
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS5", cfg["pdf"])
    _save_perm_gap_legend(out_dir, cfg)


def _save_perm_gap_legend(out_dir, cfg):
    """Standalone legend for FigureS5."""
    fig = plt.figure(figsize=(3.6, 1.6))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.90
    ax.text(0.04, y, "Curves", fontweight="bold", fontsize=10.5, va="top")

    y -= 0.18
    ax.errorbar([0.13], [y], yerr=[0.018], fmt="s-", color=C_OOV_DOMINANT,
                ecolor=C_OOV_DOMINANT, elinewidth=0.7, capsize=2, ms=4, lw=1.4)
    ax.text(0.23, y,
            "Permutation null (column-shuffled, correlation-aware)",
            fontsize=8.5, va="center")

    y -= 0.18
    ax.errorbar([0.13], [y], yerr=[0.018], fmt="o-", color=C_LSYS,
                ecolor=C_LSYS, elinewidth=0.7, capsize=2, ms=4, lw=1.4)
    ax.text(0.23, y,
            "Bernoulli null (marginal-matched, original)",
            fontsize=8.5, va="center")

    y -= 0.18
    ax.plot([0.06, 0.20], [y, y], color=C_ZERO, lw=0.7, ls="--")
    ax.text(0.23, y, "zero", fontsize=8.5, va="center", color="#666")

    fig.savefig(out_dir / "FigureS5_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS5_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS5_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S_jaccard_autocorr — Two-timescale memory decomposition (Fig 11, App. G)
# ════════════════════════════════════════════════════════════════════════════
#
# Companion to Figure 6D in the main text, providing the full multi-lag
# curves from which the Appendix G Table 1 numbers are read. Two-panel
# figure: position autocorrelation vs lag (left) and kNN-Jaccard
# persistence vs lag (right), both for image and text channels in the
# late window k ∈ [50, 100], with their respective random baselines as
# dashed references. The separation in decay rate between autocorr and
# Jaccard is the two-timescale signature of motion within a basin
# (τ_macro ≫ τ_micro).

def FigureS11(cfg, out_dir):
    """Late-window position autocorrelation and kNN-Jaccard persistence
    vs lag, image + text channels, with random baselines.

    Two-panel layout matching FigureS3. Data source:
    long_horizon_results.json -> J -> {image,text} ->
    {autocorr_late_mean, knn_jaccard_late_mean, lags, random_pair_*}.
    Legend saved separately as FigureS11_legend.png.
    """
    lh = _load_json_supp(cfg["long_horizon"])
    if "J" not in lh:
        raise RuntimeError("Block J missing in long_horizon_results.json")

    J_img = lh["J"]["image"]
    J_txt = lh["J"]["text"]
    lags = np.asarray(J_img["lags"], dtype=int)

    # Late-window curves (k ≥ late_iter_start = 50)
    ac_img = np.asarray(J_img["autocorr_late_mean"], dtype=float)
    ac_txt = np.asarray(J_txt["autocorr_late_mean"], dtype=float)
    ac_img_se = np.asarray(J_img["autocorr_late_sem"], dtype=float)
    ac_txt_se = np.asarray(J_txt["autocorr_late_sem"], dtype=float)
    jc_img = np.asarray(J_img["knn_jaccard_late_mean"], dtype=float)
    jc_txt = np.asarray(J_txt["knn_jaccard_late_mean"], dtype=float)
    jc_img_se = np.asarray(J_img["knn_jaccard_late_sem"], dtype=float)
    jc_txt_se = np.asarray(J_txt["knn_jaccard_late_sem"], dtype=float)

    rb_ac_img = float(J_img["random_pair_autocorr"])
    rb_ac_txt = float(J_txt["random_pair_autocorr"])
    rb_jc = float(J_img["random_pair_jaccard"])  # same analytic baseline both channels
    k_nn_used = int(J_img.get("k_nn_used", 10))
    late_start = int(J_img.get("late_iter_start", 50))

    fig, axes = plt.subplots(
        1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.4),
        sharex=True,
    )

    # ── Left: position autocorrelation vs lag ─────────────────────────────
    ax = axes[0]
    ax.fill_between(lags, ac_img - ac_img_se, ac_img + ac_img_se,
                    color=C_IMG, alpha=0.18, lw=0)
    ax.fill_between(lags, ac_txt - ac_txt_se, ac_txt + ac_txt_se,
                    color=C_TXT, alpha=0.18, lw=0)
    ax.plot(lags, ac_img, marker="o", ms=3.5, lw=1.5, color=C_IMG, zorder=4)
    ax.plot(lags, ac_txt, marker="s", ms=3.5, lw=1.5, color=C_TXT, zorder=4)
    ax.axhline(rb_ac_img, color=C_IMG, lw=0.8, ls=":", alpha=0.7, zorder=2)
    ax.axhline(rb_ac_txt, color=C_TXT, lw=0.8, ls=":", alpha=0.7, zorder=2)

    ax.set_xlabel(r"Lag $\ell$ (iterations)")
    ax.set_ylabel("Position autocorrelation")
    ax.set_title("Macroscopic position memory")
    ax.set_xlim(0, lags.max() + 2)
    ax.grid(True, alpha=0.3, lw=0.4)

    # ── Right: kNN-Jaccard persistence vs lag ─────────────────────────────
    ax = axes[1]
    ax.fill_between(lags, jc_img - jc_img_se, jc_img + jc_img_se,
                    color=C_IMG, alpha=0.18, lw=0)
    ax.fill_between(lags, jc_txt - jc_txt_se, jc_txt + jc_txt_se,
                    color=C_TXT, alpha=0.18, lw=0)
    ax.plot(lags, jc_img, marker="o", ms=3.5, lw=1.5, color=C_IMG, zorder=4)
    ax.plot(lags, jc_txt, marker="s", ms=3.5, lw=1.5, color=C_TXT, zorder=4)
    ax.axhline(rb_jc, color="#666", lw=0.8, ls=":", alpha=0.75, zorder=2)

    ax.set_xlabel(r"Lag $\ell$ (iterations)")
    ax.set_ylabel(rf"$k$NN-Jaccard overlap ($k{{=}}{k_nn_used}$)")
    ax.set_title("Local neighbourhood persistence")
    ax.set_xlim(0, lags.max() + 2)
    ax.grid(True, alpha=0.3, lw=0.4)

    fig.suptitle(
        rf"Two-timescale memory decomposition (late window $k \geq {late_start}$): "
        r"$\tau_{\rm macro} \gg \tau_{\rm micro}$",
        fontsize=8.5, y=1.02,
    )
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS11", cfg["pdf"])
    _save_jaccard_autocorr_legend(out_dir, cfg, rb_ac_img, rb_ac_txt, rb_jc)


def _save_jaccard_autocorr_legend(out_dir, cfg, rb_ac_img, rb_ac_txt, rb_jc):
    """Standalone legend covering both panels of FigureS11."""
    fig = plt.figure(figsize=(4.0, 2.4))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.94
    ax.text(0.04, y, "Curves (both panels)", fontweight="bold",
            fontsize=10.5, va="top")

    y -= 0.13
    ax.plot([0.06, 0.20], [y, y], color=C_IMG, lw=1.6, marker="o", ms=4)
    ax.text(0.23, y, "Image channel (late window)", fontsize=8.5, va="center")

    y -= 0.13
    ax.plot([0.06, 0.20], [y, y], color=C_TXT, lw=1.6, marker="s", ms=4)
    ax.text(0.23, y, "Text channel (late window)", fontsize=8.5, va="center")

    y -= 0.16
    ax.text(0.04, y, "Random baselines", fontweight="bold",
            fontsize=10.5, va="top")

    y -= 0.13
    ax.plot([0.06, 0.20], [y, y], color=C_IMG, lw=0.9, ls=":")
    ax.text(0.23, y,
            rf"Image autocorr (cohort, ${rb_ac_img:.3f}$) — left panel",
            fontsize=8.5, va="center")

    y -= 0.13
    ax.plot([0.06, 0.20], [y, y], color=C_TXT, lw=0.9, ls=":")
    ax.text(0.23, y,
            rf"Text autocorr (cohort, ${rb_ac_txt:.3f}$) — left panel",
            fontsize=8.5, va="center")

    y -= 0.13
    ax.plot([0.06, 0.20], [y, y], color="#666", lw=0.9, ls=":")
    ax.text(0.23, y,
            rf"$k$NN-Jaccard (analytic, ${rb_jc:.4f}$) — right panel",
            fontsize=8.5, va="center")

    fig.savefig(out_dir / "FigureS11_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS11_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS11_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  S_sampler_sensitivity — CFG / DiT-step sweep (Fig 12, App. B.3)
# ════════════════════════════════════════════════════════════════════════════
#
# Two-panel sensitivity check on the loop's sampler hyperparameters.
# CFG sweep (left, T=100): CFG ∈ {2, 7}, with main run at CFG=4.
# Step sweep (right, CFG=4): T ∈ {25, 50}, with main run at T=100.
# Each setting: 20 anchors × 5 iterations. Quantity is mean cosine
# similarity between iter-k embedding and the GT anchor (image and
# text channels), with shaded ±SEM bands. The qualitative trajectory
# shape (rapid drop iter-0 → iter-3, plateau by iter-5) is identical
# across all four off-default settings, supporting the claim in §B.3
# that the information-loss and attractor findings are not artifacts
# of the sampler hyperparameters.

def _sweep_extract(summary, group_dict_key, group_value_label):
    """Extract per-iter mean ± SEM cosine arrays from a sweep summary.

    summary is the loaded JSON; group_dict_key is the per-group dict
    key ("per_cfg" or "per_steps"); group_value_label is the inner
    label that we want ("2.0", "7.0", "025", "050").

    Returns (iters, img_mean, img_sem, txt_mean, txt_sem, n).
    """
    grp = summary[group_dict_key][group_value_label]
    n = int(grp["n_trajectories"])
    iter_keys = sorted(
        [k for k in grp if k.startswith("iter_")],
        key=lambda k: int(k.split("_")[1]),
    )
    iters = np.array([int(k.split("_")[1]) for k in iter_keys])
    img_mu = np.array([grp[k]["image_cos_mean"] for k in iter_keys])
    img_sd = np.array([grp[k]["image_cos_std"]  for k in iter_keys])
    txt_mu = np.array([grp[k]["text_cos_mean"]  for k in iter_keys])
    txt_sd = np.array([grp[k]["text_cos_std"]   for k in iter_keys])
    img_se = img_sd / np.sqrt(max(n, 1))
    txt_se = txt_sd / np.sqrt(max(n, 1))
    return iters, img_mu, img_se, txt_mu, txt_se, n


def FigureS4(cfg, out_dir):
    """Sampler-setting sensitivity: cosine-to-anchor across CFG and
    DiT-step sweeps. Two-panel layout, image + text channels.

    Data sources:
        cfg["sweep_cfg"]  : per_cfg with CFG ∈ {2.0, 7.0}, T = 100
        cfg["sweep_step"] : per_steps with T ∈ {25, 50}, CFG = 4

    Legend saved separately as FigureS4_legend.png.
    """
    if not os.path.exists(cfg["sweep_cfg"]):
        raise RuntimeError(f"sweep_cfg not found at {cfg['sweep_cfg']}")
    if not os.path.exists(cfg["sweep_step"]):
        raise RuntimeError(f"sweep_step not found at {cfg['sweep_step']}")
    sc = _load_json_supp(cfg["sweep_cfg"])
    ss = _load_json_supp(cfg["sweep_step"])

    # Settings to plot (lighter → darker within each sweep)
    cfg_settings = [
        ("2.0", "$s{=}2$", "#9ecae1"),
        ("7.0", "$s{=}7$", "#08519c"),
    ]
    step_settings = [
        ("025", "$T{=}25$", "#fdae6b"),
        ("050", "$T{=}50$", "#a63603"),
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.4),
        sharey=True,
    )

    # ── Left: CFG sweep (T=100) ───────────────────────────────────────────
    ax = axes[0]
    n_cfg = None
    for label_key, _label_disp, color in cfg_settings:
        iters, img_mu, img_se, txt_mu, txt_se, n = _sweep_extract(
            sc, "per_cfg", label_key
        )
        n_cfg = n
        # Image: solid line + filled SEM band
        ax.fill_between(iters, img_mu - img_se, img_mu + img_se,
                        color=color, alpha=0.20, lw=0)
        ax.plot(iters, img_mu, "-o", color=color, lw=1.5, ms=4, zorder=4)
        # Text: dashed line, same color, no band (to keep panel readable)
        ax.plot(iters, txt_mu, "--s", color=color, lw=1.2, ms=3.5,
                alpha=0.85, zorder=4)

    ax.axhline(0, color=C_ZERO, lw=0.6, ls="-", alpha=0.4, zorder=1)
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("Cosine to anchor")
    ax.set_title(rf"CFG sweep ($T{{=}}100$, $n{{=}}{n_cfg}$ anchors)")
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.grid(True, alpha=0.3, lw=0.4)

    # ── Right: DiT-step sweep (CFG=4) ─────────────────────────────────────
    ax = axes[1]
    n_step = None
    for label_key, _label_disp, color in step_settings:
        iters, img_mu, img_se, txt_mu, txt_se, n = _sweep_extract(
            ss, "per_steps", label_key
        )
        n_step = n
        ax.fill_between(iters, img_mu - img_se, img_mu + img_se,
                        color=color, alpha=0.20, lw=0)
        ax.plot(iters, img_mu, "-o", color=color, lw=1.5, ms=4, zorder=4)
        ax.plot(iters, txt_mu, "--s", color=color, lw=1.2, ms=3.5,
                alpha=0.85, zorder=4)

    ax.axhline(0, color=C_ZERO, lw=0.6, ls="-", alpha=0.4, zorder=1)
    ax.set_xlabel("Iteration $k$")
    ax.set_title(rf"DiT-step sweep ($s{{=}}4$, $n{{=}}{n_step}$ anchors)")
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.grid(True, alpha=0.3, lw=0.4)

    fig.suptitle(
        "Sampler-setting sensitivity: cosine-to-anchor across CFG and "
        "denoising-step sweeps",
        fontsize=8.5, y=1.02,
    )
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS4", cfg["pdf"])
    _save_sampler_sensitivity_legend(
        out_dir, cfg,
        cfg_colors=[c[2] for c in cfg_settings],
        cfg_labels=[c[1] for c in cfg_settings],
        step_colors=[c[2] for c in step_settings],
        step_labels=[c[1] for c in step_settings],
    )


def _save_sampler_sensitivity_legend(out_dir, cfg,
                                     cfg_colors, cfg_labels,
                                     step_colors, step_labels):
    """Standalone legend covering both panels of FigureS4."""
    fig = plt.figure(figsize=(4.0, 2.6))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    y = 0.95
    ax.text(0.04, y, "Modality (line style)", fontweight="bold",
            fontsize=10.0, va="top")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color="#444", lw=1.6, marker="o", ms=4)
    ax.text(0.23, y, "Image cosine to anchor (with SEM band)",
            fontsize=8.5, va="center")

    y -= 0.11
    ax.plot([0.06, 0.20], [y, y], color="#444", lw=1.2, ls="--",
            marker="s", ms=3.5)
    ax.text(0.23, y, "Text cosine to anchor", fontsize=8.5, va="center")

    y -= 0.13
    ax.text(0.04, y, "CFG sweep (left panel)", fontweight="bold",
            fontsize=10.0, va="top")
    for color, label in zip(cfg_colors, cfg_labels):
        y -= 0.10
        ax.plot([0.06, 0.20], [y, y], color=color, lw=1.6)
        ax.text(0.23, y, rf"{label} (CFG scale)", fontsize=8.5, va="center")

    y -= 0.13
    ax.text(0.04, y, "DiT-step sweep (right panel)", fontweight="bold",
            fontsize=10.0, va="top")
    for color, label in zip(step_colors, step_labels):
        y -= 0.10
        ax.plot([0.06, 0.20], [y, y], color=color, lw=1.6)
        ax.text(0.23, y, rf"{label} (denoising steps)",
                fontsize=8.5, va="center")

    fig.savefig(out_dir / "FigureS4_legend.png", dpi=600,
                bbox_inches="tight", pad_inches=0.15)
    if cfg["pdf"]:
        fig.savefig(out_dir / "FigureS4_legend.pdf",
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  → FigureS4_legend.png")


# ════════════════════════════════════════════════════════════════════════════
#  Panel registry + main
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
#  Patient identity (retrieval JSONs), patient-anchored MI, observer and
#  report-generator robustness, clinician reader study
# ════════════════════════════════════════════════════════════════════════════
# The retrieval helpers (_retrieval_sweep, _k_axis, _k_curve, _null_band) are
# shared with the main-text identity panels.


def FigureS1(cfg, out_dir):
    """Per-component KSG MI (shared PCA-20, kNN=3) between iterate k and the
    REAL study (patient-anchored; Block E 'MI_*_gt_per_k') next to the MI
    between iterate k and the first generated state (trajectory memory,
    'MI_*_per_k'). The k=0
    trajectory-memory value is the estimator's self-information constant
    psi(N) - psi(kNN+1) and is not drawn. Grey band: permutation floor
    (real studies shuffled across patients; mean to 95th percentile over the
    probe iterations)."""
    aj = _load_json_supp(cfg["analysis_json"])
    E = aj["E"]
    for key in ("MI_img_gt_per_k", "MI_txt_gt_per_k", "MI_gt_floor"):
        if key not in E:
            raise RuntimeError(f"{key} missing in analysis_results.json Block E "
                               "(run analysis/dynamics.py --blocks A E)")
    gt_i = np.asarray(E["MI_img_gt_per_k"], float)
    gt_t = np.asarray(E["MI_txt_gt_per_k"], float)
    tm_i = np.asarray(E["MI_img_per_k"], float)
    tm_t = np.asarray(E["MI_txt_per_k"], float)
    k = np.arange(len(gt_i))
    floor = E["MI_gt_floor"]
    f_lo = min(v["mean"] for m in floor.values() for v in m.values())
    f_hi = max(v.get("p95", v["mean"]) for m in floor.values() for v in m.values())
    self_mi = E.get("self_mi_theory_psiN_minus_psi_kNN_plus_1")

    fig, ax = new_panel(width=PANEL_FULL_W, height=PANEL_DEFAULT_H + 0.4)
    ax.axhspan(f_lo, f_hi, color=C_NULL, alpha=0.28, lw=0, zorder=1,
               label="Permutation floor (mean to 95th pct.)")
    _k_curve(ax, k, gt_i, C_IMG, "o", "Image: MI($z^{(k)}$; real image)")
    _k_curve(ax, k, gt_t, C_TXT, "s", "Report: MI($z^{(k)}$; real report)")
    ax.plot(k[1:], tm_i[1:], ls="--", lw=1.0, color=C_IMG, alpha=0.6,
            label="Image: MI($z^{(k)}$; $z^{(0)}$), trajectory memory")
    ax.plot(k[1:], tm_t[1:], ls="--", lw=1.0, color=C_TXT, alpha=0.6,
            label="Report: MI($z^{(k)}$; $z^{(0)}$), trajectory memory")
    _k_axis(ax, int(k.max()))
    ax.set_ylabel("MI per PCA component (nats)")
    ax.set_ylim(0, max(gt_i.max(), gt_t.max(), tm_i[1:].max(), tm_t[1:].max()) * 1.25)
    ax.set_title("Patient-anchored MI reaches the estimator floor by $k\\approx 10$–$20$",
                 fontsize=9)
    if self_mi:
        ax.text(0.98, 0.40,
                f"trajectory memory at $k{{=}}0$ is the self-MI of identical inputs,\n"
                f"$\\psi(N)-\\psi(4) = {self_mi:.2f}$ nats (not shown)",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=C_ANNOT)
    ax.legend(loc="upper right", fontsize=6.8, frameon=False)
    ax.grid(True, alpha=0.3, lw=0.4)
    fig.tight_layout()
    _save_supp(fig, out_dir, "FigureS1", cfg["pdf"])


def Figure6DE(cfg, out_dir):
    """Left: own-vs-other gap normalized to its k=0 value under the two
    observers (same loop outputs, same N). Right: R@10 against chance. The
    decay shape is the same under both observers; the absolute retrieval
    level is observer dependent (BiomedCLIP reads less identity from chest
    radiographs than MedCLIP-XR-512)."""
    # color = observer (ours: the Figure 3 purple/blue; BiomedCLIP: green family),
    # marker = channel (circle image, square report), dashed = the alternative
    runs = [("MedCLIP-XR-512", _load_json_supp(cfg["retrieval_json"]), "-", (C_IMG, C_TXT)),
            ("BiomedCLIP", _load_json_supp(cfg["retrieval_biomedclip_json"]), "--",
             (C_ALT_OBS_IMG, C_ALT_OBS_TXT))]
    chans = (("image", 0, "o", "Generated image"), ("text", 1, "s", "Generated report"))
    fig, axes = plt.subplots(1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.4))

    ax = axes[0]
    for name, rj, ls, cols in runs:
        for chan, ci, mk, lab in chans:
            col = cols[ci]
            s = _retrieval_sweep(rj, chan)
            _k_curve(ax, s["k"], s["gap"] / s["gap"][0], col, mk, f"{lab}, {name}",
                     ls=ls, lw=1.3 if ls == "-" else 1.1)
    ax.axhline(0, color=C_NULL, lw=0.6, zorder=0)
    _k_axis(ax, 100)
    ax.set_ylabel("Patient-specific similarity\n(relative to $k{=}0$)")
    ax.set_ylim(-0.08, 1.08)
    ax.set_title("Decay under two observers", fontsize=9)
    ax.legend(loc="upper right", fontsize=6.5, frameon=False)
    ax.grid(True, alpha=0.3, lw=0.4)

    ax = axes[1]
    chance = None
    for name, rj, ls, cols in runs:
        for chan, ci, mk, lab in chans:
            col = cols[ci]
            s = _retrieval_sweep(rj, chan)
            chance = s["chance_R10"]
            _k_curve(ax, s["k"], 100 * s["R10"], col, mk, f"{lab}, {name}",
                     ls=ls, lw=1.3 if ls == "-" else 1.1,
                     band=(100 * s["R10_lo"], 100 * s["R10_hi"]) if ls == "-" else None,
                     alpha_band=0.12)
    ax.axhline(100 * chance, color=C_NULL, lw=0.8, ls=":", zorder=2,
               label=f"Chance ({100 * chance:.1f}%)")
    _k_axis(ax, 100)
    ax.set_ylabel("Real study retrieved in top 10 (%)")
    ax.set_title("Retrieval under two observers", fontsize=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=6.5, frameon=False)
    ax.grid(True, alpha=0.3, lw=0.4)

    fig.tight_layout()
    _save_supp(fig, out_dir, "Figure6DE", cfg["pdf"])


def Figure6FG(cfg, out_dir):
    """Both loops evaluated on the same 100 anchors with the same
    MedCLIP-XR-512 observer and the same 100-study gallery (main run restricted
    with --study_subset_dir). Left: mean cosine between iterate k and the
    patient's real study. Right: own-vs-other gap against the permutation null
    (N=100). The CheXagent loop collapses with the same early time course but
    keeps a small gap above the null at k=100."""
    # color = loop (ours: the Figure 3 purple/blue; CheXagent loop: orange family),
    # marker = channel (circle image, square report), dashed = the alternative
    runs = [("MAIRA-2 loop", _load_json_supp(cfg["retrieval_shared100_json"]), "-", (C_IMG, C_TXT)),
            ("CheXagent loop", _load_json_supp(cfg["retrieval_chexagent_json"]), "--",
             (C_ALT_GEN_IMG, C_ALT_GEN_TXT))]
    chans = (("image", 0, "o", "Generated image"), ("text", 1, "s", "Generated report"))
    n0, n1 = runs[0][1]["N"], runs[1][1]["N"]
    if n0 != n1:
        print(f"  WARNING: gallery sizes differ ({n0} vs {n1}); the comparison "
              "is only fair on the same anchors")
    fig, axes = plt.subplots(1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 0.4))

    ax = axes[0]
    for name, rj, ls, cols in runs:
        for chan, ci, mk, lab in chans:
            col = cols[ci]
            s = _retrieval_sweep(rj, chan)
            _k_curve(ax, s["k"], s["own_cos"], col, mk, f"{lab}, {name}",
                     ls=ls, lw=1.3 if ls == "-" else 1.1)
    _k_axis(ax, 100)
    ax.set_ylabel("Cosine similarity to the real study")
    ax.set_title("Similarity to the patient's real study", fontsize=9)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.45 * (hi - lo))   # room for the legend above the curves
    ax.legend(loc="upper right", fontsize=6.5, frameon=False)
    ax.grid(True, alpha=0.3, lw=0.4)

    ax = axes[1]
    lo_l, hi_l, kk = [], [], None
    for name, rj, ls, cols in runs:
        for chan, ci, mk, lab in chans:
            col = cols[ci]
            s = _retrieval_sweep(rj, chan)
            kk = s["k"]
            lo_l.append(s["null_lo"]); hi_l.append(s["null_hi"])
            _k_curve(ax, s["k"], s["gap"], col, mk, f"{lab}, {name}",
                     ls=ls, lw=1.3 if ls == "-" else 1.1,
                     band=(s["gap_lo"], s["gap_hi"]) if ls == "-" else None,
                     alpha_band=0.12)
    _null_band(ax, kk, lo_l, hi_l)
    ax.axhline(0, color=C_NULL, lw=0.6, zorder=0)
    _k_axis(ax, 100)
    ax.set_ylabel("Patient-specific similarity\n($\\Delta$ cosine)")
    ax.set_title("Patient-specific similarity against chance", fontsize=9)
    ax.grid(True, alpha=0.3, lw=0.4)

    fig.tight_layout()
    _save_supp(fig, out_dir, "Figure6FG", cfg["pdf"])


def Figure6BC(cfg, out_dir):
    """Clinician reader study (reader_study/analyze.py results.json).
    Left (E2): report-to-origin matching accuracy, five alternatives (chance
    20%): per reader (thin, paired) and pooled with Wilson 95% CI, k=0 vs
    k=100. Right (E5): regex OCV taxonomy against the two readers' checklist,
    per concept: sensitivity and PPV, with the number of reader-positive
    reports. Image plausibility ratings (E9) are reported in the text."""
    R = _load_json_supp(cfg["clinician_json"])
    e2, e5 = R["E2"], R["E5"]

    fig, axes = plt.subplots(1, 2, figsize=(PANEL_FULL_W, PANEL_DEFAULT_H + 1.2),
                             gridspec_kw={"width_ratios": [1.0, 1.75]})

    # ── Left: E2 ────────────────────────────────────────────────────────────
    ax = axes[0]
    conds = [("control_k0", "$k{=}0$", C_ITER0), ("test_k100", "$k{=}100$", C_ITERK)]
    x = np.array([0.0, 1.0])
    readers = sorted(e2["per_reader"])
    rng = np.random.default_rng(0)
    for r in readers:
        y = [100 * e2["per_reader"][r][c] for c, _, _ in conds]
        xj = x + rng.uniform(-0.06, 0.06)
        ax.plot(xj, y, color="#B5B5B5", lw=0.7, zorder=2)
        ax.plot(xj, y, ls="none", marker="o", ms=3.2, color="#9A9A9A", mec="white",
                mew=0.4, zorder=3)
    for xi, (c, lab, col) in zip(x, conds):
        d = e2["conditions"][c]
        acc, (lo, hi) = 100 * d["acc"], (100 * d["ci"][0], 100 * d["ci"][1])
        ax.errorbar([xi], [acc], yerr=[[acc - lo], [hi - acc]], fmt="D", ms=5.5,
                    color=col, ecolor=col, elinewidth=1.2, capsize=3, zorder=5)
        ax.text(xi + 0.13, acc, f"{acc:.0f}%\n({d['correct']}/{d['n']})",
                fontsize=7, va="center", ha="left", color=C_ANNOT)
    ax.axhline(100 * e2["chance"], color=C_NULL, lw=0.8, ls=":", zorder=1)
    ax.text(-0.42, 100 * e2["chance"] + 1.5, "chance", fontsize=6.5, ha="left",
            va="bottom", color=C_ANNOT)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab, _ in conds])
    ax.set_xlim(-0.45, 1.55)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Report matched to its origin (%)")
    p = e2.get("control_vs_test_p")
    if p:
        mant, expo = f"{p:.1e}".split("e")
        p_str = f" ($p = {mant}\\times10^{{{int(expo)}}}$)"
    else:
        p_str = ""
    ax.set_title(f"Reader matching, {e2['n_readers']} readers{p_str}", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", alpha=0.3, lw=0.4)

    # ── Right: E5 ───────────────────────────────────────────────────────────
    ax = axes[1]
    concepts = sorted(e5["per_concept"])          # taxonomy order A..N
    labels, sens, ppv, npos = [], [], [], []
    for c in concepts:
        d = e5["per_concept"][c]
        labels.append(d["label"].replace("OOV", "OCV"))
        sens.append(100 * d["sens"]); ppv.append(100 * d["ppv"]); npos.append(d["n_human_pos"])
    y = np.arange(len(labels))
    ax.barh(y - 0.19, sens, height=0.36, color=C_GT, alpha=0.85, label="Sensitivity")
    ax.barh(y + 0.19, ppv, height=0.36, color=C_NEUTRAL, alpha=0.85, label="PPV")
    for yi, n in zip(y, npos):
        ax.text(102, yi, f"$n{{=}}{n}$", fontsize=6.5, va="center", ha="left", color=C_ANNOT)
    ax.set_yticks(y); ax.set_yticklabels([shorten_label(l, 36) for l in labels], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Regex taxonomy vs readers (%)")
    n_rep = sum(v for v in (e5["per_concept"][concepts[0]].get(k, 0) for k in ("TP", "FP", "FN", "TN")))
    ax.set_title(f"OCV taxonomy validation ({e5['n_readers']} readers, {n_rep} reports)",
                 fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6.8,
              frameon=False)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.3, lw=0.4)

    fig.tight_layout()
    _save_supp(fig, out_dir, "Figure6BC", cfg["pdf"])


PANELS_supp = {
    "FigureS10A":  FigureS10A,
    "FigureS10B":  FigureS10B,
    "Figure5C":  Figure5C,
    "Figure5D":  Figure5D,
    
    
    "FigureS6":   FigureS6,
    "FigureS7":   FigureS7,
    "FigureS9":   FigureS9,
    "FigureS8":  FigureS8,
    "FigureS2": FigureS2,
    "FigureS3": FigureS3,
    "FigureS5":       FigureS5,
    "FigureS11":    FigureS11,
    "FigureS4": FigureS4,
    "FigureS9_exemplar": FigureS9_exemplar,
    "FigureS1":  FigureS1,
    "Figure6DE":    Figure6DE,
    "Figure6FG":  Figure6FG,
    "Figure6BC": Figure6BC,
}


def main_supp():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", default="all",
                   help='"all" or comma-separated panel keys')
    p.add_argument("--out_dir",       default=DEFAULTS_supp["out_dir"])
    p.add_argument("--block_k",       default=DEFAULTS_supp["block_k"])
    p.add_argument("--analysis_json", default=DEFAULTS_supp["analysis_json"])
    p.add_argument("--long_horizon",  default=DEFAULTS_supp["long_horizon"])
    p.add_argument("--geom_summary",  default=DEFAULTS_supp["geom_summary"])
    p.add_argument("--mi_calibration", default=DEFAULTS_supp["mi_calibration"],
                   help="Path to mi_calibration.json (for FigureS2)")
    p.add_argument("--lyap_synthetic", default=DEFAULTS_supp["lyap_synthetic"],
                   help="Path to lyapunov_synthetic.json (for FigureS3)")
    p.add_argument("--sweep_cfg", default=DEFAULTS_supp["sweep_cfg"],
                   help="Path to chexgen_cfg_sweep/sweep_summary.json "
                        "(for FigureS4)")
    p.add_argument("--sweep_step", default=DEFAULTS_supp["sweep_step"],
                   help="Path to chexgen_step_sweep/sweep_summary.json "
                        "(for FigureS4)")
    p.add_argument("--main_dir",      default=DEFAULTS_supp["main_dir"],
                   help="HPC trajectory dir (only for FigureS9_exemplar)")
    p.add_argument("--ref_dir",       default=DEFAULTS_supp["ref_dir"],
                   help="HPC reference embeddings dir (only for FigureS9_exemplar)")
    p.add_argument("--asym_K_load", type=int, default=10,
                   help="Iterations to load for the UMAP asymmetry panel (default 10)")
    p.add_argument("--retrieval_json", default=DEFAULTS_supp["retrieval_json"],
                   help="identity_retrieval.json, main run (Figure6DE)")
    p.add_argument("--retrieval_biomedclip_json", default=DEFAULTS_supp["retrieval_biomedclip_json"],
                   help="identity_retrieval.json, BiomedCLIP observer (Figure6DE)")
    p.add_argument("--retrieval_chexagent_json", default=DEFAULTS_supp["retrieval_chexagent_json"],
                   help="identity_retrieval.json, CheXagent loop (Figure6FG)")
    p.add_argument("--retrieval_shared100_json", default=DEFAULTS_supp["retrieval_shared100_json"],
                   help="identity_retrieval.json, main run on the CheXagent anchors "
                        "(Figure6FG)")
    p.add_argument("--clinician_json", default=DEFAULTS_supp["clinician_json"],
                   help="reader_study/results.json (Figure6BC)")
    p.add_argument("--pdf", action="store_true",
                   help="Also save PDF copies alongside PNGs")
    p.add_argument("--list", action="store_true", help="List panels and exit")
    args = p.parse_args()

    if args.list:
        for k in PANELS_supp:
            print(f"  {k}")
        return

    apply_style()

    cfg = {
        "block_k":        args.block_k,
        "analysis_json":  args.analysis_json,
        "long_horizon":   args.long_horizon,
        "geom_summary":   args.geom_summary,
        "mi_calibration": args.mi_calibration,
        "lyap_synthetic": args.lyap_synthetic,
        "sweep_cfg":      args.sweep_cfg,
        "sweep_step":     args.sweep_step,
        "main_dir":       args.main_dir,
        "ref_dir":        args.ref_dir,
        "asym_K_load":    args.asym_K_load,
        "retrieval_json":            args.retrieval_json,
        "retrieval_biomedclip_json": args.retrieval_biomedclip_json,
        "retrieval_chexagent_json":  args.retrieval_chexagent_json,
        "retrieval_shared100_json":  args.retrieval_shared100_json,
        "clinician_json": args.clinician_json,
        "pdf":            args.pdf,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.panels == "all":
        keys = list(PANELS_supp.keys())
    else:
        keys = [k.strip() for k in args.panels.split(",") if k.strip()]
        unknown = [k for k in keys if k not in PANELS_supp]
        if unknown:
            print(f"ERROR: unknown panel(s): {unknown}")
            print(f"Available: {list(PANELS_supp.keys())}")
            sys.exit(1)

    print(f"[supp] Generating {len(keys)} panel(s) → {out_dir}")
    for k in keys:
        print(f"[{k}]")
        try:
            PANELS_supp[k](cfg, out_dir)
        except Exception as e:
            print(f"  ✗ FAILED: {type(e).__name__}: {e}")
    print("[supp] Done.")


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point: one script for both figure sets
# ══════════════════════════════════════════════════════════════════════════════

def make_figures_main():
    """python figures/make_figures.py --set main|supp [--panels ...] [other options of that set]
    --set main -> main-text panels
    --set supp -> supplementary panels
    All other options are passed unchanged to that set's parser (--help after --set lists them)."""
    argv = sys.argv[1:]
    which = "main"
    if "--set" in argv:
        i = argv.index("--set")
        which = argv[i + 1]
        del argv[i:i + 2]
    if which not in ("main", "supp"):
        raise SystemExit("--set must be 'main' or 'supp'")
    sys.argv = [sys.argv[0] + f" --set {which}"] + argv
    (main if which == "main" else main_supp)()


if __name__ == "__main__":
    make_figures_main()
