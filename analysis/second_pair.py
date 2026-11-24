#!/usr/bin/env python3
"""
second_pair.py — the main loop (MAIRA-2 ↔ ChexGen) and the second report generator (CheXagent-2-3b ↔ ChexGen)
on the same 100 anchors (Table S2: cosines, CheXpert profiles, OCV class, surface form).

Uses the analysis functions of analysis/profiles.py and analysis/surface_form.py on each run, restricted
to the anchors listed in docs/ids/chexagent_anchors.txt that are complete in both runs.

KSG mutual information is off by default (--with_mi; illustrative only at N = 100).

  python analysis/second_pair.py \
    --main_dir      $RESULTS_DIR/chexgen_long \
    --chexagent_dir $RESULTS_DIR/chexagent \
    --data_csv      $DATA_CSV \
    --out_dir       $ANALYSIS_DIR/second_pair \
    [--override_metrics_dir DIR]   # read <DIR>/<sid>/metrics.json for the main run when present
Outputs: second_pair.json (aggregates per run), second_pair.md, second_pair.csv
"""

import argparse, csv, json, math, os, sys
from collections import Counter
import numpy as np

# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()

# ---- analysis functions of profiles.py and surface_form.py --------------------
from profiles import (              # noqa: E402
    get_chexpert_extractor, load_gt_labels, hard_profile_stats,
    mode_purity_analysis, categorize_empty_report,
)
try:
    from surface_form import bleu4_smoothed  # pulls matplotlib; guard just in case
    _HAVE_BLEU = True
except Exception as e:                                 # noqa: BLE001
    print(f"[warn] could not import bleu4_smoothed ({e}); BLEU-4 will be skipped")
    bleu4_smoothed = None
    _HAVE_BLEU = False


def rd(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return None


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def complete(sid, d):
    sd = os.path.join(d, sid)
    return (os.path.exists(os.path.join(sd, "metrics.json")) and
            os.path.exists(os.path.join(sd, "findings_iter_000.txt")) and
            os.path.exists(os.path.join(sd, "findings_iter_100.txt")))


# ══════════════════════════════════════════════════════════════════════════════
def compute_run(name, traj_dir, anchors, chx_fn, gt_map, gtf_map, with_mi, override_metrics_dir=None):
    recs = []
    for sid in anchors:
        sd = os.path.join(traj_dir, sid)
        ov = os.path.join(override_metrics_dir, sid, "metrics.json") if override_metrics_dir else None
        m = load_json(ov if ov and os.path.exists(ov) else os.path.join(sd, "metrics.json"))
        f0 = rd(os.path.join(sd, "findings_iter_000.txt"))
        f100 = rd(os.path.join(sd, "findings_iter_100.txt"))
        if m is None or f0 is None or f100 is None:
            continue
        ic = m.get("image_cosine", []); tc = m.get("text_cosine", [])
        if len(ic) <= 100 or len(tc) <= 100:
            continue
        prof100 = chx_fn(f100)
        cat100 = categorize_empty_report(f100)
        gtlab = gt_map.get(sid, frozenset())
        gtf = gtf_map.get(sid, "")
        inter = prof100 & gtlab; union = prof100 | gtlab
        recs.append({
            "sid": sid,
            "ic0": float(ic[0]), "ic100": float(ic[100]),
            "ic_plateau": float(np.mean(ic[50:101])), "ic_plateau_std": float(np.std(ic[50:101])),
            "tc0": float(tc[0]), "tc100": float(tc[100]),
            "prof100": prof100, "gtlab": gtlab,
            "empty100": len(prof100) == 0,
            "has_oov100": len(cat100["all_oov_categories"]) > 0,
            "primary100": cat100["primary_category"],
            "bleu100": (bleu4_smoothed(gtf, f100) if (_HAVE_BLEU and gtf) else None),
            "recall100": (len(inter) / len(gtlab)) if gtlab else None,
            "jacc100": (len(inter) / len(union)) if union else None,
        })

    prof100_list = [r["prof100"] for r in recs]
    gt_list = [r["gtlab"] for r in recs]
    hp_k = hard_profile_stats(prof100_list)
    hp_gt = hard_profile_stats(gt_list)
    purity = mode_purity_analysis(prof100_list, gt_list, top_n=30)
    # size-weighted within-mode GT-match vs chance (GT prevalence)
    wsz = sum(r["size_K"] for r in purity) or 1
    wm_match = sum(r["size_K"] * r["gt_match_rate"] for r in purity) / wsz
    wm_chance = sum(r["size_K"] * r["prev_GT"] for r in purity) / wsz

    def mean(key):
        v = [r[key] for r in recs if r[key] is not None]
        return float(np.mean(v)) if v else float("nan")

    empty_primaries = [r["primary100"] for r in recs if r["empty100"]]
    dom = Counter(empty_primaries).most_common(1)
    dom_cat, dom_n = (dom[0][0], dom[0][1]) if dom else ("(none)", 0)

    agg = {
        "name": name, "n_anchors": len(recs),
        "one_step_image_cos": mean("ic0"), "attractor_image_cos_k100": mean("ic100"),
        "boundedness_plateau_cos": mean("ic_plateau"),
        "boundedness_plateau_std": mean("ic_plateau_std"),
        "one_step_text_cos": mean("tc0"), "attractor_text_cos_k100": mean("tc100"),
        "distinct_profiles_gt": hp_gt["distinct_profiles"],
        "distinct_profiles_k100": hp_k["distinct_profiles"],
        "entropy_bits_gt": hp_gt["entropy_bits"], "entropy_bits_k100": hp_k["entropy_bits"],
        "top1_coverage_k100": hp_k["top_n_coverage"]["top1"],
        "top5_coverage_k100": hp_k["top_n_coverage"]["top5"],
        "within_mode_gt_match_k100": wm_match, "within_mode_chance_k100": wm_chance,
        "oov_attractor_fraction_k100": float(np.mean([r["has_oov100"] and r["empty100"] for r in recs])) if recs else float("nan"),
        "dominant_oov_category_k100": dom_cat,
        "dominant_oov_prevalence_k100": dom_n / len(recs) if recs else float("nan"),
        "bleu4_k100": mean("bleu100"), "recall_k100": mean("recall100"), "jaccard_k100": mean("jacc100"),
    }

    if with_mi:
        agg["one_step_mi_image_ILLUSTRATIVE"] = _illustrative_mi(traj_dir, anchors)

    return agg, recs


def _illustrative_mi(traj_dir, anchors):
    """N=100 KSG MI, GT-image vs first-generated-image embeds. ILLUSTRATIVE ONLY."""
    try:
        from mi_calibration import estimate_mi_paper_style
    except Exception as e:                             # noqa: BLE001
        return f"n/a ({e})"
    X, Y = [], []
    for sid in anchors:
        sd = os.path.join(traj_dir, sid)
        a = os.path.join(sd, "anchor_img_embed.npy")
        b = os.path.join(sd, "img_embed_iter_000.npy")
        if os.path.exists(a) and os.path.exists(b):
            X.append(np.load(a)); Y.append(np.load(b))
    if len(X) < 20:
        return "n/a (too few embeds)"
    try:
        mi = estimate_mi_paper_style(np.array(X), np.array(Y))
        mi = mi[0] if isinstance(mi, tuple) else mi     # (mean_mi, per_component_list)
        return float(mi)
    except Exception as e:                             # noqa: BLE001
        return f"n/a ({e})"


# ══════════════════════════════════════════════════════════════════════════════
def f3(x): return "n/a" if not isinstance(x, (int, float)) or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
def f2(x): return "n/a" if not isinstance(x, (int, float)) or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"
def pc(x): return "n/a" if not isinstance(x, (int, float)) or (isinstance(x, float) and math.isnan(x)) else f"{100*x:.0f}%"


def write_outputs(out_dir, aggs, with_mi):
    os.makedirs(out_dir, exist_ok=True)
    M, C = aggs["main"], aggs["chexagent"]

    # table rows: (label, formatter, key)
    rows = [
        ("One-step image cosine→GT (iter 0)", f3, "one_step_image_cos"),
        ("Attractor image cosine→GT (k=100)", f3, "attractor_image_cos_k100"),
        ("Boundedness: image cos plateau k50–100 (±std)", None, "_plateau"),
        ("One-step text cosine→GT (iter 0)", f3, "one_step_text_cos"),
        ("Attractor text cosine→GT (k=100)", f3, "attractor_text_cos_k100"),
        ("Distinct CheXpert profiles (k=100)", int, "distinct_profiles_k100"),
        ("Profile entropy bits (k=100)", f2, "entropy_bits_k100"),
        ("Top-1 profile coverage (k=100)", pc, "top1_coverage_k100"),
        ("Within-mode GT-match (k=100)  [chance]", None, "_wmatch"),
        ("OCV-attractor fraction (k=100)", pc, "oov_attractor_fraction_k100"),
        ("Dominant OCV mode (k=100)", None, "_dom"),
        ("Surface-form BLEU-4 (k=100)", f3, "bleu4_k100"),
        ("Surface-form CheXpert recall (k=100)", pc, "recall_k100"),
        ("Surface-form Jaccard (k=100)", f3, "jaccard_k100"),
    ]
    if with_mi:
        rows.append(("One-step image KSG MI [N=100, illustrative]", None, "_mi"))

    def cell(agg, fmt, key):
        if key == "_plateau":
            return f"{f3(agg['boundedness_plateau_cos'])} (±{f3(agg['boundedness_plateau_std'])})"
        if key == "_wmatch":
            return f"{pc(agg['within_mode_gt_match_k100'])}  [{pc(agg['within_mode_chance_k100'])}]"
        if key == "_dom":
            return f"{agg['dominant_oov_category_k100']} ({pc(agg['dominant_oov_prevalence_k100'])})"
        if key == "_mi":
            v = agg.get("one_step_mi_image_ILLUSTRATIVE")
            return f2(v) if isinstance(v, float) else str(v)
        return fmt(agg[key])

    gt_map_row = {"Distinct CheXpert profiles (k=100)": M["distinct_profiles_gt"],
                  "Profile entropy bits (k=100)": M["entropy_bits_gt"]}

    L = ["# Main loop and second report generator on the same anchors\n",
         f"Anchors: **{M['n_anchors']}** (main), {C['n_anchors']} (CheXagent). Same MedCLIP-XR-512 observer; K = 100.\n",
         "| Quantity | GT | MAIRA-2 ↔ ChexGen | CheXagent-2-3b ↔ ChexGen |",
         "|---|---|---|---|"]
    for label, fmt, key in rows:
        gtc = ""
        if label in gt_map_row:
            gtc = f2(gt_map_row[label]) if "entropy" in label else str(gt_map_row[label])
        L.append(f"| {label} | {gtc} | {cell(M, fmt, key)} | {cell(C, fmt, key)} |")
    with open(os.path.join(out_dir, "second_pair.md"), "w") as f:
        f.write("\n".join(L) + "\n")

    with open(os.path.join(out_dir, "second_pair.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "GT", "main", "chexagent"])
        for label, fmt, key in rows:
            w.writerow([label, gt_map_row.get(label, ""), cell(M, fmt, key), cell(C, fmt, key)])

    with open(os.path.join(out_dir, "second_pair.json"), "w") as f:
        json.dump({"aggregates": aggs}, f, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main_dir", default=str(repo_config.RESULTS_DIR / "chexgen_long"))
    ap.add_argument("--chexagent_dir", default=str(repo_config.RESULTS_DIR / "chexagent"))
    ap.add_argument("--data_csv", default=str(repo_config.DATA_CSV))
    ap.add_argument("--anchors", default=str(repo_config.REPO_DIR / "docs" / "ids" / "chexagent_anchors.txt"),
                    help="text file with one study id per line ('#' lines ignored)")
    ap.add_argument("--out_dir", default=str(repo_config.ANALYSIS_DIR / "second_pair"))
    ap.add_argument("--with_mi", action="store_true", help="also compute N=100 KSG MI (illustrative only)")
    ap.add_argument("--override_metrics_dir", default=None,
                    help="main run only: read <dir>/<sid>/metrics.json instead of the run folder's when present "
                         "(for studies whose metrics.json lacks the per-iteration lists; docs/RUN_NOTES.md)")
    args = ap.parse_args()

    dirs = {"main": args.main_dir, "chexagent": args.chexagent_dir}

    chx_fn, chx_name = get_chexpert_extractor("auto")
    print(f"CheXpert extractor = {chx_name}")
    gt_map, _avail, gtf_map = load_gt_labels(args.data_csv)

    anchors = [l.strip() for l in open(args.anchors) if l.strip() and not l.startswith("#")]
    shared = sorted(s for s in anchors if s in gt_map and all(complete(s, d) for d in dirs.values()))
    print(f"Anchors listed: {len(anchors)}; complete in both runs: {len(shared)}")

    aggs = {}
    for name, d in dirs.items():
        agg, _recs = compute_run(name, d, shared, chx_fn, gt_map, gtf_map, args.with_mi,
                                 override_metrics_dir=args.override_metrics_dir if name == "main" else None)
        aggs[name] = agg
        print(f"  {name}: n={agg['n_anchors']}  img_cos0={agg['one_step_image_cos']:.3f} "
              f"-> k100={agg['attractor_image_cos_k100']:.3f}  distinct(k100)={agg['distinct_profiles_k100']}  "
              f"dom_OCV={agg['dominant_oov_category_k100']}")

    write_outputs(args.out_dir, aggs, args.with_mi)
    print(f"\nwrote: {args.out_dir}/second_pair.json, .md, .csv")


if __name__ == "__main__":
    main()
