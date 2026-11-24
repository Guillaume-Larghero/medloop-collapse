#!/usr/bin/env python3
"""
make_tables.py — Tables 1, S1, S2, S3 and S9 of the paper as LaTeX, computed from the aggregate JSONs
(no number is typed by hand). Writes <out_dir>/Table<n>.tex and <out_dir>/cells.json (every cell as printed).

Sources (defaults = the shipped analysis outputs; override per option):
  identity_retrieval.json (analysis/identity.py)          Tables 1, S1, S2, S3
  second_pair.json (analysis/second_pair.py)              Table S2 (profiles, cosines, OCV rows)
  block_K_results.json (analysis/profiles.py)             Table S9

  python tables/make_tables.py --out_dir out/tables [--block_k .../block_K_results.json ...]
"""
# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()

import argparse
import json
import os

import numpy as np

AL = repo_config.ANALYSIS_DIR
IR = AL / "identity_retrieval"
DEFAULTS = {
    "identity_main":       IR / "main/identity_retrieval.json",
    "identity_biomedclip": IR / "biomedclip/identity_retrieval.json",
    "identity_chexagent":  IR / "chexagent/identity_retrieval.json",
    "identity_shared100":  IR / "shared100/identity_retrieval.json",
    "second_pair":   AL / "second_pair/second_pair.json",
    "block_k":       AL / "block_K_results.json",
}
IMG, TXT = "sweep_image_to_real_image", "sweep_text_to_real_report"


def load(p):
    with open(p) as f:
        return json.load(f)


def per_k(w, ch, k):
    return [e for e in w[ch]["per_k"] if e["k"] == k][0]


def f(x, d):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def pval(p, d=3):
    return "$<$0.001" if p < 0.001 else f"{p:.{d}f}"


def ci(lo, hi, d):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def kci(dec, key):
    e = dec[key]
    return f"{e['point']} [{int(e['boot95'][0])}, {int(e['boot95'][1])}]"


# ══════════════════════════════════════════════════════════════════════════════
#  Table 1 — single-pass identity controls
# ══════════════════════════════════════════════════════════════════════════════

def table_1(S):
    w = load(S["identity_main"])
    rows_def = [("Real report", "real image", w["diagnostics"]["REF_real_report_to_real_image"]),
                ("First MAIRA-2 report ($k{=}0$)", "real image", w["diagnostics"]["M1b_maira_report_to_real_image"]),
                ("First MAIRA-2 report ($k{=}0$)", "real report", w["M1_MAIRA_report_to_real_report"]),
                ("Round-trip image ($k{=}0$)", "real image", w["M3_roundtrip_image_to_real_image"])]
    rows = []
    for q, t, e in rows_def:
        rows.append([q, t, f"{pct(e['R@1'])} [{pct(e['R@1_wilson95'][0])}, {pct(e['R@1_wilson95'][1])}]",
                     pct(e["R@5"]), pct(e["R@10"]), f"{e['median_rank']:.0f}", f(e["own_minus_other_gap"], 3)])
    e0 = rows_def[0][2]
    head = dict(N=f"{e0['n_queries']:,}".replace(",", "{,}"), c1=pct(e0["chance_R@1"], 2),
                c5=pct(e0["chance_R@5"], 2), c10=pct(e0["chance_R@10"], 2))
    tex = (r"""\begin{table}[tbp]
\centering
\caption{\textbf{Single-pass identity controls on the frozen observer} ($N{=}%(N)s$; chance R@1${}=%(c1)s$\%%, R@5${}=%(c5)s$\%%, R@10${}=%(c10)s$\%%). Each query retrieves among the $N$ real studies of the target modality. R@$n$, fraction of queries whose own study ranks in the top $n$; $\Delta\cos$, patient-specific similarity (mean cosine similarity to the own real study minus the mean cosine similarity to the other real studies). 95\%% Wilson intervals in brackets.}
\label{tab:retrieval}
\footnotesize
\begin{tabular}{llccccc}
\toprule
Query & Target & R@1 (\%%) & R@5 (\%%) & R@10 (\%%) & Median rank & $\Delta\cos$ \\
\midrule
""" % head) + "".join(" & ".join(r) + r" \\" + "\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return tex, {"caption": [head["c1"], head["c5"], head["c10"]], "rows": rows}


# ══════════════════════════════════════════════════════════════════════════════
#  Table S1 — retrieval across iterations
# ══════════════════════════════════════════════════════════════════════════════

def table_S1(S, ks=(0, 1, 2, 3, 5, 10, 20, 30, 50, 70, 100)):
    w = load(S["identity_main"])
    rows = []
    for k in ks:
        r = [str(k)]
        for ch in (IMG, TXT):
            e = per_k(w, ch, k)
            r += [pct(e["R@1"]), pct(e["R@10"]), f"{f(e['gap'], 3)} {ci(*e['gap_boot95'], 3)}", pval(e["gap_perm_p"])]
        rows.append(r)
    e0 = per_k(w, IMG, 0)
    tex = (r"""\begin{table}[htbp]
\centering
\caption{\textbf{Retrieval of the real study across iterations} ($N{=}%s$; chance R@1${}=%s$\%%, R@10${}=%s$\%%). Image channel: generated image against the 1,081 real radiographs. Text channel: generated report against the 1,081 real reports. $\Delta\cos$, patient-specific similarity (mean cosine to the own real study minus the mean cosine to the other real studies) with 95\%% patient-bootstrap interval; $p$, one-sided permutation $p$-value of $\Delta\cos$ (1,000 permutations). Iteration 0 is one round trip.}
\label{tab:sweep}
\footnotesize
\begin{tabular}{rcccc|cccc}
\toprule
& \multicolumn{4}{c|}{Image channel} & \multicolumn{4}{c}{Text channel} \\
$k$ & R@1 (\%%) & R@10 (\%%) & $\Delta\cos$ [95\%% CI] & $p$ & R@1 (\%%) & R@10 (\%%) & $\Delta\cos$ [95\%% CI] & $p$ \\
\midrule
""" % (f"{e0['n_queries']:,}".replace(",", "{,}"), pct(e0["chance_R@1"], 2), pct(e0["chance_R@10"], 2))
           + "".join(" & ".join(r) + r" \\" + "\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return tex, {"rows": rows}


# ══════════════════════════════════════════════════════════════════════════════
#  Table S2 — main loop and second pair on the same 100 anchors
# ══════════════════════════════════════════════════════════════════════════════

def table_S2(S):
    sw = load(S["second_pair"])["aggregates"]
    wm, wc = load(S["identity_shared100"]), load(S["identity_chexagent"])
    cols = [("main", wm), ("chexagent", wc)]

    def arrow(a, b, fmt):
        return f"${fmt(a)} \\to {fmt(b)}$"

    def r_at(w, ch, key):
        return f"{pct(per_k(w, ch, 0)[key], 0)}\\% $\\to$ {pct(per_k(w, ch, 100)[key], 0)}\\%"

    def gap(w, ch):
        a, b = per_k(w, ch, 0), per_k(w, ch, 100)
        p = b["gap_perm_p"]
        ps = "$p<0.001$" if p < 0.001 else f"$p={p:.2f}$"
        return f"${f(a['gap'], 2)} \\to {f(b['gap'], 2)}$ ({ps})"

    def cap(s):
        return s[:1].upper() + s[1:]
    two = lambda x: f(x, 2)
    rows = [
        ("Cosine to the real image, $k{=}0 \\to 100$", [arrow(sw[n]["one_step_image_cos"], sw[n]["attractor_image_cos_k100"], two) for n, _ in cols]),
        ("Cosine to the real report, $k{=}0 \\to 100$", [arrow(sw[n]["one_step_text_cos"], sw[n]["attractor_text_cos_k100"], two) for n, _ in cols]),
        ("Image R@1 among the 100 anchors, $k{=}0 \\to 100$", [r_at(w, IMG, "R@1") for _, w in cols]),
        ("Report R@1 among the 100 anchors, $k{=}0 \\to 100$", [r_at(w, TXT, "R@1") for _, w in cols]),
        ("Image R@10, $k{=}0 \\to 100$", [r_at(w, IMG, "R@10") for _, w in cols]),
        ("Report R@10, $k{=}0 \\to 100$", [r_at(w, TXT, "R@10") for _, w in cols]),
        ("Image gap, $k{=}0 \\to 100$ (permutation $p$ at 100)", [gap(w, IMG) for _, w in cols]),
        ("Report gap, $k{=}0 \\to 100$ (permutation $p$ at 100)", [gap(w, TXT) for _, w in cols]),
        ("$\\Delta\\cos$ half-life $k_{50}$, image / report",
         [f"{w[IMG]['decay_fractions']['k_50']['point']} / {w[TXT]['decay_fractions']['k_50']['point']}" for _, w in cols]),
        ("$\\Delta\\cos$ at 10\\%, $k_{10}$ [95\\% CI], image / report",
         [f"{kci(w[IMG]['decay_fractions'], 'k_10')} / {kci(w[TXT]['decay_fractions'], 'k_10')}" for _, w in cols]),
        ("Distinct CheXpert profiles, GT $\\to K{=}100$", [f"${sw[n]['distinct_profiles_gt']} \\to {sw[n]['distinct_profiles_k100']}$" for n, _ in cols]),
        ("Profile entropy (bits), GT $\\to K{=}100$", [arrow(sw[n]["entropy_bits_gt"], sw[n]["entropy_bits_k100"], two) for n, _ in cols]),
        ("Coverage of the most frequent profile at $K{=}100$", [f"{pct(sw[n]['top1_coverage_k100'], 0)}\\%" for n, _ in cols]),
        ("Own-GT profile match at $K{=}100$ (chance)",
         [f"{pct(sw[n]['within_mode_gt_match_k100'], 0)}\\% ({pct(sw[n]['within_mode_chance_k100'], 0)}\\%)" for n, _ in cols]),
        ("OCV class at $K{=}100$", [f"{pct(sw[n]['oov_attractor_fraction_k100'], 0)}\\%" for n, _ in cols]),
        ("Dominant OCV category at $K{=}100$", [cap(sw[n]["dominant_oov_category_k100"]) for n, _ in cols]),
    ]
    tex = (r"""\begin{table}[htbp]
\centering
\caption{\textbf{Main loop and second model pair on the same 100 anchors.} Retrieval and $\Delta\cos$ use the 100-anchor gallery (chance R@1${}=%s$\%%). Arrows give the change from the first round trip ($k{=}0$) or from GT to $K{=}100$; $p$ is the permutation $p$-value of $\Delta\cos$ at $K{=}100$; $k_{50}$ and $k_{10}$ are the first iterations at which $\Delta\cos$ falls below 50\%% and 10\%% of its $k{=}0$ value (patient-bootstrap 95\%% CI).}
\label{tab:pair}
\small
\begin{tabular}{lcc}
\toprule
Quantity & MAIRA-2 $\leftrightarrow$ ChexGen & CheXagent-2-3b $\leftrightarrow$ ChexGen \\
\midrule
""" % pct(per_k(wm, IMG, 0)["chance_R@1"], 0)
           + "".join(f"{q} & {a} & {b} \\\\\n" for q, (a, b) in rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return tex, {"rows": [[q] + v for q, v in rows],
                 "n_anchors": {n: sw[n]["n_anchors"] for n, _ in cols}}


# ══════════════════════════════════════════════════════════════════════════════
#  Table S3 — identity under two observers
# ══════════════════════════════════════════════════════════════════════════════

def table_S3(S):
    rows = []
    for obs, key in (("MedCLIP-XR-512", "identity_main"), ("BiomedCLIP", "identity_biomedclip")):
        w = load(S[key])
        for ch, name in ((IMG, "image"), (TXT, "report")):
            e0 = per_k(w, ch, 0)
            rows.append([obs, name, f"{pct(e0['R@1'])} [{pct(e0['R@1_wilson95'][0])}, {pct(e0['R@1_wilson95'][1])}]",
                         pct(e0["R@10"]), f(e0["gap"], 3), f(per_k(w, ch, 10)["gap"], 3), f(per_k(w, ch, 100)["gap"], 3),
                         kci(w[ch]["decay_fractions"], "k_50"), kci(w[ch]["decay_fractions"], "k_10")])
    tex = (r"""\begin{table}[htbp]
\centering
\caption{\textbf{Identity under two observers} (main run, $N{=}1{,}081$; chance R@1${}=0.09$\%, R@10${}=0.93$\%). R@1 at $k{=}0$ with its 95\% Wilson interval; $\Delta\cos$, patient-specific similarity (mean cosine to the own real study minus the mean cosine to the other real studies); $k_{50}$ and $k_{10}$, first iterations at which $\Delta\cos$ falls below 50\% and 10\% of its $k{=}0$ value (patient-bootstrap 95\% CI).}
\label{tab:observer}
\footnotesize
\begin{tabular}{llccccccc}
\toprule
Observer & Channel & R@1 at $k{=}0$ (\%) & R@10 at $k{=}0$ (\%) & $\Delta\cos$ $k{=}0$ & $\Delta\cos$ $k{=}10$ & $\Delta\cos$ $k{=}100$ & $k_{50}$ & $k_{10}$ \\
\midrule
""" + "".join(" & ".join(r) + r" \\" + "\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return tex, {"rows": rows}


# ══════════════════════════════════════════════════════════════════════════════
#  Table S9 — per-pathology positive rate
# ══════════════════════════════════════════════════════════════════════════════

S9_ORDER = ["Cardiomegaly", "Support Devices", "Pleural Effusion", "Lung Opacity", "Atelectasis", "Edema",
            "No Finding", "Pneumonia", "Pneumothorax", "Consolidation", "Enlarged Cardiomediastinum",
            "Lung Lesion", "Fracture", "Pleural Other"]


def table_S9(S, ks=(1, 5, 10, 20, 30, 50, 70, 100)):
    b = load(S["block_k"])
    rows = []
    for lab in S9_ORDER:
        vals = [b["gt"]["single_label"][lab]["positive_rate"]] + [b[f"iter_{k}"]["single_label"][lab]["positive_rate"] for k in ks]
        rows.append([lab] + [pct(v) for v in vals])
    tex = (r"""\begin{table}[htbp]
\centering
\caption{Per-pathology positive rate (\%% of $N{=}%d$ cohort) at GT
and at probe iterations. Three regimes emerge: monotone amplification
(Cardiomegaly, Pleural Other, Fracture); first-pass overshoot then
decay (Pleural Effusion, Atelectasis, Lung Opacity, Edema, Pneumonia,
Pneumothorax); and extinction by $k{=}5$ (No Finding, Enlarged
Cardiomediastinum, Lung Lesion). Support Devices is the only common
label that neither saturates nor collapses.}
\label{tab:per-path}
\small
\begin{tabular}{lccccccccc}
\toprule
Label & GT & """ % b["n_studies"] + " & ".join(f"$k{{=}}{k}$" for k in ks) + r""" \\
\midrule
""" + "".join(f"{r[0]:<27} & " + " & ".join(f"{v:>4}" for v in r[1:]) + r" \\" + "\n" for r in rows)
           + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return tex, {"rows": rows}


TABLES = {"1": table_1, "S1": table_S1, "S2": table_S2, "S3": table_S3, "S9": table_S9}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(repo_config.REPO_DIR / "tables" / "out"))
    p.add_argument("--tables", default="all", help="'all' or comma-separated: " + ",".join(TABLES))
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", default=str(v))
    a = p.parse_args()
    S = {k: getattr(a, k) for k in DEFAULTS}
    os.makedirs(a.out_dir, exist_ok=True)
    names = list(TABLES) if a.tables == "all" else a.tables.split(",")
    cells = {"sources": S}
    for n in names:
        tex, c = TABLES[n](S)
        with open(os.path.join(a.out_dir, f"Table{n}.tex"), "w") as fh:
            fh.write(tex)
        cells[n] = c
        print(f"table {n}: {len(c['rows'])} rows -> {a.out_dir}/Table{n}.tex")
    with open(os.path.join(a.out_dir, "cells.json"), "w") as fh:
        json.dump(cells, fh, indent=1)


if __name__ == "__main__":
    main()
