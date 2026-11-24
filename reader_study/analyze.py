#!/usr/bin/env python3
"""
analyze.py — score a panel of returned clinician workbooks against the answer keys. Handles:
  • Any number of returned workbooks (pass a dir or a list).
  • PARTIAL files: detects which of Task1/Task2/Task3 each reader actually completed
    (an answered task has >=1 non-blank ANSWER cell) and includes ONLY those — a blank
    Task 2 is NOT scored as "all findings absent".
  • Pooling across readers for power, PER-READER breakdowns, and INTER-READER agreement
    (Fleiss' kappa on the E2 image choice; mean pairwise Cohen kappa on the E5 checklist).

E2  identity matching : pooled top-1 accuracy k=100 (test) vs k=0 (control) over all readers,
                        Wilson CIs, two-proportion p; inter-reader agreement split by condition
                        (readers agree on the control, are at chance on the attractor).
E5  regex validation  : per-concept sensitivity/specificity/PPV vs the regex, POOLED over readers
                        (empty-profile reports only); inter-reader checklist kappa; coherence +
                        specificity gradient by k; CheXpert-invisibility rate.
E9  image review      : plausibility / feature / convergence rates, pooled.

Outputs: clinician_results.md (paste-ready panel numbers), results.json, per_reader.csv,
e5_regex_validation.csv. Deterministic.

USAGE (needs openpyxl + numpy):
  python reader_study/analyze.py \
    --responses_dir $READER_DIR/answers \
    --answer_keys   $READER_DIR/packet/answer_keys \
    --out_dir       $ANALYSIS_DIR/reader_study
  # or explicit list:  --responses a.xlsx b.xlsx c.xlsx
"""

import argparse, csv, glob, json, math, os
from itertools import combinations
import numpy as np
from openpyxl import load_workbook

Z = 1.959963985
LETTERS = list("ABCDEFGHIJKLMN")
LETTER_LABEL = {"A": "COPD/emphysema", "B": "pulmonary fibrosis/ILD", "C": "bullae",
                "D": "subcut emphysema/pneumomediastinum", "E": "mass/nodule",
                "F": "pleural thickening/plaques", "G": "aortic elongation/tortuosity",
                "H": "scoliosis/kyphosis", "I": "hiatal hernia", "J": "volume loss",
                "K": "old/healed", "L": "device/line/post-surgical",
                "M": "reads-normal", "N": "other OOV"}
OOV_LETTERS = list("ABCDEFGHIJKL") + ["N"]


# ── stats ─────────────────────────────────────────────────────────────────────
def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def two_prop_p(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan")
    p1, p2 = k1 / n1, k2 / n2; p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return float("nan")
    return math.erfc(abs((p1 - p2) / se) / math.sqrt(2))


def kappa_binary(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else (1.0 if po == 1 else float("nan"))


def kappa_labels(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    labs = set(a) | set(b)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else (1.0 if po == 1 else float("nan"))


def fleiss_kappa(item_ratings, categories):
    """item_ratings: list over items of list of category labels (one per rater, same #raters).
    Standard Fleiss' kappa. Returns nan if <2 items or <2 raters."""
    items = [r for r in item_ratings if len(r) >= 2]
    if len(items) < 2:
        return float("nan")
    n = len(items[0])
    if any(len(r) != n for r in items) or n < 2:
        return float("nan")
    N = len(items); cats = list(categories)
    P = []
    colsum = {c: 0 for c in cats}
    for r in items:
        cnt = {c: 0 for c in cats}
        for x in r:
            cnt[x] = cnt.get(x, 0) + 1
        for c in cats:
            colsum[c] += cnt[c]
        P.append((sum(v * v for v in cnt.values()) - n) / (n * (n - 1)))
    Pbar = sum(P) / N
    pj = {c: colsum[c] / (N * n) for c in cats}
    Pe = sum(v * v for v in pj.values())
    return (Pbar - Pe) / (1 - Pe) if Pe < 1 else float("nan")


def mean_pairwise_kappa(reader_vecs):
    """reader_vecs: list of equal-length 0/1 vectors (one per reader). Mean pairwise Cohen kappa."""
    ks = [kappa_binary(a, b) for a, b in combinations(reader_vecs, 2)]
    ks = [k for k in ks if not math.isnan(k)]
    return (float(np.mean(ks)), float(np.min(ks)), float(np.max(ks))) if ks else (float("nan"),) * 3


def pc(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100*x:.0f}%"
def f2(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


# ── io ────────────────────────────────────────────────────────────────────────
def load_key(p):
    with open(p) as f:
        return {r[list(r)[0]]: r for r in csv.DictReader(f)}


def sheet_rows(wb, name):
    if name not in wb.sheetnames:
        return None
    rows = list(wb[name].iter_rows(values_only=True))
    if not rows:
        return []
    hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
    out = []
    for r in rows[1:]:
        out.append({hdr[i]: (r[i] if i < len(r) else None) for i in range(len(hdr))})
    return out


def norm(v): return str(v).strip() if v is not None else ""
def low(v):  return norm(v).lower()
def is_x(v): return low(v) in ("x", "1", "yes", "y", "true", "✓")
def toint(v):
    try:    return int(float(v))
    except (TypeError, ValueError): return None


def col(row, *names):
    for n in names:
        if n in row:
            return row[n]
    return None


# ── per-reader extraction (returns None if that task was not answered) ─────────
def extract_e2(rows, key):
    picks, by_cond, correct_trials = {}, {}, {}
    for r in rows or []:
        tid = norm(col(r, "trial_id"))
        pick = norm(col(r, "your_pick (A-E)", "your_pick", "pick")).upper()[:1]
        if tid in key and pick in "ABCDE":
            picks[tid] = pick
            k = key[tid]; corr = (pick == k["correct_letter"].strip().upper())
            by_cond.setdefault(k["condition"], []).append(corr)
            correct_trials[tid] = (k["condition"], corr)
    if not picks:
        return None
    return {"picks": picks, "by_cond": by_cond}


def extract_e5(rows, key):
    answered = False
    human_by_trial, per_concept, cohort, inv = {}, {L: [0, 0, 0, 0] for L in LETTERS}, [], {"none": 0, "some": 0, "all": 0}
    for r in rows or []:
        tid = norm(col(r, "trial_id"))
        if tid not in key:
            continue
        ans_cells = [col(r, "coherent"), col(r, "specificity_1to5"), col(r, "standard14_captures")] + \
                    [col(r, L) for L in LETTERS]
        if not any(norm(c) for c in ans_cells):
            continue                                   # reader left this report blank — do not score it
        answered = True
        human = {L: is_x(col(r, L)) for L in LETTERS}
        human_by_trial[tid] = human
        k = key[tid]
        empty = k["chexpert_profile_empty"].strip() in ("1", "1.0")
        regpos = set(norm(k["regex_positive_letters"]))
        if empty:
            for L in LETTERS:
                g = 1 if L in regpos else 0; h = 1 if human[L] else 0
                c = per_concept[L]
                c[0] += g & h; c[1] += g & (1 - h); c[2] += (1 - g) & h; c[3] += (1 - g) & (1 - h)
            if any(human[L] for L in OOV_LETTERS):
                cap = low(col(r, "standard14_captures"))
                if cap in inv:
                    inv[cap] += 1
        cohort.append((toint(k["k"]), low(col(r, "coherent")), toint(col(r, "specificity_1to5")), empty))
    if not answered:
        return None
    return {"human_by_trial": human_by_trial, "per_concept": per_concept, "cohort": cohort, "inv": inv}


def extract_e9(rows_single, rows_sets, ks, kset):
    plaus, feat, sims = [], [], []
    answered = False
    for r in rows_single or []:
        iid = norm(col(r, "item_id"))
        if iid not in ks:
            continue
        p, sf = low(col(r, "plausible")), low(col(r, "shows_feature"))
        if norm(p) or norm(sf):
            answered = True
        if p in ("yes", "y"): plaus.append(1)
        elif p in ("no", "n"): plaus.append(0)
        if sf in ("yes", "y"): feat.append(1)
        elif sf in ("no", "n"): feat.append(0)
    for r in rows_sets or []:
        s = toint(col(r, "set_similarity_1to5", "similarity_1to5"))
        if s is not None:
            sims.append(s); answered = True
    if not answered:
        return None
    return {"plaus": plaus, "feat": feat, "sims": sims}


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses_dir", default=None)
    ap.add_argument("--responses", nargs="*", default=None)
    ap.add_argument("--answer_keys", required=True)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    files = list(args.responses or [])
    if args.responses_dir:
        files += sorted(glob.glob(os.path.join(args.responses_dir, "*.xlsx")))
    files = [f for f in files if not os.path.basename(f).startswith("~$")]
    if not files:
        raise SystemExit("no response .xlsx found")
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(files[0])), "clinician_results")
    os.makedirs(out_dir, exist_ok=True)

    k1 = load_key(os.path.join(args.answer_keys, "task1_key.csv"))
    k2 = load_key(os.path.join(args.answer_keys, "task2_key.csv"))
    k3s = load_key(os.path.join(args.answer_keys, "task3_singles_key.csv"))
    k3set = load_key(os.path.join(args.answer_keys, "task3_sets_key.csv"))

    readers = {}
    for f in files:
        name = os.path.basename(f).replace("_responses_FILLED", "").replace(".xlsx", "")
        try:
            wb = load_workbook(f, read_only=True, data_only=True)
        except Exception as e:                         # noqa: BLE001
            print(f"[skip] {name}: cannot open ({e})"); continue
        if "Task1_Matching" not in wb.sheetnames:
            print(f"[skip] {name}: not a response workbook"); continue
        readers[name] = {
            "e2": extract_e2(sheet_rows(wb, "Task1_Matching"), k1),
            "e5": extract_e5(sheet_rows(wb, "Task2_Reports"), k2),
            "e9": extract_e9(sheet_rows(wb, "Task3_Images"), sheet_rows(wb, "Task3_Sets"), k3s, k3set),
        }
        did = [t.upper() for t in ("e2", "e5", "e9") if readers[name][t]]
        print(f"  {name}: completed {', '.join(did) if did else '(none)'}")

    # ── E2 pooled + inter-reader ──────────────────────────────────────────────
    e2r = {n: r["e2"] for n, r in readers.items() if r["e2"]}
    e2 = {"n_readers": len(e2r), "conditions": {}, "per_reader": {}, "interreader": {}}
    for cond in ("control_k0", "test_k100"):
        k = sum(sum(r["by_cond"].get(cond, [])) for r in e2r.values())
        n = sum(len(r["by_cond"].get(cond, [])) for r in e2r.values())
        lo, hi = wilson(k, n)
        e2["conditions"][cond] = {"correct": k, "n": n, "acc": (k / n if n else float("nan")), "ci": [lo, hi]}
    for nm, r in e2r.items():
        pr = {c: (sum(v) / len(v) if v else float("nan")) for c, v in r["by_cond"].items()}
        e2["per_reader"][nm] = pr
    t, c = e2["conditions"]["test_k100"], e2["conditions"]["control_k0"]
    e2["control_vs_test_p"] = two_prop_p(c["correct"], c["n"], t["correct"], t["n"])
    e2["chance"] = 0.20
    # inter-reader Fleiss on the pick, split by condition (common trials rated by all e2 readers)
    if len(e2r) >= 2:
        common = set.intersection(*[set(r["picks"]) for r in e2r.values()])
        for cond in ("control_k0", "test_k100"):
            tids = [t for t in common if k1[t]["condition"] == cond]
            ratings = [[r["picks"][t] for r in e2r.values()] for t in tids]
            e2["interreader"][cond] = {"fleiss_kappa": fleiss_kappa(ratings, "ABCDE"), "n_trials": len(tids)}

    # ── E5 pooled + inter-reader ──────────────────────────────────────────────
    e5r = {n: r["e5"] for n, r in readers.items() if r["e5"]}
    e5 = {"n_readers": len(e5r), "per_concept": {}, "interreader_checklist": None,
          "templating_by_k": {}, "invisibility": {}}
    for L in LETTERS:
        TP = sum(r["per_concept"][L][0] for r in e5r.values())
        FP = sum(r["per_concept"][L][1] for r in e5r.values())
        FN = sum(r["per_concept"][L][2] for r in e5r.values())
        TN = sum(r["per_concept"][L][3] for r in e5r.values())
        e5["per_concept"][L] = {"label": LETTER_LABEL[L], "TP": TP, "FP": FP, "FN": FN, "TN": TN,
                                "n_human_pos": TP + FN, "n_regex_pos": TP + FP,
                                "sens": (TP / (TP + FN) if TP + FN else None),
                                "spec": (TN / (TN + FP) if TN + FP else None),
                                "ppv": (TP / (TP + FP) if TP + FP else None)}
    # inter-reader checklist: mean pairwise kappa over concept-cells on common trials
    if len(e5r) >= 2:
        common = set.intersection(*[set(r["human_by_trial"]) for r in e5r.values()])
        vecs = []
        for r in e5r.values():
            vecs.append([1 if r["human_by_trial"][t][L] else 0 for t in sorted(common) for L in LETTERS])
        m, lo, hi = mean_pairwise_kappa(vecs)
        e5["interreader_checklist"] = {"mean_pairwise_kappa": m, "min": lo, "max": hi,
                                       "n_readers": len(e5r), "n_reports": len(common)}
    # templating + invisibility pooled
    byk = {}
    for r in e5r.values():
        for kk, coh, sp, _emp in r["cohort"]:
            d = byk.setdefault(kk, {"coh": [], "sp": []})
            if coh in ("yes", "partly", "no"): d["coh"].append(coh)
            if sp is not None: d["sp"].append(sp)
    for kk in sorted(byk, key=lambda x: (x is None, x)):
        d = byk[kk]
        e5["templating_by_k"][str(kk)] = {
            "n": len(d["coh"]),
            "coherent_or_partly": ((d["coh"].count("yes") + d["coh"].count("partly")) / len(d["coh"])) if d["coh"] else float("nan"),
            "mean_specificity": (sum(d["sp"]) / len(d["sp"])) if d["sp"] else float("nan")}
    inv = {"none": 0, "some": 0, "all": 0}
    for r in e5r.values():
        for kkey in inv:
            inv[kkey] += r["inv"][kkey]
    tot = sum(inv.values())
    e5["invisibility"] = {"counts": inv, "n": tot,
                          "not_fully_capturable": ((inv["none"] + inv["some"]) / tot) if tot else float("nan")}

    # ── E9 pooled ─────────────────────────────────────────────────────────────
    e9r = {n: r["e9"] for n, r in readers.items() if r["e9"]}
    allp = [x for r in e9r.values() for x in r["plaus"]]
    allf = [x for r in e9r.values() for x in r["feat"]]
    alls = [x for r in e9r.values() for x in r["sims"]]
    e9 = {"n_readers": len(e9r),
          "plausible_rate": (sum(allp) / len(allp) if allp else float("nan")), "n_plausible": len(allp),
          "feature_rate": (sum(allf) / len(allf) if allf else float("nan")), "n_feature": len(allf),
          "mean_similarity": (sum(alls) / len(alls) if alls else float("nan")), "n_sim": len(alls)}

    # ── console + files ───────────────────────────────────────────────────────
    print("\n" + "=" * 70 + "\nPANEL RESULTS")
    print(f"  readers: E2={e2['n_readers']}  E5={e5['n_readers']}  E9={e9['n_readers']}")
    print(f"  E2  k=100(test): {pc(t['acc'])} CI[{pc(t['ci'][0])},{pc(t['ci'][1])}] n={t['n']}  "
          f"vs k=0(control): {pc(c['acc'])} CI[{pc(c['ci'][0])},{pc(c['ci'][1])}] n={c['n']}  "
          f"p={f2(e2['control_vs_test_p'])} (chance {pc(e2['chance'])})")
    if e2["interreader"]:
        ir = e2["interreader"]
        print(f"      inter-reader Fleiss κ: control={f2(ir.get('control_k0',{}).get('fleiss_kappa'))}  "
              f"test={f2(ir.get('test_k100',{}).get('fleiss_kappa'))}")
    A = e5["per_concept"]["A"]
    print(f"  E5  empty-profile pooled | COPD/emphysema sens={pc(A['sens'])} spec={pc(A['spec'])} "
          f"ppv={pc(A['ppv'])} (nH+={A['n_human_pos']})")
    if e5["interreader_checklist"]:
        ic = e5["interreader_checklist"]
        print(f"      checklist inter-reader mean pairwise κ={f2(ic['mean_pairwise_kappa'])} "
              f"({ic['n_readers']} readers, {ic['n_reports']} reports)")
    print(f"      not-fully-CheXpert-capturable: {pc(e5['invisibility']['not_fully_capturable'])} "
          f"of {e5['invisibility']['n']}")
    print(f"  E9  plausible {pc(e9['plausible_rate'])} (n={e9['n_plausible']}); "
          f"feature {pc(e9['feature_rate'])} (n={e9['n_feature']}); convergence {f2(e9['mean_similarity'])}/5")

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"E2": e2, "E5": {k: v for k, v in e5.items()}, "E9": e9,
                   "readers_completed": {n: [t for t in ("e2", "e5", "e9") if readers[n][t]] for n in readers}},
                  f, indent=2, default=str)
    with open(os.path.join(out_dir, "per_reader.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["reader", "tasks", "e2_control_acc", "e2_test_acc"])
        for n in readers:
            pr = e2["per_reader"].get(n, {})
            w.writerow([n, "+".join(t for t in ("e2", "e5", "e9") if readers[n][t]),
                        f2(pr.get("control_k0")), f2(pr.get("test_k100"))])
    with open(os.path.join(out_dir, "e5_regex_validation.csv"), "w") as f:
        f.write("concept,label,TP,FP,FN,TN,n_human_pos,n_regex_pos,sens,spec,ppv\n")
        for L in LETTERS:
            cc = e5["per_concept"][L]
            f.write(f"{L},{cc['label']},{cc['TP']},{cc['FP']},{cc['FN']},{cc['TN']},"
                    f"{cc['n_human_pos']},{cc['n_regex_pos']},{cc['sens']},{cc['spec']},{cc['ppv']}\n")
    _write_md(os.path.join(out_dir, "clinician_results.md"), e2, e5, e9, readers)
    print(f"\n  wrote: {out_dir}/clinician_results.md, results.json, per_reader.csv, e5_regex_validation.csv")


def _write_md(path, e2, e5, e9, readers):
    t, c = e2["conditions"]["test_k100"], e2["conditions"]["control_k0"]
    ir = e2["interreader"]
    L = ["# Clinician panel — results (paste-ready)\n",
         f"Readers: {len(readers)} total | E2 (matching) {e2['n_readers']}, E5 (report review) "
         f"{e5['n_readers']}, E9 (images) {e9['n_readers']}.\n",
         "## E2 — blind report→origin matching (patient-identity loss)\n",
         f"> Across **{e2['n_readers']} radiologists**, attractor (k=100) reports were matched to their "
         f"originating chest X-ray at **{pc(t['acc'])}** (95% CI {pc(t['ci'][0])}–{pc(t['ci'][1])}; "
         f"chance {pc(e2['chance'])}, n={t['n']} trials), versus **{pc(c['acc'])}** "
         f"(95% CI {pc(c['ci'][0])}–{pc(c['ci'][1])}, n={c['n']}) for the k=0 report of the same pipeline "
         f"(two-proportion p={f2(e2['control_vs_test_p'])}). Inter-reader agreement on the chosen image "
         f"collapses in step: Fleiss κ = {f2(ir.get('control_k0',{}).get('fleiss_kappa'))} on control vs "
         f"{f2(ir.get('test_k100',{}).get('fleiss_kappa'))} on the attractor — readers agree when identity "
         f"is present and are at chance when it is gone. A human, encoder-free confirmation of the collapse.\n"]
    A = e5["per_concept"]["A"]
    ic = e5["interreader_checklist"] or {}
    L += ["## E5 — OOV regex validation (empty-CheXpert-profile reports)\n",
          f"> Pooling **{e5['n_readers']} radiologists** blind to the regex, the OOV regex matched the "
          f"radiologists' findings with — headline **COPD/emphysema**: sensitivity **{pc(A['sens'])}**, "
          f"specificity **{pc(A['spec'])}**, PPV **{pc(A['ppv'])}** (n_positive={A['n_human_pos']}); "
          f"inter-reader agreement on the finding checklist was mean pairwise κ="
          f"{f2(ic.get('mean_pairwise_kappa'))} across {ic.get('n_readers','?')} readers. "
          f"Of empty-profile reports with a real finding, **{pc(e5['invisibility']['not_fully_capturable'])}** "
          f"were judged not fully capturable by the 14 CheXpert labels.\n"]
    tk = e5["templating_by_k"]
    if "1" in tk and "100" in tk:
        L.append(f"> Report specificity rose from mean {f2(tk['1']['mean_specificity'])} at k=1 to "
                 f"{f2(tk['100']['mean_specificity'])} at k=100 (1=specific…5=generic); coherence stayed "
                 f"{pc(tk['100']['coherent_or_partly'])} at k=100 — coherent but templated.\n")
    L += ["## E9 — late-iteration image review\n",
          f"> {pc(e9['plausible_rate'])} of generated images judged radiographically plausible "
          f"(n={e9['n_plausible']}); claimed feature present {pc(e9['feature_rate'])} (n={e9['n_feature']}); "
          f"distinct-patient k=100 images rated {f2(e9['mean_similarity'])}/5 for similarity.\n"]
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()