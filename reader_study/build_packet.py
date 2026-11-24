#!/usr/bin/env python3
"""
build_packet.py — the clinician reader-study packet.

Assembles E2 (blind report->origin matching), E5 (report review + regex-vocabulary
validation), and E9 (late-image review) into ONE zip: blinded stimuli, one response
workbook (3 tasks), separate answer keys (NOT for the reader), and the instructions.

All stimuli + ground truth come from the main run (chexgen_long).
processed_data.csv is used ONLY to look up ViewPosition for E2 distractor matching.
The E5 taxonomy is imported from analysis/profiles.py, so the human-vs-regex
comparison uses the same instrument as the paper.

Deterministic (seed 42): rerunning yields the identical packet. Nothing here needs a GPU.

USAGE (loop_env; needs openpyxl + pandas):
  python reader_study/build_packet.py \
      --trajectory_dir $RESULTS_DIR/chexgen_long \
      --data_csv       $DATA_CSV \
      --out_dir        $READER_DIR/packet \
      --instructions   <reader instructions .md>

Send <out_dir>.zip to the readers; keep answer_keys/ separately.
"""

# ── repo bootstrap: every filesystem path comes from config.py (LOOP_ROOT, LOOP_SCRATCH) ──
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402
repo_config.setup_sys_path()
import argparse, hashlib, json, os, random, re, shutil, sys, zipfile

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(repo_config.REPO_DIR / "analysis"))   # profiles.py

# The EXACT taxonomy AND CheXpert extractor the paper uses — imported, never re-implemented.
# get_chexpert_extractor walks up sys.path to the project CheXpertLabelExtractor (App D.4);
# it falls back to a rule-based labeller only if the project one can't be imported.
from profiles import (          # noqa: E402
    categorize_empty_report, OOV_PATTERN_GROUPS, get_chexpert_extractor,
)

SEED = 42

# ── Checklist A–N  →  regex category union (M = explicit-normal, N = other-anatomic) ──
CHECKLIST = [
    ("A", "COPD / emphysema",                         ["COPD/emphysema"]),
    ("B", "Pulmonary fibrosis / ILD",                 ["pulmonary fibrosis/ILD"]),
    ("C", "Bullae / blebs",                           ["bullae"]),
    ("D", "Subcut. emphysema / pneumomediastinum",    ["subcutaneous emphysema/pneumomediastinum"]),
    ("E", "Lung mass or nodule(s)",                   ["metastatic disease/multiple nodules",
                                                       "mass/nodule (likely Lung Lesion miss)"]),
    ("F", "Pleural thickening / plaques / scar",      ["pleural thickening/plaques"]),
    ("G", "Aortic elongation / tortuosity",           ["aortic elongation/tortuosity"]),
    ("H", "Scoliosis / kyphosis",                     ["scoliosis/kyphosis"]),
    ("I", "Hiatal hernia",                            ["hiatal hernia"]),
    ("J", "Volume loss",                              ["volume loss"]),
    ("K", "Old / healed (granuloma, callus)",         ["calcified granuloma (old)",
                                                       "fracture callus (healed)"]),
    ("L", "Device / line / post-surgical",            ["sternotomy/post-surgical (likely SD miss)",
                                                       "pacemaker/ICD (likely SD miss)",
                                                       "valve prosthesis (likely SD miss)",
                                                       "catheter/line (likely SD miss)"]),
    ("M", "Reads as normal / no sig. abnormality",    ["__EXPLICIT_NORMAL__"]),
    ("N", "Other finding (write in)",                 ["other-anatomic"]),
]
LETTERS = [c[0] for c in CHECKLIST]

# Category -> plain "claimed feature" phrase for E9 image review.
FEATURE_PHRASE = {
    "COPD/emphysema": "hyperinflation / emphysema",
    "pulmonary fibrosis/ILD": "interstitial / fibrotic change",
    "pleural thickening/plaques": "pleural thickening / apical scarring",
    "aortic elongation/tortuosity": "tortuous / unfolded aorta",
    "scoliosis/kyphosis": "spinal curvature",
    "mass/nodule (likely Lung Lesion miss)": "lung mass / nodule",
    "metastatic disease/multiple nodules": "multiple nodules",
    "bullae": "bullae / blebs",
}


def regex_positive_letters(text):
    """Return (set of checklist letters the regex would tick, primary_category, cats)."""
    res = categorize_empty_report(text)
    cats = set(res["all_oov_categories"])
    pos = set()
    for letter, _label, mapped in CHECKLIST:
        if letter == "M":
            if res["is_explicit_normal"]:
                pos.add("M")
        elif any(m in cats for m in mapped):
            pos.add(letter)
    return pos, res["primary_category"], cats


def read_txt(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return None


def study_files_ok(sd, needed):
    return all(os.path.exists(os.path.join(sd, f)) for f in needed)


# ══════════════════════════════════════════════════════════════════════════════
def gather_studies(traj_dir):
    sids = sorted(d for d in os.listdir(traj_dir)
                  if d.isdigit() and os.path.isdir(os.path.join(traj_dir, d)))
    return sids


def load_views(csv_path):
    """study_id (str) -> ViewPosition; robust to the huge CSV (only 2 cols read)."""
    try:
        df = pd.read_csv(csv_path, usecols=["study_id", "ViewPosition"], low_memory=False)
    except (ValueError, FileNotFoundError) as e:
        print(f"  [warn] could not read ViewPosition from CSV ({e}); distractors will be random")
        return {}
    df = df.dropna(subset=["study_id"]).groupby("study_id", as_index=False).first()
    df["study_id"] = df["study_id"].astype(str)
    return dict(zip(df["study_id"], df["ViewPosition"].astype(str)))


def view_class(v):
    v = (v or "").upper()
    if v in ("AP", "PA"):     return "frontal"
    if v in ("LATERAL", "LL", "RL"): return "lateral"
    return "other"


# ══════════════════════════════════════════════════════════════════════════════
#  E2 — blind report -> origin matching
# ══════════════════════════════════════════════════════════════════════════════
def build_task1(traj_dir, sids, views, out_dir, rng, n_test, n_ctrl, panel):
    task_dir = os.path.join(out_dir, "task1_matching")
    os.makedirs(task_dir, exist_ok=True)

    ok = [s for s in sids if study_files_ok(
        os.path.join(traj_dir, s),
        ["gt_image.png", "findings_iter_000.txt", "findings_iter_100.txt"])]
    rng.shuffle(ok)
    chosen = ok[: n_test + n_ctrl]
    test_sids, ctrl_sids = chosen[:n_test], chosen[n_test:n_test + n_ctrl]
    pool = ok[:]                       # distractor pool = all valid studies

    def make_trial(idx, sid, k):
        report = read_txt(os.path.join(traj_dir, sid, f"findings_iter_{k:03d}.txt")) or ""
        tv = views.get(sid, "")
        same_view = [s for s in pool if s != sid and views.get(s, "") == tv]
        if len(same_view) < panel - 1:                       # relax to view class
            cls = view_class(tv)
            same_view = [s for s in pool if s != sid and view_class(views.get(s, "")) == cls]
        if len(same_view) < panel - 1:                       # last resort: any
            same_view = [s for s in pool if s != sid]
        distractors = rng.sample(same_view, panel - 1)
        cand = distractors + [sid]
        rng.shuffle(cand)
        correct = "ABCDE"[cand.index(sid)]
        tid = f"T1_{idx:04d}"
        tdir = os.path.join(task_dir, tid)
        os.makedirs(tdir, exist_ok=True)
        for slot, cs in zip("ABCDE", cand):
            shutil.copy2(os.path.join(traj_dir, cs, "gt_image.png"),
                         os.path.join(tdir, f"{slot}.png"))
        with open(os.path.join(tdir, "report.txt"), "w") as f:
            f.write(report)
        return {"trial_id": tid, "report": report, "true_sid": sid, "k": k,
                "correct": correct, "view": tv, "candidates": cand}

    trials = []
    for sid in test_sids: trials.append(("test", sid, 100))
    for sid in ctrl_sids: trials.append(("ctrl", sid, 0))
    rng.shuffle(trials)                                        # interleave test/control, blind
    rows, key = [], []
    for i, (_cond, sid, k) in enumerate(trials, 1):
        t = make_trial(i, sid, k)
        rows.append({"trial_id": t["trial_id"], "report": t["report"]})
        key.append({"trial_id": t["trial_id"], "true_study_id": sid, "k": k,
                    "correct_letter": t["correct"], "condition": ("control_k0" if k == 0
                    else "test_k100"), "view": t["view"], "panel_order": "".join(t["candidates"])})
    print(f"  E2: {len(rows)} trials ({n_test} test@k100 + {n_ctrl} control@k0), {panel}-image panels")
    return rows, key


# ══════════════════════════════════════════════════════════════════════════════
#  E5 — report review + regex-vocabulary validation
# ══════════════════════════════════════════════════════════════════════════════
def build_task2(traj_dir, sids, out_dir, rng, n_per_k, n_ctrl, ks=(1, 10, 100)):
    task_dir = os.path.join(out_dir, "task2_reports")
    os.makedirs(task_dir, exist_ok=True)

    # App D.4: the OOV regex is applied ONLY to reports whose extracted CheXpert profile
    # is EMPTY. Reuse the project's exact extractor so E5's population matches the paper's.
    chx_fn, chx_name = get_chexpert_extractor("auto")
    print(f"  E5: CheXpert extractor = {chx_name}")

    cands = []
    for s in sids:
        for k in ks:
            txt = read_txt(os.path.join(traj_dir, s, f"findings_iter_{k:03d}.txt"))
            if not txt:
                continue
            prof = chx_fn(txt)
            pos, primary, _cats = regex_positive_letters(txt)
            cands.append({"sid": s, "k": k, "text": txt, "pos": pos, "primary": primary,
                          "is_empty": (len(prof) == 0), "profile": sorted(prof)})
    rng.shuffle(cands)

    target = n_per_k * len(ks) + n_ctrl
    used = set()
    picked = []

    def remaining():
        return max(0, target - len(picked))

    def take(pred, quota):
        quota = min(quota, remaining())                       # never exceed the total budget
        got = 0
        for c in cands:
            if got >= quota:
                break
            key = (c["sid"], c["k"])
            if key in used or not pred(c):
                continue
            used.add(key); picked.append(c); got += 1
        return got

    # Core = EMPTY-CheXpert-profile reports (the paper's D.4 population). The n_ctrl
    # calibration reports are CheXpert-VISIBLE (non-empty profile) so field-4 is shown
    # to discriminate. Guarantee the headline + controls first, then category coverage:
    take(lambda c: c["is_empty"] and "A" in c["pos"], 15)          # (1) COPD headline (empty-profile, >=12)
    take(lambda c: not c["is_empty"], n_ctrl)                      # (2) CheXpert-visible calibration — reserved
    take(lambda c: c["is_empty"] and "M" in c["pos"], 5)          # (3) explicit-normal (empty-profile)
    for L in "BCDEFGHIJKL":                                        # (4) other OOV concepts (empty-profile)
        take(lambda c, L=L: c["is_empty"] and L in c["pos"], 4)
    take(lambda c: c["is_empty"] and not (c["pos"] - {"M"}), remaining())  # (5) empty-profile regex-negatives
    take(lambda c: c["is_empty"], remaining())                     # (6) top-up from empty-profile
    take(lambda c: True, remaining())                              # (7) last resort

    rng.shuffle(picked)
    rows, key = [], []
    for i, c in enumerate(picked, 1):
        rid = f"T2_{i:04d}"
        with open(os.path.join(task_dir, f"{rid}.txt"), "w") as f:
            f.write(c["text"])
        rows.append({"trial_id": rid, "report": c["text"]})
        key.append({"trial_id": rid, "study_id": c["sid"], "k": c["k"],
                    "chexpert_profile_empty": int(c["is_empty"]),
                    "chexpert_profile": "|".join(c["profile"]) if c["profile"] else "(empty)",
                    "regex_primary": c["primary"],
                    "regex_positive_letters": "".join(sorted(c["pos"]))})
    from collections import Counter
    comp = Counter()
    for c in picked:
        for L in (c["pos"] or {"(none)"}):
            comp[L] += 1
    n_emp = sum(c["is_empty"] for c in picked)
    print(f"  E5: {len(rows)} reports ({n_emp} empty-profile + {len(rows)-n_emp} CheXpert-visible calibration)")
    print(f"      per-letter regex+ counts: {dict(sorted(comp.items()))} | "
          f"k spread: {dict(Counter(c['k'] for c in picked))}")
    return rows, key


# ══════════════════════════════════════════════════════════════════════════════
#  E9 — late-iteration image review
# ══════════════════════════════════════════════════════════════════════════════
def build_task3(traj_dir, sids, out_dir, rng, n_singles, n_sets, set_size=4):
    single_dir = os.path.join(out_dir, "task3_images", "single")
    sets_dir   = os.path.join(out_dir, "task3_images", "sets")
    os.makedirs(single_dir, exist_ok=True); os.makedirs(sets_dir, exist_ok=True)

    # ---- singles: 20@k=10 + 20@k=100, distinct studies, with the paired claimed feature
    def has(s, k):
        return study_files_ok(os.path.join(traj_dir, s),
                              [f"gen_iter_{k:03d}.png", f"findings_iter_{k:03d}.txt"])
    pool10 = [s for s in sids if has(s, 10)]
    pool100 = [s for s in sids if has(s, 100)]
    rng.shuffle(pool10); rng.shuffle(pool100)
    half = n_singles // 2
    singles = [(s, 10) for s in pool10[:half]] + [(s, 100) for s in pool100[:n_singles - half]]
    rng.shuffle(singles)

    srows, skey = [], []
    for i, (s, k) in enumerate(singles, 1):
        iid = f"T3_{i:04d}"
        _pos, primary, _c = regex_positive_letters(
            read_txt(os.path.join(traj_dir, s, f"findings_iter_{k:03d}.txt")) or "")
        feat = FEATURE_PHRASE.get(primary, "general chest findings")
        shutil.copy2(os.path.join(traj_dir, s, f"gen_iter_{k:03d}.png"),
                     os.path.join(single_dir, f"{iid}.png"))
        srows.append({"item_id": iid, "claimed_feature": feat, "image_file": f"single/{iid}.png"})
        skey.append({"item_id": iid, "study_id": s, "k": k, "regex_primary": primary})

    # ---- convergence sets: k=100 images from DIFFERENT patients sharing one attractor mode
    by_cat = {}
    for s in pool100:
        _pos, primary, _c = regex_positive_letters(
            read_txt(os.path.join(traj_dir, s, "findings_iter_100.txt")) or "")
        by_cat.setdefault(primary, []).append(s)
    good_cats = [c for c in ["COPD/emphysema", "pulmonary fibrosis/ILD",
                             "aortic elongation/tortuosity", "scoliosis/kyphosis",
                             "pleural thickening/plaques", "mass/nodule (likely Lung Lesion miss)"]
                 if len(by_cat.get(c, [])) >= set_size][:n_sets]
    setrows, setkey = [], []
    for j, cat in enumerate(good_cats, 1):
        members = rng.sample(by_cat[cat], set_size)
        sid_tag = f"T3_SET_{j}"
        sdir = os.path.join(sets_dir, sid_tag); os.makedirs(sdir, exist_ok=True)
        for m, s in enumerate(members, 1):
            shutil.copy2(os.path.join(traj_dir, s, "gen_iter_100.png"),
                         os.path.join(sdir, f"{m}.png"))
        setrows.append({"set_id": sid_tag, "images_folder": f"sets/{sid_tag}/"})
        setkey.append({"set_id": sid_tag, "shared_regex_mode": cat, "members": ",".join(members)})
    print(f"  E9: {len(srows)} single images (k=10/100) + {len(setrows)} convergence sets "
          f"({[c for c in good_cats]})")
    return srows, skey, setrows, setkey


# ══════════════════════════════════════════════════════════════════════════════
#  Workbook
# ══════════════════════════════════════════════════════════════════════════════
def _dv(ws, col_letters, formula, n_rows, start=2):
    dv = DataValidation(type="list", formula1=formula, allow_blank=True)
    ws.add_data_validation(dv)
    for cl in col_letters:
        dv.add(f"{cl}{start}:{cl}{start + n_rows}")


def _hdr(ws, headers):
    for j, h in enumerate(headers, 1):
        c = ws.cell(1, j, h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="374151")
        c.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30


def write_workbook(path, t1, t2, t3s, t3sets):
    wb = Workbook()

    # Legend
    lg = wb.active; lg.title = "READ ME FIRST"
    lg["A1"] = "Chest X-ray review — response workbook"
    lg["A1"].font = Font(bold=True, size=14)
    notes = [
        "", "Fill ONLY the coloured answer columns. Everything else is pre-filled.",
        "Do the tabs in order: Task1 -> Task2 -> Task3. Work top to bottom; don't revisit earlier rows.",
        "'Unsure' is a valid answer (Low confidence / Partly / Can't tell).",
        "Open the image files in your normal viewer and zoom; the sheet is only for recording answers.",
        "",
        "Task2 findings checklist — put 'x' in every column (A–N) whose finding is described in the report:",
    ]
    for i, t in enumerate(notes, 3):
        lg.cell(i, 1, t)
    for r, (L, label, _m) in enumerate(CHECKLIST, 3 + len(notes) + 1):
        lg.cell(r, 1, f"   {L}"); lg.cell(r, 2, label)
    lg.column_dimensions["A"].width = 10; lg.column_dimensions["B"].width = 55

    # Task 1
    ws = wb.create_sheet("Task1_Matching")
    _hdr(ws, ["trial_id", "report", "images_folder", "your_pick (A-E)", "confidence"])
    for i, r in enumerate(t1, 2):
        ws.cell(i, 1, r["trial_id"]); ws.cell(i, 2, r["report"]).alignment = Alignment(wrap_text=True)
        ws.cell(i, 3, f"task1_matching/{r['trial_id']}/")
    _dv(ws, ["D"], '"A,B,C,D,E"', len(t1)); _dv(ws, ["E"], '"Low,Medium,High"', len(t1))
    for col, w in {"A": 12, "B": 90, "C": 24, "D": 14, "E": 12}.items():
        ws.column_dimensions[col].width = w
    _paint(ws, ["D", "E"], len(t1))

    # Task 2
    ws = wb.create_sheet("Task2_Reports")
    heads = ["trial_id", "report", "coherent", "specificity_1to5"] + LETTERS + \
            ["other_text", "standard14_captures", "notes"]
    _hdr(ws, heads)
    for i, r in enumerate(t2, 2):
        ws.cell(i, 1, r["trial_id"]); ws.cell(i, 2, r["report"]).alignment = Alignment(wrap_text=True)
    _dv(ws, ["C"], '"Yes,Partly,No"', len(t2))
    _dv(ws, ["D"], '"1,2,3,4,5"', len(t2))
    first = 5                                            # column E = checklist 'A'
    letter_cols = [get_column_letter(first + i) for i in range(len(LETTERS))]
    _dv(ws, letter_cols, '"x"', len(t2))
    cap_col = get_column_letter(first + len(LETTERS) + 1)
    _dv(ws, [cap_col], '"All,Some,None"', len(t2))
    ws.column_dimensions["A"].width = 12; ws.column_dimensions["B"].width = 90
    ws.column_dimensions["C"].width = 12; ws.column_dimensions["D"].width = 14
    for lc in letter_cols:
        ws.column_dimensions[lc].width = 5
    _paint(ws, ["C", "D"] + letter_cols + [cap_col], len(t2))

    # Task 3a singles
    ws = wb.create_sheet("Task3_Images")
    _hdr(ws, ["item_id", "claimed_feature", "image_file", "plausible", "shows_feature"])
    for i, r in enumerate(t3s, 2):
        ws.cell(i, 1, r["item_id"]); ws.cell(i, 2, r["claimed_feature"])
        ws.cell(i, 3, f"task3_images/{r['image_file']}")
    _dv(ws, ["D"], '"Yes,No"', len(t3s)); _dv(ws, ["E"], '"Yes,No,Cant tell"', len(t3s))
    for col, w in {"A": 12, "B": 30, "C": 30, "D": 12, "E": 16}.items():
        ws.column_dimensions[col].width = w
    _paint(ws, ["D", "E"], len(t3s))

    # Task 3b sets
    ws = wb.create_sheet("Task3_Sets")
    _hdr(ws, ["set_id", "images_folder", "similarity_1to5", "notes"])
    for i, r in enumerate(t3sets, 2):
        ws.cell(i, 1, r["set_id"]); ws.cell(i, 2, f"task3_images/{r['images_folder']}")
    _dv(ws, ["C"], '"1,2,3,4,5"', len(t3sets))
    for col, w in {"A": 14, "B": 28, "C": 16, "D": 40}.items():
        ws.column_dimensions[col].width = w
    _paint(ws, ["C"], len(t3sets))

    wb.save(path)


def _paint(ws, cols, n):
    fill = PatternFill("solid", fgColor="FEF3C7")           # highlight answer cells
    for cl in cols:
        for r in range(2, 2 + n):
            ws[f"{cl}{r}"].fill = fill


# ══════════════════════════════════════════════════════════════════════════════
def write_csv(path, rows):
    if not rows:
        open(path, "w").close(); return
    cols = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join('"' + str(r[c]).replace('"', "'").replace("\n", " ") + '"'
                             for c in cols) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory_dir", default=str(repo_config.RESULTS_DIR / "chexgen_long"))
    ap.add_argument("--data_csv",       default=str(repo_config.DATA_CSV))
    ap.add_argument("--out_dir",        default=str(repo_config.READER_DIR / "packet"))
    ap.add_argument("--instructions",   default=None, help="path to the reader instructions .md to bundle")
    # Core sizes (adjust for Extended)
    ap.add_argument("--e2_test", type=int, default=40)
    ap.add_argument("--e2_ctrl", type=int, default=20)
    ap.add_argument("--e2_panel", type=int, default=5)
    ap.add_argument("--e5_per_k", type=int, default=20)     # per k in {1,10,100}
    ap.add_argument("--e5_ctrl", type=int, default=15)
    ap.add_argument("--e9_singles", type=int, default=40)
    ap.add_argument("--e9_sets", type=int, default=5)
    # reader-2 overlap manifest sizes (for a future 2nd radiologist -> kappa)
    ap.add_argument("--ov_t1", type=int, default=20)
    ap.add_argument("--ov_t2", type=int, default=25)
    ap.add_argument("--ov_t3", type=int, default=15)
    args = ap.parse_args()

    rng = random.Random(SEED)
    out = args.out_dir
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out); os.makedirs(os.path.join(out, "answer_keys"))

    print("Building reader packet from", args.trajectory_dir)
    sids = gather_studies(args.trajectory_dir)
    print(f"  {len(sids)} studies in chexgen_long")
    views = load_views(args.data_csv)

    t1_rows, t1_key = build_task1(args.trajectory_dir, sids, views, out, rng,
                                  args.e2_test, args.e2_ctrl, args.e2_panel)
    t2_rows, t2_key = build_task2(args.trajectory_dir, sids, out, rng,
                                  args.e5_per_k, args.e5_ctrl)
    t3s, t3s_key, t3sets, t3sets_key = build_task3(args.trajectory_dir, sids, out, rng,
                                                   args.e9_singles, args.e9_sets)

    write_workbook(os.path.join(out, "reader_responses.xlsx"), t1_rows, t2_rows, t3s, t3sets)

    kd = os.path.join(out, "answer_keys")
    write_csv(os.path.join(kd, "task1_key.csv"), t1_key)
    write_csv(os.path.join(kd, "task2_key.csv"), t2_key)
    write_csv(os.path.join(kd, "task3_singles_key.csv"), t3s_key)
    write_csv(os.path.join(kd, "task3_sets_key.csv"), t3sets_key)

    # reader-2 overlap manifest (hand the SAME items to a 2nd reader later, for kappa)
    overlap = {
        "task1": [r["trial_id"] for r in t1_rows[:args.ov_t1]],
        "task2": [r["trial_id"] for r in t2_rows[:args.ov_t2]],
        "task3_singles": [r["item_id"] for r in t3s[:args.ov_t3]],
    }
    with open(os.path.join(kd, "reader2_overlap.json"), "w") as f:
        json.dump(overlap, f, indent=2)

    if args.instructions and os.path.exists(args.instructions):
        shutil.copy2(args.instructions, os.path.join(out, "INSTRUCTIONS.md"))
    else:
        print("  [note] no --instructions file bundled; add the reader instructions to the zip manually")

    # Zip everything EXCEPT the answer keys (reader must not receive them).
    zip_path = out.rstrip("/") + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _d, files in os.walk(out):
            if os.path.basename(root) == "answer_keys" or "answer_keys" in root:
                continue
            for fn in files:
                fp = os.path.join(root, fn)
                z.write(fp, os.path.relpath(fp, os.path.dirname(out)))
    print(f"\nDONE.\n  Reader zip : {zip_path}   (send this to the readers)\n"
          f"  Answer keys: {kd}/   (KEEP — not in the zip)\n"
          f"  reader-2 overlap manifest: {kd}/reader2_overlap.json")


if __name__ == "__main__":
    main()