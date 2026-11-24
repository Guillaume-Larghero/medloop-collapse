#!/usr/bin/env python3
"""Duplicate generated reports at selected iterations (counts only; no report text is printed or written).

For k in {0, 10, 100}: number of distinct findings_iter_k.txt strings among the studies of a run, and the
number and fraction of studies whose report is identical to at least one other study's report at the same k.
Two definitions: exact file content (after strip) and normalised (lower-case, whitespace collapsed).

  python analysis/duplicate_reports.py --trajectory_dir $RESULTS_DIR/chexgen_long --out_dir $ANALYSIS_DIR
Output: <out_dir>/duplicate_reports.json
"""
import argparse, json, os, re, sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as repo_config  # noqa: E402

KS = (0, 10, 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectory_dir", default=str(repo_config.RESULTS_DIR / "chexgen_long"))
    ap.add_argument("--out_dir", default=str(repo_config.ANALYSIS_DIR))
    args = ap.parse_args()
    root = args.trajectory_dir
    sids = sorted(s for s in os.listdir(root) if s.isdigit() and os.path.isdir(os.path.join(root, s)))
    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
    out = {"n_studies": len(sids), "source": root, "per_k": {}}
    for k in KS:
        texts = [open(os.path.join(root, s, f"findings_iter_{k:03d}.txt"), encoding="utf-8").read().strip()
                 for s in sids]
        row = {}
        for name, f in (("exact", lambda t: t), ("normalised", norm)):
            c = Counter(f(t) for t in texts)
            dup = sum(n for n in c.values() if n > 1)
            row[name] = {"distinct": len(c), "n_in_shared_strings": dup, "frac_shared": dup / len(texts),
                         "n_shared_strings": sum(1 for n in c.values() if n > 1), "largest_group": max(c.values()),
                         "n_empty": sum(1 for t in texts if not t)}
        out["per_k"][str(k)] = row
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(args.out_dir, "duplicate_reports.json"), "w"), indent=1)
    print(json.dumps(out["per_k"], indent=1))


if __name__ == "__main__":
    main()
