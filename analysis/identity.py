#!/usr/bin/env python3
"""
identity.py — identity retrieval and patient-specific similarity of every iterate against the real
studies (single-pass controls, every iteration, confidence intervals, permutation null, alternative
observers via --emb_root).

Analysis only: no generation, CPU. Reads the embeddings saved in every study folder of a run
(e.g. chexgen_long, N = 1,081, K = 100).

Identity retrieval is a fraction in [0, 1] on the same scale in every condition: can the real study
be found from the iterate among all real studies?

ITERATION CONVENTION (matches the saved files and every table in the paper)
  GT     = the real study (anchor_img_embed.npy / anchor_text_embed.npy)
  k = 0  = first round trip: text_iter_000 = MAIRA-2(real image),
                             img_iter_000  = ChexGen(text_iter_000)
  k >= 1 = text_iter_k = MAIRA-2(img_iter_{k-1}), img_iter_k = ChexGen(text_iter_k)

  M1  MAIRA alone      : text_iter_000  ->  anchor_text   (report -> real report)
  M3  One round trip   : img_iter_000   ->  anchor_img    (loop image -> real image)
  M1b MAIRA report     -> real image (cross-modal diagnostic)
  REF real report      -> real image (how much identity the observer can read)

Per condition: R@1/5/10, Wilson 95% CI, median rank, own-vs-other cosine gap,
chance = 1/N. Then a sweep over EVERY iteration k (image -> real image, report ->
real report) with, per k:
  R@1/5/10 + Wilson CI, patient-bootstrap 95% CI of the gap and of R@k,
  permutation null of the gap (real studies shuffled across patients), p-value.
Decay summaries per channel:
  k_50 / k_25 / k_10 : first k at which the mean gap falls below 50/25/10% of its
                        k=0 value (bootstrap 95% CI)                  [model-free]
  k_star             : first k after which the gap is never above the permutation
                        null at p < 0.05
  k_R1 / k_R10       : first k after which the Wilson CI of R@1 / R@10 always
                        contains chance
  exp_fit            : A exp(-k/tau) + c, for reference only

ALTERNATIVE OBSERVER
  --emb_root DIR : read all embeddings (anchors + iterates) from DIR/<sid>/ instead
  of the trajectory dir (same file names), e.g. the BiomedCLIP embeddings.
  The study list still comes from --trajectory_dir.

USAGE (CPU; 20-40 min for 1081 x 101 x 2 on a network file system)
    python analysis/identity.py --trajectory_dir $RESULTS_DIR/chexgen_long \
        --out_dir $ANALYSIS_DIR/identity_retrieval/main
    # BiomedCLIP observer:
    python analysis/identity.py --trajectory_dir $RESULTS_DIR/chexgen_long \
        --emb_root $RESULTS_DIR/embeddings_biomedclip --out_dir $ANALYSIS_DIR/identity_retrieval/biomedclip
    # second pair (CheXagent <-> ChexGen, 100 anchors):
    python analysis/identity.py --trajectory_dir $RESULTS_DIR/chexagent \
        --out_dir $ANALYSIS_DIR/identity_retrieval/chexagent
    # main pair on the same 100 anchors and gallery (for the pair comparison):
    python analysis/identity.py --trajectory_dir $RESULTS_DIR/chexgen_long \
        --study_subset_dir $RESULTS_DIR/chexagent --out_dir $ANALYSIS_DIR/identity_retrieval/shared100
"""

import argparse
import csv
import json
import logging
import os
import time

import numpy as np

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
logger = logging.getLogger(__name__)

PROBE_ITERS = (0, 1, 2, 5, 10, 20, 30, 50, 70, 100)   # probe iterations (logging only)


# ══════════════════════════════════════════════════════════════════════════════
#  Loading
# ══════════════════════════════════════════════════════════════════════════════

def _load_vec(path):
    """Load an embedding, squeeze to 1-D float64."""
    v = np.load(path).astype(np.float64)
    return v.reshape(-1)


def _list_studies(d):
    return sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)) and s.isdigit())


def load_cohort(traj_dir, emb_root, subset_dir=None):
    """Cohort = studies (listed in traj_dir) that have all four core files in emb_root.
    If subset_dir is given, keep only the studies that are also listed there (same
    anchors and gallery as another run). Returns aligned arrays."""
    sids_all = _list_studies(traj_dir)
    if subset_dir:
        keep = set(_list_studies(subset_dir))
        sids_all = [s for s in sids_all if s in keep]
        logger.info(f"  restricted to the {len(sids_all)} studies also listed in {subset_dir}")
    core = ["anchor_img_embed.npy", "anchor_text_embed.npy",
            "img_embed_iter_000.npy", "text_embed_iter_000.npy"]
    A_img, A_txt, I0, R0, kept, skipped = [], [], [], [], [], 0
    for sid in sids_all:
        sd = os.path.join(emb_root, sid)
        paths = [os.path.join(sd, f) for f in core]
        if not all(os.path.exists(p) for p in paths):
            skipped += 1
            continue
        try:
            ai, at, i0, r0 = (_load_vec(p) for p in paths)
        except Exception as e:
            logger.warning(f"  [{sid}] load failed: {e}"); skipped += 1; continue
        A_img.append(ai); A_txt.append(at); I0.append(i0); R0.append(r0)
        kept.append(sid)
    if not kept:
        raise RuntimeError(f"No studies with all core files in {emb_root}")
    A_img, A_txt, I0, R0 = (np.stack(x) for x in (A_img, A_txt, I0, R0))
    logger.info(f"  cohort N={len(kept)} (skipped {skipped}); "
                f"dims: anchor_img={A_img.shape[1]} anchor_txt={A_txt.shape[1]} "
                f"img0={I0.shape[1]} txt0={R0.shape[1]}")
    assert A_img.shape[1] == I0.shape[1], "image/anchor-image dim mismatch"
    assert A_txt.shape[1] == R0.shape[1], "text/anchor-text dim mismatch"
    return A_img, A_txt, I0, R0, kept


def detect_k_max(emb_root, sids, kind):
    """Highest iteration index present for the first study that has iter_000."""
    for sid in sids:
        sd = os.path.join(emb_root, sid)
        kmax, k = -1, 0
        while True:
            if os.path.exists(os.path.join(sd, f"{kind}_embed_iter_{k:03d}.npy")):
                kmax = k
            elif k > kmax + 5:
                break
            k += 1
        if kmax >= 0:
            return kmax
    return -1


def load_all_iters(emb_root, sids, kind, k_max, dim, cache_path, no_cache=False):
    """Return array (k_max+1, N, dim) with NaN rows for missing files. Cached as npz."""
    if cache_path and os.path.exists(cache_path) and not no_cache:
        logger.info(f"  loading cached {kind} iterates: {cache_path}")
        return np.load(cache_path)["Z"]
    Z = np.full((k_max + 1, len(sids), dim), np.nan)
    t0 = time.time()
    for j, sid in enumerate(sids):
        sd = os.path.join(emb_root, sid)
        for k in range(k_max + 1):
            p = os.path.join(sd, f"{kind}_embed_iter_{k:03d}.npy")
            if os.path.exists(p):
                try:
                    Z[k, j] = _load_vec(p)
                except Exception:
                    pass
        if (j + 1) % 100 == 0:
            logger.info(f"    {kind}: loaded {j + 1}/{len(sids)} studies ({time.time() - t0:.0f}s)")
    if cache_path and not no_cache:
        np.savez_compressed(cache_path, Z=Z)
    return Z


# ══════════════════════════════════════════════════════════════════════════════
#  Retrieval
# ══════════════════════════════════════════════════════════════════════════════

def l2norm(X, eps=1e-12):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def wilson_ci(k, n, z=1.96):
    """Wilson 95% CI for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def per_query(Q, G, target_rows):
    """Q (n,d), G (m,d) L2-normed; target_rows (n,) gallery row of each query's own study.
    Returns per-query gap, rank (ties count in favour of the query), own cos, other
    mean cos, and the similarity matrix S."""
    S = Q @ G.T
    own = S[np.arange(S.shape[0]), target_rows]
    m = S.shape[1]
    other = (S.sum(axis=1) - own) / (m - 1)
    rank = 1 + (S > own[:, None]).sum(axis=1)
    return own - other, rank, own, other, S


def retrieval(Q, G, target_rows, ks=(1, 5, 10)):
    """Query rows Q retrieve their true target G[target_rows[i]] within gallery G.
    """
    gap, ranks, own, other, S = per_query(Q, G, target_rows)
    m = S.shape[1]
    nq = S.shape[0]
    out = {
        "n_queries": int(nq),
        "gallery_size": int(m),
        "chance_R@1": 1.0 / m,
        "median_rank": float(np.median(ranks)),
        "mean_own_cos": float(np.mean(own)),
        "mean_other_cos": float(np.mean(other)),
        "own_minus_other_gap": float(np.mean(gap)),
    }
    for k in ks:
        hits = int(np.sum(ranks <= k))
        lo, hi = wilson_ci(hits, nq)
        out[f"R@{k}"] = hits / nq
        out[f"R@{k}_wilson95"] = [lo, hi]
        out[f"chance_R@{k}"] = k / m
    return out


def permutation_null_gap(S, tgt, B, rng, chunk=250):
    """Null distribution of the mean own-vs-other gap when the real studies are
    randomly re-assigned to the queries. Vectorized. Returns array (B,)."""
    m = S.shape[1]
    n = S.shape[0]
    rowsum = S.sum(axis=1)
    uniq = np.unique(tgt)
    pos = np.searchsorted(uniq, tgt)
    rows = np.arange(n)[None, :]
    out = []
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        P = np.argsort(rng.random((b, len(uniq))), axis=1)
        t2 = uniq[P][:, pos]
        own = S[rows, t2]
        out.append(np.mean(own - (rowsum[None, :] - own) / (m - 1), axis=1))
    return np.concatenate(out)


def first_k_always(ks, flags):
    """Smallest k such that flags is True at every k' >= k (None if never)."""
    flags = np.asarray(flags, bool)
    for i in range(len(ks)):
        if flags[i:].all():
            return int(ks[i])
    return None


def exp_fit(ks, y):
    """gap(k) = A exp(-k/tau) + c (reference only)."""
    from scipy.optimize import curve_fit
    ks = np.asarray(ks, float); y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return None

    def f(k, A, tau, c):
        return A * np.exp(-k / tau) + c
    try:
        p, _ = curve_fit(f, ks[ok], y[ok], p0=(max(y[ok][0], 1e-3), 7.0, 0.0),
                         bounds=([0, 0.05, -1], [5, 1000, 1]), maxfev=20000)
        return {"A": float(p[0]), "tau": float(p[1]), "c": float(p[2])}
    except Exception:
        return None


def sweep_channel(name, Z, G_raw, n_boot, n_perm, rng):
    """Z (K+1, N, d) iterates (NaN rows = missing); G_raw (N, d) real studies.
    Returns per-k statistics and decay summaries."""
    G = l2norm(G_raw)
    N = G.shape[0]
    K1 = Z.shape[0]
    ks = np.arange(K1)
    gap_mat = np.full((K1, N), np.nan)
    hit_mats = {kk: np.full((K1, N), np.nan) for kk in (1, 5, 10)}
    per_k, pvals = [], []
    for i in range(K1):
        X = Z[i]
        ok = np.isfinite(X[:, 0])
        if ok.sum() < 2:
            per_k.append(None); pvals.append(np.nan)
            continue
        tgt = np.where(ok)[0]
        gap, rank, own, other, S = per_query(l2norm(X[ok]), G, tgt)
        gap_mat[i, ok] = gap
        for kk in hit_mats:
            hit_mats[kk][i, ok] = (rank <= kk)
        s = retrieval(l2norm(X[ok]), G, tgt)
        s["k"] = int(i)
        s["gap"] = s.pop("own_minus_other_gap")
        nul = permutation_null_gap(S, tgt, n_perm, rng)
        s["gap_null95"] = [float(np.percentile(nul, 2.5)), float(np.percentile(nul, 97.5))]
        s["gap_perm_p"] = float((1 + np.sum(nul >= s["gap"])) / (1 + len(nul)))
        pvals.append(s["gap_perm_p"])
        per_k.append(s)
        if i in PROBE_ITERS or i == K1 - 1:
            logger.info(f"    [{name}] k={i:<3d} R@1={s['R@1']*100:5.2f}%  R@5={s['R@5']*100:5.2f}%  "
                        f"R@10={s['R@10']*100:5.2f}%  gap={s['gap']:+.4f}  "
                        f"null95=[{s['gap_null95'][0]:+.4f},{s['gap_null95'][1]:+.4f}]  "
                        f"p={s['gap_perm_p']:.3f}  (n={s['n_queries']})")

    # patient bootstrap of the per-k means
    gap_boot = np.empty((n_boot, K1))
    hit_boot = {kk: np.empty((n_boot, K1)) for kk in hit_mats}
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        gap_boot[b] = np.nanmean(gap_mat[:, idx], axis=1)
        for kk in hit_mats:
            hit_boot[kk][b] = np.nanmean(hit_mats[kk][:, idx], axis=1)
    for i, s in enumerate(per_k):
        if s is None:
            continue
        s["gap_boot95"] = [float(np.nanpercentile(gap_boot[:, i], 2.5)),
                           float(np.nanpercentile(gap_boot[:, i], 97.5))]
        for kk in hit_mats:
            s[f"R@{kk}_boot95"] = [float(np.nanpercentile(hit_boot[kk][:, i], 2.5)),
                                   float(np.nanpercentile(hit_boot[kk][:, i], 97.5))]

    mean_gap = np.array([s["gap"] if s else np.nan for s in per_k])

    def k_below(curve, frac):
        if not np.isfinite(curve[0]) or curve[0] <= 0:
            return None
        idx = np.where(curve <= frac * curve[0])[0]
        return int(ks[idx[0]]) if len(idx) else None
    decay = {}
    for frac in (0.5, 0.25, 0.1):
        bvals = [k_below(gap_boot[b], frac) for b in range(n_boot)]
        bvals = [v for v in bvals if v is not None]
        decay[f"k_{int(frac * 100)}"] = {
            "point": k_below(mean_gap, frac),
            "boot95": ([float(np.percentile(bvals, 2.5)), float(np.percentile(bvals, 97.5))]
                       if bvals else None)}
    pv = np.nan_to_num(np.array(pvals, float), nan=1.0)
    summary = {
        "channel": name, "gallery_size": int(N), "k_max": int(K1 - 1),
        "per_k": per_k,
        "decay_fractions": decay,
        "k_star_gap_never_above_null_after": first_k_always(ks, pv >= 0.05),
        "k_R1_ci_contains_chance_after": first_k_always(
            ks, [(s is None) or (s["R@1_wilson95"][0] <= s["chance_R@1"]) for s in per_k]),
        "k_R10_ci_contains_chance_after": first_k_always(
            ks, [(s is None) or (s["R@10_wilson95"][0] <= s["chance_R@10"]) for s in per_k]),
        "exp_fit_reference_only": exp_fit(ks, mean_gap),
    }
    logger.info(f"    [{name}] gap below 50/25/10% of k=0 at k = "
                f"{decay['k_50']['point']}/{decay['k_25']['point']}/{decay['k_10']['point']}; "
                f"k* (gap at null) = {summary['k_star_gap_never_above_null_after']}; "
                f"R@1 at chance from k = {summary['k_R1_ci_contains_chance_after']}; "
                f"R@10 from k = {summary['k_R10_ci_contains_chance_after']}")
    return summary


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory_dir", required=True, help="run dir listing the studies")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--emb_root", default=None,
                   help="dir holding <sid>/*.npy embeddings (default: trajectory_dir); "
                        "use for an alternative observer with the same file names")
    p.add_argument("--study_subset_dir", default=None,
                   help="keep only the studies that also appear as subdirs of this run dir "
                        "(e.g. the CheXagent run: same 100 anchors and gallery for both pairs)")
    p.add_argument("--k_max", type=int, default=None, help="cap the sweep (default: auto)")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--n_perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--tag", default="", help="free-text label stored in the JSON")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    emb_root = args.emb_root or args.trajectory_dir
    rng = np.random.default_rng(args.seed)

    logger.info("=" * 68)
    logger.info("Identity retrieval (single-pass controls and every iteration)")
    logger.info(f"  studies from {args.trajectory_dir}")
    logger.info(f"  embeddings from {emb_root}")
    logger.info("=" * 68)

    A_img, A_txt, I0, R0, sids = load_cohort(args.trajectory_dir, emb_root, args.study_subset_dir)
    N = len(sids)
    A_img_n, A_txt_n, I0_n, R0_n = (l2norm(X) for X in (A_img, A_txt, I0, R0))
    tgt = np.arange(N)

    # ── single-pass conditions ────────────────────────────────────────────────
    m1 = retrieval(R0_n, A_txt_n, tgt)      # MAIRA report -> real report
    m3 = retrieval(I0_n, A_img_n, tgt)      # round-trip image -> real image
    diag = {
        "M1b_maira_report_to_real_image": retrieval(R0_n, A_img_n, tgt),
        "REF_real_report_to_real_image": retrieval(A_txt_n, A_img_n, tgt),
    }

    # ── full sweeps over every iteration ──────────────────────────────────────
    k_img = detect_k_max(emb_root, sids, "img")
    k_txt = detect_k_max(emb_root, sids, "text")
    if args.k_max is not None:
        k_img, k_txt = min(k_img, args.k_max), min(k_txt, args.k_max)
    logger.info(f"  iterations detected: image 0..{k_img}, text 0..{k_txt}")
    cache_i = None if args.no_cache else os.path.join(args.out_dir, "cache_img_iters.npz")
    cache_t = None if args.no_cache else os.path.join(args.out_dir, "cache_txt_iters.npz")
    Z_img = load_all_iters(emb_root, sids, "img", k_img, A_img.shape[1], cache_i, args.no_cache)
    Z_txt = load_all_iters(emb_root, sids, "text", k_txt, A_txt.shape[1], cache_t, args.no_cache)

    logger.info("SWEEP  image_iter_k -> real image  (k=0 = one round trip)")
    sweep_img = sweep_channel("image", Z_img, A_img, args.n_boot, args.n_perm, rng)
    logger.info("SWEEP  text_iter_k -> real report  (k=0 = single MAIRA step)")
    sweep_txt = sweep_channel("text", Z_txt, A_txt, args.n_boot, args.n_perm, rng)

    results = {
        "tag": args.tag,
        "trajectory_dir": args.trajectory_dir, "emb_root": emb_root,
        "study_subset_dir": args.study_subset_dir, "N": N,
        "chance_R@1": 1.0 / N,
        "convention": "k=0 is the first round trip; GT (anchor_*) is the real study",
        "M1_MAIRA_report_to_real_report": m1,
        "M3_roundtrip_image_to_real_image": m3,
        "diagnostics": diag,
        "sweep_image_to_real_image": sweep_img,
        "sweep_text_to_real_report": sweep_txt,
        "settings": {"n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed},
    }
    out_json = os.path.join(args.out_dir, "identity_retrieval.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=1)

    # per-k CSV (one row per channel and iteration)
    out_csv = os.path.join(args.out_dir, "identity_retrieval_per_k.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "k", "n", "gallery", "R@1", "R@1_lo", "R@1_hi", "R@5", "R@10",
                    "R@10_lo", "R@10_hi", "median_rank", "gap", "gap_boot_lo", "gap_boot_hi",
                    "null_lo", "null_hi", "perm_p"])
        for chan, sw in (("image", sweep_img), ("text", sweep_txt)):
            for s in sw["per_k"]:
                if s is None:
                    continue
                w.writerow([chan, s["k"], s["n_queries"], s["gallery_size"], s["R@1"],
                            *s["R@1_wilson95"], s["R@5"], s["R@10"], *s["R@10_wilson95"],
                            s["median_rank"], s["gap"], *s["gap_boot95"], *s["gap_null95"],
                            s["gap_perm_p"]])

    # ── human-readable summary ────────────────────────────────────────────────
    def line(tag, r):
        ci = r.get("R@1_wilson95", [float("nan"), float("nan")])
        return (f"  {tag:<38} R@1={r['R@1']*100:5.1f}% "
                f"(CI {ci[0]*100:4.1f}-{ci[1]*100:4.1f})  "
                f"R@5={r['R@5']*100:5.1f}%  R@10={r['R@10']*100:5.1f}%  "
                f"medRank={r['median_rank']:.0f}  gap={r['own_minus_other_gap']:+.3f}")

    logger.info("\n" + "=" * 68)
    logger.info(f"RESULTS   N={N}   chance R@1 = {100.0/N:.3f}%")
    logger.info("=" * 68)
    logger.info("PRIMARY (within-modal, patient-anchored):")
    logger.info(line("M1 MAIRA report -> real report", m1))
    logger.info(line("M3 round-trip image -> real image", m3))
    logger.info("DIAGNOSTICS (cross-modal context):")
    logger.info(line("M1b MAIRA report -> real image", diag["M1b_maira_report_to_real_image"]))
    logger.info(line("REF real report -> real image", diag["REF_real_report_to_real_image"]))
    logger.info(f"\nResults -> {out_json}\n           {out_csv}")


if __name__ == "__main__":
    main()