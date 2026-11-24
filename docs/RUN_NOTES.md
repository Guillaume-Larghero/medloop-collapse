# Run notes

Facts about the runs behind the paper: seeds, trajectories with execution anomalies, per-study records, and
the definitions used in Table S2. Study-id lists are in `docs/ids/`, per-study seed records in `docs/seeds/`.

## Main run

1,081 test-split studies with a FINDINGS section, K = 100 (`results/chexgen_long`). Iterations k = 0..10
form the first stage of the run (`results/chexgen_main`, K = 10); k = 11..100 continue each trajectory from its
saved k = 10 state (`run_loop.py --resume`, `run_long_loop`).

Per-iteration convention: `iter_seed = study_seed + k`. It is passed to ChexGen as the seed of the initial
latent (`ChexGenWrapper.generate` in `loop/run_loop.py`). MAIRA-2 and CheXagent-2-3b decode greedily and
take no seed. `SHA(sid)` means `(42 + int(sha256(sid)[:8], 16)) & 0x7FFFFFFF` (`study_seed()` in
`loop/run_loop.py`).

### Seed regimes

| regime | studies (id file) | k = 0..10 | k = 11..100 |
|---|---|---|---|
| A | 100 (`ids/seed_regime_A.txt`: study id, position i) | `42 + 1000·i + k` | `SHA(sid) + k` |
| B | 975 (`ids/seed_regime_B.txt`) | `SHA(sid) + k` | `SHA(sid) + k` |
| C, resumed | 7 (`ids/resumed.txt`; 54870443 is also in regime A) | first-stage seed + k | `SHA(sid) + k` up to k_r − 1, then `42 + k` for k_r..100 |

`seeds/seed_inventory.json` records `config.base_seed`, `config.base_seed_long` and `iter_seed` at k = 0,
10, 11 and 100 for every study. In regime A the seed stream changes at k = 11; both streams are deterministic
pseudo-random seeds.

## Trajectories with execution anomalies (15)

`ids/execution_anomalies.txt` lists 15 trajectories, in two groups.

**Resumed: 7 (`ids/resumed.txt`).** These continuations stopped before k = 100 and were completed by a
separate resume job. `k_r` is the first iteration that job generated (`seeds/resumed_seeds.json`):

| study | first-stage seed (k 0..10) | SHA seed | k 11..k_r − 1 | k_r..100 |
|---|---|---|---|---|
| 54043642 | 1708431060 (= SHA) | 1708431060 | none | 42 + k (11..100) |
| 55303396 | 1369489481 (= SHA) | 1369489481 | none | 42 + k (11..100) |
| 53907259 | 2068704569 (= SHA) | 2068704569 | SHA + k (11..35) | 42 + k (36..100) |
| 54023727 | 1158758262 (= SHA) | 1158758262 | SHA + k (11..37) | 42 + k (38..100) |
| 54151404 | 2016358886 (= SHA) | 2016358886 | SHA + k (11..47) | 42 + k (48..100) |
| 55303241 | 407242351 (= SHA) | 407242351 | SHA + k (11..52) | 42 + k (53..100) |
| 54870443 | 68042 (= 42 + 1000·68) | 144659405 | SHA + k (11..58) | 42 + k (59..100) |

- **Shared noise.** The 7 tails share the same initial-latent seed at each k (`42 + k`). Their images
  differ, because the conditioning reports differ.
- **Restart from k = 10.** For the 5 studies with k_r > 11 (k_r = 36, 38, 48, 53, 59), the input image at
  k_r is the k = 10 generated image, so these trajectories return to their k = 10 state at k_r.
- **Seed records.** The `metrics.json` of these 7 studies records `SHA(sid) + k` at every k; the table
  above gives the seeds of the generated iterations.
- **Missing per-iteration lists.** The same `metrics.json` files have no top-level per-iteration lists
  (`image_cosine`, `text_cosine`, `findings`, ...). The analyses read the per-iteration files
  (`findings_iter_k.txt`, `*_embed_iter_k.npy`). For Table S2, complete lists for these studies are rebuilt
  from the saved embeddings with `rebuild_metrics_from_disk(..., out_path=...)` in `loop/run_loop.py`, and
  `second_pair.py --override_metrics_dir` reads them. Every per-iteration value recorded in the archived
  files equals the rebuilt one to float32 rounding (max |difference| 2.4e-7).

**Two writers: 8 (`ids/two_writer.txt`).** Each of these folders was written by two concurrent jobs. Their
`findings_iter_k.txt` files and `metrics.json` disagree at 97 iterations.

### Exclusion analysis (Note S12)

The paper repeats the main-run analyses without these 15 trajectories (1,066 studies). With the main run on
disk, the analysis is rerun from a run folder that links every study except the 15. `dynamics.py` reads
`summary.json`, so a filtered copy is written next to the links:

```bash
eval "$(python3 config.py --shell)"
SUB=$RESULTS_DIR/chexgen_long_minus15; mkdir -p $SUB
grep -E '^[0-9]' docs/ids/execution_anomalies.txt > /tmp/excluded.txt
for d in $RESULTS_DIR/chexgen_long/*/; do s=$(basename $d); grep -qx $s /tmp/excluded.txt || ln -s $d $SUB/$s; done
python3 - <<'EOF'
import json, os
sub = os.environ["RESULTS_DIR"] + "/chexgen_long_minus15"
s = json.load(open(os.environ["RESULTS_DIR"] + "/chexgen_long/summary.json"))
keep = set(os.listdir(sub))
s["per_study"] = [r for r in s["per_study"] if r["study_id"] in keep]
s["n_studies"] = len(s["per_study"])
json.dump(s, open(sub + "/summary.json", "w"), indent=1)
EOF
MAIN_RUN=$SUB ANALYSIS_OUT=$ANALYSIS_DIR/minus15 sbatch slurm/analyses.sh
```

The run folders are not distributed (they contain generated reports and images of MIMIC-CXR studies), so
the exclusion analysis needs the main run regenerated or obtained under the MIMIC-CXR data use agreement.

## Studies with incomplete per-iteration records (31)

31 further studies have fewer than 101 entries in `metrics.json["iterations"]`, the per-k diagnostic records
that carry `iter_seed`. Their `findings` and cosine lists have all 101 entries, and their seeds are
`SHA + k` (`ids/incomplete_iteration_records.txt`).

## What the seed controls

`iter_seed` seeds ChexGen's initial latent noise (`torch.Generator(device).manual_seed(seed)`). The 100
reverse-diffusion steps draw their noise with `torch.randn_like` from the process-global CUDA generator
(`p_sample` in ChexGen's `gaussian_diffusion.py`). That generator is seeded once, with 42, when the MedCLIP
configuration is created at model loading (`observer/CLIP/config/config.py`).

A trajectory is therefore determined by its seed and by everything sampled earlier in the same process: the
ChexGen self-test and the earlier studies of the same SLURM chunk. The runs of the paper use
`--skip_self_test`. With the default settings, `run_loop.py` reproduces an archived trajectory bit for bit
when the study is the first one sampled in its process.

`--isolated_rng` reseeds torch's CPU and CUDA generators (`torch.manual_seed(iter_seed)`) before every
ChexGen sampling call, which makes each trajectory a function of its seed alone. The runs of the paper use
the default (off). Iterations produced with the flag record `"isolated_rng": true` in `metrics.json`.

## Lyapunov, sweep and second-pair runs

| run | anchors | notes |
|---|---|---|
| Lyapunov | `ids/lyapunov_anchors.txt` (20 studies) | 10 noise replicates per anchor, K = 100; replicate seeds hash `<sid>/rep<r>` |
| sampler sweeps | `ids/sweep_anchors.txt` (20 studies) | K = 5 from the real study; s ∈ {2, 7} and T ∈ {25, 50}; s = 4, T = 100 is the main run |
| CheXagent-2-3b ↔ ChexGen | `ids/chexagent_anchors.txt` (100 studies) | K = 100, per-study seed `SHA(sid) + k` |

## Table S2 definitions

Both columns use the same 100 anchors (`ids/chexagent_anchors.txt`), all complete in both runs.

- **Empty profile:** the CheXpert extractor returns no label (Fig 5's "no CheXpert label" class).
- **OCV class:** empty profile *and* at least one OCV regex group matches (`oov_attractor_fraction_k100` in
  `second_pair.py`). Empty-profile reports that are explicit-normal or unclassified are excluded.

| loop (100 anchors) | empty profile | OCV class | dominant primary category |
|---|---|---|---|
| MAIRA-2 ↔ ChexGen | 22 % | 18 % | COPD/emphysema (8) |
| CheXagent-2-3b ↔ ChexGen | 3 % | 1 % | pulmonary fibrosis/ILD (1) |

## Duplicate reports

`analysis/duplicate_reports.py` counts studies whose generated report is identical to another study's
report at the same iteration (`analysis/duplicate_reports.json`). Results are the same for the exact and the
whitespace- and case-normalised definitions:

| k | distinct reports (of 1,081) | studies sharing their report | largest group |
|---|---|---|---|
| 0 | 1,045 | 64 (5.9 %) | 4 |
| 10 | 772 | 380 (35.2 %) | 47 |
| 100 | 639 | 528 (48.8 %) | 58 |

Identical reports give identical text embeddings, so the text kNN statistics and the KSG mutual-information
estimates on text embeddings contain ties.
