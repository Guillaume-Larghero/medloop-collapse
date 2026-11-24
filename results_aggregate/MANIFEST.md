# results_aggregate

Aggregate outputs read by `figures/make_figures.py` and `tables/make_tables.py`. With the defaults of
`config.py`, `LOOP_ROOT` points here, so both scripts find every input (`reproduce.sh`).

The files contain no MIMIC-CXR report text, image, embedding or subject id. MIMIC-CXR study ids appear in
the sweep summaries and in the Lyapunov anchor records of `analysis/analysis_results.json`. Run arguments
recorded inside the JSONs are written relative to the `config.py` variables (`$RESULTS_DIR`, `$ANALYSIS_DIR`,
`$REF_EMB_DIR`, `$DATA_CSV`).

| path | md5 | produced by | note |
|---|---|---|---|
| `analysis/G_surface_form_summary.json` | `a23a659f89cf` | `analysis/surface_form.py` | 1,081 studies |
| `analysis/I_geometry_summary.json` | `cb483ce740e4` | `analysis/knn_alignment.py` |  |
| `analysis/J_persistence_summary.json` | `b06d9095c682` | `analysis/persistence.py` | 1,081 studies |
| `analysis/analysis_results.json` | `f80d1c92f17b` | `analysis/dynamics.py (blocks A-F)` |  |
| `analysis/block_K_results.json` | `0a76edcf6a91` | `analysis/profiles.py` | per-iteration generated-report excerpts (`empty_breakdown.examples`) are not included |
| `analysis/duplicate_reports.json` | `ecba6bee8fe2` | `analysis/duplicate_reports.py` | counts only |
| `analysis/identity_retrieval/biomedclip/identity_retrieval.json` | `1c44dfeeae88` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/biomedclip/identity_retrieval_per_k.csv` | `eed3d6e5f563` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/chexagent/identity_retrieval.json` | `948b331fb5ea` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/chexagent/identity_retrieval_per_k.csv` | `97f5f1795355` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/main/identity_retrieval.json` | `3c6c2c55a874` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/main/identity_retrieval_per_k.csv` | `a93bf9d728e8` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/shared100/identity_retrieval.json` | `e56eefebd00d` | `analysis/identity.py` |  |
| `analysis/identity_retrieval/shared100/identity_retrieval_per_k.csv` | `15e54595e9df` | `analysis/identity.py` |  |
| `analysis/long_horizon_results.json` | `3fc7f2718231` | `analysis/long_horizon.py` |  |
| `analysis/lyapunov_synthetic.json` | `c93edddb36a8` | `analysis/lyapunov_synthetic.py` |  |
| `analysis/mi_calibration.json` | `4607bd7b1b02` | `analysis/mi_calibration.py` |  |
| `analysis/reader_study/per_reader.csv` | `32aec7b6240c` | `reader_study/analyze.py` | readers as reader_01..06 |
| `analysis/reader_study/results.json` | `58c49be85df6` | `reader_study/analyze.py` | readers as reader_01..06 |
| `analysis/second_pair/second_pair.json` | `006b493ab155` | `analysis/second_pair.py` | main loop and CheXagent-2-3b loop on the 100 anchors |
| `analysis/tables/K_empty_class_breakdown.tsv` | `b9a4ddbc3082` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_empty_oov_any_match.tsv` | `0738523765ed` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_GT.tsv` | `445277804086` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_0.tsv` | `9593f93b8a19` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_1.tsv` | `8bcc32ce8316` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_10.tsv` | `28e612c129f0` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_100.tsv` | `49f0c64f78a3` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_15.tsv` | `95402472f509` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_2.tsv` | `662219ea6094` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_20.tsv` | `1a014df1dc52` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_25.tsv` | `46a17a53bc87` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_3.tsv` | `04936e67eef5` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_30.tsv` | `1069fc13051e` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_35.tsv` | `26400c69cb9a` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_40.tsv` | `a82c6b0c096b` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_45.tsv` | `f203a6434aad` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_5.tsv` | `57d58d430882` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_50.tsv` | `673a94b8243a` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_55.tsv` | `ada6a43a5451` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_60.tsv` | `de60221186ba` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_65.tsv` | `5dd8a0d13b44` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_70.tsv` | `a96cff223800` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_75.tsv` | `c0bbd7ef37f7` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_8.tsv` | `7ff6a8e33f4b` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_80.tsv` | `36fb99eaa52e` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_85.tsv` | `b834a7bc5d2c` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_90.tsv` | `875d45981773` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `analysis/tables/K_top_profiles_iter_95.tsv` | `b4ed2171d76f` | `analysis/profiles.py` | counts and CheXpert label names only; the recurring-wording table (Table S7) is not included |
| `results/chexgen_cfg_sweep/sweep_summary.json` | `74ca6926a44f` | `loop/run_loop.py --sweep_summary` | per-trajectory report text and image paths are not included |
| `results/chexgen_step_sweep/sweep_summary.json` | `a823349fbc6c` | `loop/run_loop.py --sweep_summary` | per-trajectory report text and image paths are not included |

Full md5 values: `MANIFEST.json`.
