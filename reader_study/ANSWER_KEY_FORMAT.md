# Reader study: packet, answer keys and workbook format

`build_packet.py` writes a blinded packet (images, reports, one Excel workbook) for the
readers and, separately, `answer_keys/` that only the analyst keeps. `analyze.py`
scores any number of filled workbooks against the keys:

```bash
python reader_study/analyze.py --responses_dir <filled workbooks> \
       --answer_keys <packet>/answer_keys --out_dir <results>
# -> clinician_results.md, results.json, per_reader.csv, e5_regex_validation.csv
```

No workbook, key or packet is in this repository (they contain study identifiers, MIMIC-derived
images and report text). Readers are referred to as reader_01..06 in all results.
Descriptions below come from the code (`build_packet.py`, `analyze.py`) and the
CSV header lines of the keys used in the paper; the row counts are those of that packet.

## Answer keys (`answer_keys/`, CSV with a header row)

| file | rows | columns | meaning |
|---|---|---|---|
| `task1_key.csv` (E2, identity matching) | 60 | `trial_id, true_study_id, k, correct_letter, condition, view, panel_order` | one trial = one generated report and 5 candidate real images A-E of the same view class; `correct_letter` ∈ A-E is the slot of the true study; `condition` = `test_k100` (report from k = 100) or `control_k0` (report from k = 0); `panel_order` = the 5 candidate study ids concatenated in slot order |
| `task2_key.csv` (E5, regex validation) | 75 | `trial_id, study_id, k, chexpert_profile_empty, chexpert_profile, regex_primary, regex_positive_letters` | one generated report; `chexpert_profile_empty` ∈ {0, 1} (1 = no CheXpert label, the OCV population); `regex_primary` = primary category of `categorize_empty_report`; `regex_positive_letters` = sorted checklist letters (below) matched by the OCV regex taxonomy. Composition: 15 COPD-positive empty-profile reports, a CheXpert-visible calibration block, 5 explicit-normal, 4 per other OCV concept B-L, then empty-profile regex negatives |
| `task3_singles_key.csv` (E9, single images) | 40 | `item_id, study_id, k, regex_primary` | 20 images at k = 10 and 20 at k = 100 from distinct studies, each shown with the feature claimed by its report (`regex_primary`) |
| `task3_sets_key.csv` (E9, convergence sets) | 5 | `set_id, shared_regex_mode, members` | sets of k = 100 images from different patients whose reports share one attractor mode; `members` = comma-separated study ids |
| `reader2_overlap.json` | — | `{"task1": [trial_id…], "task2": […], "task3_singles": [item_id…]}` | items given to a second reader for inter-reader agreement (Fleiss κ for E2, mean pairwise Cohen κ for E5) |

Checklist letters (task 2, `CHECKLIST` in `build_packet.py`, each mapped to OCV regex groups):
A COPD/emphysema · B pulmonary fibrosis/ILD · C bullae/blebs · D subcutaneous emphysema/pneumomediastinum ·
E lung mass or nodule(s) · F pleural thickening/plaques/scar · G aortic elongation/tortuosity ·
H scoliosis/kyphosis · I hiatal hernia · J volume loss · K old/healed (granuloma, callus) ·
L device/line/post-surgical · M reads as normal / no significant abnormality (explicit-normal patterns) ·
N other finding (write in).

## Workbook filled by readers (`<reader>_responses*.xlsx`)

| sheet | columns entered by the reader |
|---|---|
| `READ ME FIRST` | instructions |
| `Task1_Matching` | `trial_id, report, images_folder, your_pick (A-E), confidence (Low/Medium/High)` |
| `Task2_Reports` | `trial_id, report, coherent (Yes/Partly/No), specificity_1to5, A … N (checklist ticks), other_text, standard14_captures, notes` |
| `Task3_Images` | `item_id, claimed_feature, image_file, plausible (Yes/No), shows_feature (Yes/No/Cant tell)` |
| `Task3_Sets` | `set_id, images_folder, similarity_1to5, notes` |

`analyze.py` reads every `*.xlsx` in `--responses_dir`, takes the reader id from the file
name (basename without `_responses_FILLED` and `.xlsx`, so name files `reader_XX_responses_FILLED.xlsx`), and skips workbooks without a `Task1_Matching` sheet.
