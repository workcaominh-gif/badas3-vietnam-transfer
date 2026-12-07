# BADAS-3.0 on Vietnamese dashcam clips

An evaluation of the open BADAS-3.0 collision-anticipation model (Empiric Earth, Apache-2.0, a ~1B-parameter V-JEPA ViT-g video model) as a possible teacher for a small phone-sized student. On Nexar's own test set it scored as advertised (our reproduction: 0.947 public / 0.954 private mAP, from the author's notes, unverified here). On Vietnamese crash-versus-normal clips it was weak: average precision 0.573, below BADAS-Open (0.642) and far below our fine-tuned student R3 (0.910). It therefore failed the rule set in advance for becoming the teacher, and the planned distillation into a ViT-S was not carried through. This repo holds the evaluation scripts, the decision rule written before looking at the Vietnamese numbers, and an honest account of which numbers are backed by files. No BADAS-3.0 weights or code are included.

## Demo

<!-- inline-videos -->
**Full demo video (media/demo.mp4, 38 s)** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/5c61ac01-2e57-46a1-a2c3-32b8cdd66e8a


[Full demo video (media/demo.mp4, 38 s)](media/demo.mp4): four Nexar public-test clips (the first two collision clips and the first two non-collision clips by id, not hand-picked), then a card with the Vietnamese numbers. For each clip the bar shows the BADAS-3.0 risk of the window ending at the last frame (the window the Nexar official score uses; it covers the last 2 s), and a WARNING banner appears over that last 2 s when it is at least 0.5. **These values are saved outputs of our earlier run (`results/nexar_scores_badas3_ours.json`); BADAS-3.0 is not run by this repo or by the demo script**, and there is one value per clip, not a curve. Result in the video: 1.00 and 1.00 on the two collision clips, 0.55 (a false warning at the 0.5 level) and 0.01 on the two normal clips (4 clips). Footage: Nexar Collision Prediction dataset excerpts (citation in the end card and under Data and licences). The Vietnamese clips are third-party and are not shown. The chart below is rendered from the three numbers in the Results table.

![Vietnamese crash vs normal AP](media/vn_crash_vs_normal_ap.png)

## Results

Vietnamese test split: 9 crash clips against 225 normal 10 s clips (one crash moves recall by 11 points; the AP has a very wide interval).

| model | Nexar public / private mAP | VN crash vs normal AP | source |
|---|---|---|---|
| BADAS-3.0 | 0.9455 / 0.9532 (their saved predictions re-scored with our rule) [1]; 0.947 / 0.954 (our run, unverified) [2] | 0.573 (unverified) [2] | [1][2] |
| BADAS-Open | 0.908 / 0.900 (project table, not re-run) [1] | 0.642 (unverified) [2] | [1][2] |
| R3 student (ViT-S, fine-tuned on Vietnamese clips) | 0.851 local proxy only, no official score [3] | 0.910 [3] | [3] |

[1] `docs/eval_plan.md` section 1 (third-party saved single-window predictions for the Nexar test, scored with our grouping; our numbers matched the ones in their own `results/risk.json` to four digits for every model listed there). Original path: `docs/badas3_eval_plan_2026-12-04.md`.
[2] Author's notes from the 4/12 to 5/12 box runs. **The result files for the BADAS-3.0 runs (`scores_BADAS-3.0.npz`, Vietnamese table) were not found on the machine this repo was prepared on, so these three numbers are not reproduced from files here.** The scripts that produce them are in `src/badas3_eval/`.
[3] `eval/results/fcw/kdvn_badas_r3b_2026-12-01/eval_AplusVN_probe.json` (a copy is in the sibling repo `vietnam-collision-finetune/results/`).

Other numbers in the plan file (Kaggle saved predictions, re-scored): BADAS-2.0 0.9388 / 0.9418, BADAS-1.0 0.9221 / 0.9274. A caveat from the plan: BADAS-3.0's training data are not listed, so the Nexar test may not be held out for it (unverified); that is one reason the Vietnamese set was the deciding test.

## What worked, what failed

Worked:
- The harness. Re-scoring BADAS-3.0's own saved Nexar predictions with our official-test rule gave their numbers to four digits, so the clip-id mapping and the scoring rule are right.
- A written decision rule, fixed before looking at Vietnamese numbers (gates G0 to G5 in `docs/eval_plan.md`): pipeline reproduces 0.9455 / 0.9532 within 0.01; at least +0.02 on Nexar over BADAS-Open; recall at 1 false alert per hour at least +0.05 on Vietnamese clips; no regression in crash AP; fewer high-risk windows on normal clips; at least 3.5 windows per second.
- A code review of the BADAS-3.0 package before running it (no network call in the inference path, weights are safetensors, no pickle in the model path). Findings in `docs/eval_plan.md` section 2. This was a read of the code, not a security audit.

Failed:
- Transfer. On Vietnamese crash-versus-normal clips BADAS-3.0 was worse than the older BADAS-Open and much worse than a ViT-S fine-tuned on those clips. It fails gate G3 (crash AP not below BADAS-Open's minus 0.02), so the rule says keep BADAS-Open as teacher. The gate outcomes G0, G1, G2, G4 and G5 were not recorded in any file found here ("not measured" in this repo).
- The distillation. `label_badas3.py` writes BADAS-3.0 risk, ego and trajectory labels and pooled token features for a student (risk + feature distillation, "B3-distill" in the sibling repo). The student training exists as code only; no result for it was found. Do not read the absence as a negative or positive result.
- Culprit-map comparison (BADAS-3.0 gradient-times-token against BADAS-Open's map) was planned; the comparison script was never written.

## How it works

```mermaid
flowchart LR
    W["BADAS-3.0 clone + weights<br/>(official release, local)"] --> S["eval_badas3.py<br/>256 px squash, 16 frames, risk = sigmoid(logit)"]
    N["Nexar test clips"] --> S
    V["Vietnamese clips"] --> S
    S --> T["table: AP, recall at false alerts per hour"]
    K["saved Kaggle predictions"] --> P["score_saved_predictions.py"]
    S --> L["label_badas3.py: labels + features<br/>for distillation"]
```

- `eval_badas3.py`: subcommands `nexar`, `vn`, `maps`, `bench`, `open-from-teacher`, `table`. Offline by construction (Hugging Face offline flags set before imports). Nexar test is scored with two window rules ("theirs" and "ours").
- `score_saved_predictions.py`: no GPU, re-scores a saved prediction file on Nexar's grouping.
- `audit_snapshot.py`: compares the downloaded snapshot's Python files with the clone and greps for network and exec patterns.
- `label_badas3.py`: resumable teacher-label and feature pass.
- Scripts import `fcw_student`, `kdvn_badas` and `vn_finetune` from the sibling repo: set `PYTHONPATH=../vietnam-collision-finetune/src/fcw` (unverified in a clean checkout).

## How to run

Python 3.11. The demo needs no GPU, no torch and no weights.

```bash
git clone <this repo> && cd badas3-vietnam-transfer
python3.11 -m venv .venv && . .venv/bin/activate
pip install numpy opencv-python        # enough for the demo; requirements.txt is for the full evaluation below
brew install ffmpeg                    # or any ffmpeg on PATH

# the demo (about 10 s): bundled Nexar clips + saved BADAS-3.0 scores
python scripts/render_demo.py \
    --clips media/clips/nexar_00002.mp4 media/clips/nexar_00009.mp4 media/clips/nexar_01044.mp4 media/clips/nexar_01056.mp4 \
    --scores results/demo_scores.json --out demo.mp4 --gif demo_preview.gif
# expected output:
#   00002 label 1 BADAS-3.0 last-window risk 1.0
#   00009 label 1 BADAS-3.0 last-window risk 1.0
#   01044 label 0 BADAS-3.0 last-window risk 0.548
#   01056 label 0 BADAS-3.0 last-window risk 0.006
#   wrote demo.mp4  /  wrote demo_preview.gif      (demo.mp4 is about 1.4 MB, 38 s)
```

The demo command was run with Python 3.11.15 in an existing venv that had OpenCV and numpy, not a fresh install (unverified for a clean install).

The full evaluation needs the official BADAS-3.0 code and weights and a GPU. It was **not re-run** after the paths were rewritten:

```bash
pip install -r requirements.txt
git clone https://github.com/empiric-earth/badas3 badas3_repo     # official code (Apache-2.0)
# weights: download from the official release into ./work/models/badas3

export PYTHONPATH=../vietnam-collision-finetune/src/fcw
python src/badas3_eval/score_saved_predictions.py --repo badas3_repo --solution data/nexar-test/solution.csv   # needs the Nexar solution.csv
python src/badas3_eval/audit_snapshot.py --snapshot work/models/badas3 --repo badas3_repo
python src/badas3_eval/eval_badas3.py nexar --help      # GPU needed
python src/badas3_eval/eval_badas3.py vn --help
```

Result files from the original BADAS-3.0 run are in `results/`: `nexar_scores_badas3_ours.json` (per-clip last-window risk on the Nexar test), `nexar_official_badas3.json` (official-rule mAP for "theirs" = BADAS repo's saved predictions and "ours" = our run: public 0.9474 / 0.9429, private 0.9543 / 0.9560) and `vn_table_badas3.md` (the Vietnamese table: BADAS-3.0 0.573, BADAS-Open 0.642, R3 0.910 crash-vs-normal AP). These match the numbers in the Results table; the files were found after the table was written, so footnote [2] is now backed by them. The Vietnamese log in the same run lists 625 clips (27 crash, 148 near-miss, 450 normal) in the val and test parts together, which differs from the 9 / 225 test split described above; which clips the AP in `vn_table_badas3.md` used was not checked (unverified).

## Checkpoints

None. See `release/CHECKPOINTS.md`.

## Data and licences

BADAS-3.0 and BADAS-Open: Apache-2.0. Nexar Collision Prediction dataset: Nexar Open Data License; citation: Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction. Vietnamese clips: cut from public online videos and not redistributed; aggregate description in the sibling repo (2,061 ten-second clips from 142 videos, labelled by model agents, test split 9 crash / 74 near-miss / 225 normal). See `NOTICE.md`.

## Limitations

- Three headline numbers are from notes, not files.
- 9 crash clips: AP differences of 0.05 to 0.1 are not statistically settled; the gap to R3 (0.34) is large, the gap to BADAS-Open (0.07) is not.
- Vietnamese labels are model-made, and "normal" clips partly come from crash compilations.
- The plan was written before the runs; its unverified list (loading path, throughput, training-data overlap) mostly stays unverified.

## Citation

- BADAS: "BADAS: Context Aware Collision Prediction Using Real-World Dashcam Data", arXiv 2510.14876.
- BADAS-3.0 official release: https://github.com/empiric-earth/badas3 (as named in the evaluation plan).
- Nexar dataset citation above.
