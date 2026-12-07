# BADAS-3.0 on Vietnamese dashcam clips

An evaluation of the open BADAS-3.0 collision-anticipation model (Empiric Earth, Apache-2.0, a ~1B-parameter V-JEPA ViT-g video model) as a possible teacher for a small phone-sized student. On Nexar's own test set it scored as advertised (our reproduction: 0.947 public / 0.954 private mAP, from the author's notes, unverified here). On Vietnamese crash-versus-normal clips it was weak: average precision 0.573, below BADAS-Open (0.642) and far below our fine-tuned student R3 (0.910). It therefore failed the rule set in advance for becoming the teacher, and the planned distillation into a ViT-S was not carried through. This repo holds the evaluation scripts, the decision rule written before looking at the Vietnamese numbers, and an honest account of which numbers are backed by files. No BADAS-3.0 weights or code are included.

## Demo

No video. The Vietnamese test clips are third-party footage and cannot be republished. The chart below is rendered from the three numbers in the table; two of them are marked unverified.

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

```bash
pip install -r requirements.txt
git clone https://github.com/empiric-earth/badas3 badas3_repo     # official code (Apache-2.0)
# weights: download from the official release into ./work/models/badas3

export PYTHONPATH=../vietnam-collision-finetune/src/fcw
python src/badas3_eval/score_saved_predictions.py --repo badas3_repo --solution data/nexar-test/solution.csv
python src/badas3_eval/audit_snapshot.py --snapshot work/models/badas3 --repo badas3_repo
python src/badas3_eval/eval_badas3.py nexar --help      # GPU needed
python src/badas3_eval/eval_badas3.py vn --help
```

The default paths inside the scripts were rewritten to `./work/...` and `./data/...` and have not been re-run since.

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
