# BADAS-3.0 vs BADAS-Open: evaluation plan and teacher decision rule (4/12/2026)

Status: code written and committed, NOT run on a GPU. Everything marked U is unverified. Code: `eval/fcw/badas3/`.
Question: should a ViT-S be re-fine-tuned (kd_vn recipe) with BADAS-3.0 as teacher instead of BADAS-Open?

## 1. What is already verified (Mac, no GPU)

Their saved Kaggle single-window predictions (`results/predictions/risk/*kaggle_single_window*`, clip ids = our `solution.csv` ids, 0 missing)
re-scored with our rule (`fcw_student.official`: mean AP over the solution.csv groups, Public and Private apart). Our numbers equal their
`results/risk.json` to 4 digits for every model that file lists, so the harness and the id mapping are right.

| model (their saved run) | Public mAP | Private mAP |
|---|---|---|
| BADAS-3.0 | 0.9455 | 0.9532 |
| BADAS-2.0 (re-run) | 0.9397 | 0.9489 |
| BADAS-2.0 Flash | 0.9429 | 0.9382 |
| BADAS-2.0 | 0.9388 | 0.9418 |
| BADAS-2.0 Flash-Lite | 0.9351 | 0.9318 |
| BADAS-1.0 | 0.9221 | 0.9274 |
| Cosmos (BADAS FT) | 0.9016 | 0.8755 |
| Cosmos (vanilla) | 0.7225 | 0.6708 |
| Gemini (BADAS FT) | 0.7193 | 0.6970 |
| Qwen3-VL-2B | 0.7179 | 0.6978 |
| Gemini 2.5 Pro | 0.5439 | 0.5408 |

Our own runs (project table, not re-run here): A+ 0.911 / 0.903, BADAS-Open 0.908 / 0.900. BADAS-Open has no Kaggle file in their repo.
Read carefully: their BADAS-3.0 minus our BADAS-Open = +0.037 / +0.053 (two different harness runs: theirs squashes the original pixels to 256 with a 4-frame step at 30 fps; ours is our own run; the box run `nexar` below measures BADAS-3.0 with our harness). U: whether BADAS-3.0's training data touched the Nexar Kaggle
test clips. The README states no training-data list; BADAS-2.0/3.0 are Nexar products, so treat the Nexar test as possibly not held out and let VN decide.
Also verified: their `sliding` file cannot be scored by our single-window rule (their number uses another aggregation); only single-window is used.

## 2. Review of their code (what `trust_remote_code` or an import would execute)

Read: `modeling_badas3.py`, `configuration_badas3.py`, `processing_badas3.py`, `_cudnn.py`, `_streams.py`, `hazard.py`, `__init__.py`, and a grep over the whole
package. Findings:
- No network call in the inference path (model, config, processor, hazard). Hub access exists only where a model NAME (not a directory) is passed:
  `hf_hub_download(config.json)` in `modeling_badas3._is_badas31_checkpoint`, `pipeline.load`, `snapshot_download` in `modeling_badas31`, `bench/fetch.py`,
  `training/data/*`, and `torchvision` Mask R-CNN weights in `hazard.segment_hazard` (not needed for maps). With a local directory plus `HF_HUB_OFFLINE=1` none of them fires.
- Network + subprocess + `shutil.rmtree` + `urllib.request.urlopen` exist only in `eval/envs.py` and `eval/reproduce.py` (builds venvs, downloads datasets, runs gcloud). Never imported by inference; we do not import them.
- `os.execve` only in `_cudnn.reexec_without_foreign_cudnn`, and only for `python -m badas3...` when `LD_LIBRARY_PATH` carries a foreign cuDNN (re-runs the same command with that entry dropped). `import badas3` from a script only `ctypes.CDLL`-preloads the pip cuDNN. A script of ours is not `-m badas3`, so no re-exec.
- `_streams.py` reads `/proc/self/maps` (read only, for CUDA-graph capture). `torch.compile` only in `warmup()` (we do not call it).
- No `eval`/`exec`/`pickle`/`torch.load` in the model path (`torch.load(weights_only=True)` only in `motionstream.py`, not used). Weights are safetensors.
- Telemetry/analytics: none found by grep (`telemetry|analytics|posthog|sentry|wandb`). "Atlas" in the README is a marketing link (atlas.empiricearth.com with utm tags), not code.
- Not verifiable on the Mac: the files inside the HF snapshot. The README says same code as the repo. `audit_snapshot.py` (box, reads files only) byte-compares the snapshot's `.py` files with the clone and greps them for the same patterns. Run it first.
- Licence: code and weights Apache-2.0 (`LICENSE-WEIGHTS` is the same text). Distilling from it is permitted by that text; I am not a lawyer.
Our loader does not use `trust_remote_code`: it imports the vendored `badas3/` clone with the local weights, offline.

## 3. What BADAS-3.0 gives that BADAS-Open does not (from their code)
- Risk head = one learned query cross-attending over 2048 tokens (8 tubelets x 16x16), then MLP: `sigmoid(risk_logit)`, no temperature. BADAS-Open's own p is T=2-softened and its "map" is a pooled self-attention over 2560 tokens (512 predicted-future) – hence our gradient x activation map.
- Spatial map: `hazard.hazard_map` (attention, gradient x token, attention x gradient) over the model input = the WHOLE squashed 256 frame (no centre crop, so no crop remap; BADAS-Open's map needed `attn_to_14`). The gradient runs through the head only: milliseconds on top of the encoder pass.
  Their own check (80 DCA-Bench incidents on their data, risk>=0.5, n=59): peak on the hazard 76% (`gradient_x_token`), 71% (default), 47% (attention), 41% (Grad-CAM). Not our data.
- Cost (theirs, A100, batch 1, eager bf16): 121 ms/window (compiled 36 ms). Ours on a single GPU: not measured (U) -> `eval_badas3.py bench`.
- ~1B ViT-g (1408 wide, 40 layers); the 4 GB weights fit a 24 GB card in fp32 + bf16 autocast (their protocol) or bf16 (faster).

## 4. Experiments (box, one single GPU) and what each yields
All scripts: `eval/fcw/badas3/eval_badas3.py` (subcommands; each stops at `--max-min`, resumes). Exact commands are in the final report / commit message.
1. `audit_snapshot.py` (seconds).
2. `bench`: windows/s at batch 1/4/8/16 for `autocast` (their protocol) and `bf16` weights.
3. `nexar`: official 1344 clips, window rules "theirs" and "ours"; prints Public/Private mAP with our rule next to their 0.9455 / 0.9532. GATE 0.
4. `vn --parts val,test` (+ `open-from-teacher` for BADAS-Open from the existing `teacher_vn.npz`, `table` for the table). ~19.2k windows (upper bound, from the manifest on the local disk: val+test = 18 + 9 crash, 148 near-miss, 450 normal clips).
5. `maps`: the 8 demo clips x t = -0.5/-1/-1.5/-2 s, BADAS-3 16x16 + 14x14 + PNG, BADAS-Open gradmap beside it when `--open-dir` works.
6. Only if gates pass: `vn --parts train,val,test --maps-every 4` (teacher targets + gradmaps; ~47.7k windows upper bound for VN alone, Nexar train windows not counted: U).

## 5. Decision rule (parameters are proposals; they may be moved, but fix them BEFORE looking at the VN numbers)
Reference = BADAS-Open on the same clips, same windows (from `teacher_vn.npz`, p = BADAS-Open's own probability). VN test has only 9 crash and 74 near-miss clips, so crash-only numbers move by 11 pp per clip: use the 83-event numbers as primary.

BADAS-3.0 becomes the TEACHER for the risk targets (re-fine-tune the ViT-S on it) only if ALL hold:
- G0 pipeline: `nexar` window rule "theirs" lands within 0.01 of 0.9455 / 0.9532. Else stop: our loader/preprocessing is wrong, nothing else is interpretable.
- G1 Nexar: with the same rule on both, BADAS-3.0 >= BADAS-Open + 0.02 on Public AND Private (their repo suggests ~+0.04/+0.05, U).
- G2 VN primary: crash+near-miss recall at 1 false alert/h (threshold set on VN val normal driving) >= BADAS-Open's + 0.05 absolute, with median lead time not shorter by more than 0.2 s.
- G3 VN no regression: crash-vs-normal AP and crash-vs-(near-miss+normal) AP each >= BADAS-Open's - 0.02.
- G4 normals: share of VN val normal windows with p > 0.5 below BADAS-Open's. (BADAS-Open gives 0.96-0.98 on the first windows of a VN normal clip in `targets.jsonl` (one clip seen, not the whole file), and R3 needed the 0.2 ceiling; if BADAS-3.0 does not, the ceiling hack can go.)
- G5 cost: >= 3.5 windows/s measured on the single GPU (25k windows in <= 2 h; below that a teacher pass breaks the 1 h job rule unless split with `--max-min`/resume, which is allowed but costs the maintainer's time).
If G0-G1 pass but G2/G3 fail: keep BADAS-Open as teacher; BADAS-3.0 can still be used for the culprit map only (next rule). If G2 passes but G3 fails by more than 0.02: ask the maintainer, do not switch.

BADAS-3.0 becomes the source of the CULPRIT-HEAT labels only if, on VN test windows that have a hazard mask (the `ins` computation in `kdvn_badas.heat_stage`: share of the 14x14 map inside the labelled mask), the mean share of BADAS-3 `gradient_x_token` (time-mean, `to14`) is >= BADAS-Open's gradmap share + 0.05 absolute, AND its quiet-on-normals check (mean max-cell on VN normal windows) is not louder than BADAS-Open's. Visual check on the 8 demo clips must not contradict (maintainer looks). Needs `--maps-every 4` on parts val,test (cheap; the numbers come from `badas3_gradmap_vn.npz` and the mask loader already in `kdvn_badas.py`; the comparison script is NOT written yet, U).
Their 76% vs 41% (DCA-Bench) is a reason to test it, not evidence for us.

## 6. If the rule says yes: pipeline changes (kd_vn / R3 recipe: 0.4 BCE + 0.6 T^2 KL to the teacher at T=4)
1. Teacher pass: replace `kdvn_badas.load_teacher/teacher_prep/hook_teacher/teacher_batch` by `eval_badas3.Scorer` (input = 256 squash of the ORIGINAL pixels, not the 224 cache; U whether upsampling the 224 cache would cost accuracy). Output `teacher_badas3_vn.npz` (keys `id|0|end`, `logit`, `p`) = the `teacher_vn.npz` layout; Nexar-train windows need a `nexar-train` command (not written; add if go).
2. Logit scale: BADAS-Open's stored logit is (l1-l0)/2 (T=2); BADAS-3's is the raw risk logit. The KL at T=4 acts on logits, so BADAS-3 targets are twice as sharp for the same probability. Decide the scale once (use the raw logit, or halve it for continuity) and report it; do not mix.
3. Ceilings (`CEIL` normal 0.2 / near-miss 0.6, `NM_HARD`): recompute from BADAS-3's own VN distribution; drop the normal ceiling if G4 shows it is unnecessary.
4. Attention distillation (R3 term): the target becomes BADAS-3's head attention (`att`, B x 8 x 16 x 16, whole frame, time-mean) resampled with `to14`, not the Open pooler map through `attn_to_14`. The R3 probe (one query, multi-head attention over the tokens) mirrors their head design, which makes this a closer match than before.
5. Heat/culprit labels: replace `kdvn_badas.gradmap` (BADAS-Open gradient x activation) by `Scorer.maps` gradient x token (time-mean, raw 16x16, saved as `badas3_gradmap_vn.npz`) and `attn_to_14` by `to14` wherever `gradmap_full.py` / `heat_stage` call it. `gradmap_full.py` is not in this checkout (U): only the call sites in `kdvn_badas.py` were read.
6. Keep the label rule, window ends, epoch selection (best mean of Nexar val mAP and VN val mAP), and the same `table` for the before/after.
7. Gate before spending GPU hours on the student: `audit` of the teacher-target file (distribution per class, fraction above 0.9 on VN normals) by the maintainer.

## 7. Unverified (U)
- Everything the box scripts compute (nothing run). Model load path (`BADAS3Model.from_pretrained(local_files_only=True)`, transformers >= 4.53 with `VJEPA2Encoder`) is read, not executed.
- Their `kaggle_single_window` run was not a leakage-free test of generalisation (training data not stated).
- BADAS-Open directory layout for `maps --open-dir` (`<dir>/src`, `<dir>/weights/badas_open.pth`) is assumed from `kdvn_badas.load_teacher`; the box says `./work/models/badas_open`.
- Windows per second and total time on the single GPU; Nexar-train window count for the teacher pass.
- That the 2s window / 16 frames at 8 fps squash at 256 is all the preprocessing (read from `processing_badas3.py`, `risk.py`; `config.json` of the snapshot is not on the Mac).
