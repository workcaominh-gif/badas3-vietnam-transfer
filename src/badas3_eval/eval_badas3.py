"""BADAS-3.0 (empiricearth/badas-3.0, ~1B ViT-g V-JEPA, Apache-2.0) against BADAS-Open on OUR evaluations. BOX SCRIPT (one single GPU).
Nothing here was run when it was written (Mac, no GPU, model not loaded): see docs/eval_plan.md.

Offline by construction: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set before any import, the model is loaded from a local
directory with the vendored `badas3` package (a clone of github.com/empiric-earth/badas3 @ 05344af, release 3.14.19), never with
trust_remote_code. Weights: safetensors (no pickle). The risk path is the benchmark's own (badas3/eval/tasks/risk.py RiskScorer):
frames squashed straight to 256 x 256 with cv2 INTER_AREA from the ORIGINAL pixels, x/255, ImageNet mean/std, encoder under bf16
autocast on fp32 weights, risk head fp32 on the fp32 tokens, p = sigmoid(logit) (no temperature; BADAS-Open's p is T = 2 softened).

Subcommands
  nexar     official Nexar test (1344 clips) -> public/private mAP with OUR rule (fcw_student.official, Nexar's evaluate_submission),
            two window rules: "theirs" (their single_window: step back max(1, round(fps/8)) source frames) and "ours" (decode_rgb:
            round(last - k*fps/8)); reproduces results/risk.json (Public 0.9455 / Private 0.9532, kaggle_single_window) if all is right
  vn        VN clips (manifest.jsonl) of the chosen parts -> scores_BADAS-3.0.npz in the SAME format as kdvn_badas_2026-11-30/
            scores_*.npz ({clip id: (2, n): seconds before the event / clip end, risk}); window ends exactly as vn_finetune.score_clips
            (event clips every frame = 0.125 s, normal clips every 2nd frame = 0.25 s); + windows_BADAS-3.0.json (clip -> end frames),
            teacher_badas3_vn.npz (keys "id|0|end", logit, p: the teacher-npz layout), optional 16x16 gradient maps (--maps-every)
  maps      culprit-demo clips: BADAS-3 maps (head attention, gradient x token, attention x gradient) as raw 16x16 + 14x14 + PNG, and
            BADAS-Open's gradmap (kdvn_badas.gradmap recipe) beside it when --open-dir is given
  bench     windows/s of the backbone on this GPU (autocast-fp32-weights vs bf16 weights, batch 1..16)
  open-from-teacher   BADAS-Open scores in the same npz format from teacher_vn.npz (p = softmax(z / 2)[1], BADAS-Open's own probability)
  table     CPU only: the VN table (crash-vs-normal AP, crash-vs-(near-miss+normal) AP, near-miss peaks below danger, crash recall at
            0.5 / 1 / 2 false alerts per hour with lead time) for any number of score files, by the existing kdvn_badas / vn_finetune code
Every command stops at --max-min (exit 3) and the long ones resume from their partial file when run again.
"""
import os

for _k, _v in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("HF_HUB_DISABLE_TELEMETRY", "1"), ("DO_NOT_TRACK", "1")):
    os.environ.setdefault(_k, _v)

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))  # score_saved_predictions; eval/fcw (vn_finetune, kdvn_badas)

FPS, FRAMES = 8, 16
MODEL, REPO = "./work/models/badas3", "./work/badas3"
VN_DIR, NEXAR_TEST, NEXAR_TRAIN = "./work/data/vn/vn-finetune", "./work/data/nexar-test", "./work/data/nexar/train"
OUT = "./work/scores/badas3"
NAME = "BADAS-3.0"
THEIR_REPORTED = {"Public": 0.9455, "Private": 0.9532}  # badas3 results/risk.json, BADAS-3.0, kaggle_single_window, mean_ap per group
DEMO = ["vn_Z1TcuAcGpIU_s0036", "vn_R58DpLmh0kk_s0004", "vn_Ox9RCA66ftI_s0009", "vn_K9zJSAPS7MA_s0013", "vn_Ox9RCA66ftI_s0003",
        "vn_2BzTHug3Yo8_s0003", "nexar:00042", "nexar:00795"]


class Deadline:
    def __init__(self, minutes): self.t = time.time() + 60 * minutes if minutes else None
    def hit(self): return self.t is not None and time.time() > self.t


# ----------------------------------------------------------------------------- frames (cv2, numpy)

def squash(frame_bgr, size):
    import cv2
    return cv2.cvtColor(cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def decode_ours(path, end, n, size):
    """fcw_student.decode_rgb, line for line, with `size` instead of 224 (end: seconds, or None = the end of the video).
    -> (frames uint8 m x size x size x 3, seconds before the clip's end) or None."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last = total - 1 if end is None else max(0, min(total - 1, int(round(end * fps))))
    want = sorted({int(round(last - k * fps / FPS)) for k in range(n) if last - k * fps / FPS >= 0})
    if len(want) < FRAMES:
        cap.release(); return None
    wanted, frames, times = set(want), [], []
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    at = want[0]
    while at <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if at in wanted:
            frames.append(squash(frame, size)); times.append((at - last) / fps)
        at += 1
    cap.release()
    return None if len(frames) < FRAMES else (np.stack(frames), times)


def single_window(n_frames, fps):
    """badas3.eval.tasks.risk.single_window: the last 16 frames, stepping back max(1, round(fps / 8)) from the final frame."""
    step = max(1, round(fps / FPS))
    return [max(0, n_frames - 1 - i * step) for i in range(FRAMES)][::-1]


def decode_theirs(path, size=256):
    """Their Kaggle single window: decode every frame sequentially, keep the tail, squash only the 16 used (INTER_AREA is per frame,
    so identical to squashing all). -> uint8 16 x size x size x 3 or None."""
    import cv2
    from collections import deque
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / FPS)); keep = (FRAMES - 1) * step + 1
    tail, n = deque(maxlen=keep), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        tail.append(f); n += 1
    cap.release()
    if n < 2:
        return None
    idx = single_window(n, fps); base = n - len(tail)
    return np.stack([squash(tail[i - base], size) for i in idx])


# ----------------------------------------------------------------------------- model

class Scorer:
    """BADAS-3.0 risk. mode "autocast": fp32 weights + bf16 autocast (the benchmark's); "bf16": encoder weights in bf16, no autocast
    (faster, 1/2 the memory; risk head stays fp32 and is fed the fp32 tokens)."""

    def __init__(self, a):
        sys.path.insert(0, a.repo)
        import torch
        self.torch = torch
        from badas3.modeling_badas3 import BADAS3Model  # imports the vendored package; no network, no trust_remote_code
        m = BADAS3Model.from_pretrained(a.model, local_files_only=True)
        self.dev = torch.device(a.device)
        m = m.float().eval()
        if a.mode == "bf16":
            m.encoder.to(self.dev, torch.bfloat16)
            for n_, mod in m.named_children():
                if n_ != "encoder":
                    mod.to(self.dev)
        else:
            m.to(self.dev)
        self.m, self.mode = m, a.mode
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1, 1)
        print(f"loaded {a.model} mode={a.mode} params={sum(p.numel() for p in m.parameters()) / 1e9:.2f}B "
              f"cfg: frames={m.config.num_frames} fps={m.config.fps} size={m.config.image_size} resize={m.config.resize_mode}", flush=True)
        assert (m.config.num_frames, m.config.fps, m.config.image_size, m.config.resize_mode) == (16, 8.0, 256, "squash_area")

    def tokens(self, x_uint8):  # uint8 B x 16 x 256 x 256 x 3 (numpy) -> fp32 tokens B x 2048 x 1408
        torch = self.torch
        v = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(self.dev).permute(0, 4, 1, 2, 3).float().div_(255.0)
        v = (v - self.mean) / self.std
        with torch.inference_mode():
            if self.mode == "bf16":
                return self.m.encode(v.to(torch.bfloat16)).float()
            with torch.autocast(self.dev.type, dtype=torch.bfloat16):
                return self.m.encode(v).float()

    def logits(self, tok):
        with self.torch.inference_mode():
            return self.m.risk_head(tok).float()

    def maps(self, tok):
        """(attention, gradient x token, risk) each B x 8 x 16 x 16 (+ B): the repo's own hazard._head_maps. Gradient flows through the risk
        head only (tokens detached), as BADAS-Open's gradmap does."""
        from badas3.hazard import _head_maps
        att, gxt, risk = _head_maps(self.m, tok)
        return att.cpu().numpy(), gxt.cpu().numpy(), risk.cpu().numpy()


def to14(m16):
    """BADAS-3's 16 x 16 map covers the WHOLE squashed frame (no crop, unlike BADAS-Open's centre crop of a 292 resize): 14 x 14 over the
    whole frame by area pooling; sums to 1. Same frame convention as kdvn_badas.attn_to_14's output."""
    import torch, torch.nn.functional as F
    a = torch.as_tensor(np.asarray(m16, np.float32)).clamp_min(0)[None, None]
    m = F.adaptive_avg_pool2d(a, 14)[0, 0]
    return (m / m.sum().clamp_min(1e-9)).numpy().astype(np.float32)


# ----------------------------------------------------------------------------- nexar

def nexar_paths(root):
    out = {}
    for part in ("test-public", "test-private"):
        for p in sorted((Path(root) / part).glob("*/*.mp4")):
            out[p.stem] = p
    return out


def cmd_nexar(a):
    import pandas as pd
    from score_saved_predictions import official
    sol = pd.read_csv(Path(a.test_dir) / "solution.csv")
    paths = nexar_paths(a.test_dir)
    missing = [f"{int(i):05d}" for i in sol.id if f"{int(i):05d}" not in paths]
    print(f"{len(paths)} test clips, {len(missing)} of solution.csv missing on disk", flush=True)
    assert not missing, missing[:5]
    sc, dl = Scorer(a), Deadline(a.max_min)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = sorted(paths)[: a.limit or None]
    res = {"theirs": {}, "ours": {}}
    pf = out / "nexar_partial.json"
    if pf.exists():
        res = json.loads(pf.read_text()); print("resumed", {k: len(v) for k, v in res.items()}, flush=True)
    t0, B = time.time(), a.batch
    todo = [i for i in ids if i not in res["theirs"] or i not in res["ours"]]
    for s in range(0, len(todo), B):
        part = todo[s:s + B]
        th, ou = [], []
        for i in part:
            w = decode_theirs(paths[i]); d = decode_ours(paths[i], None, 24, 256)
            th.append(w); ou.append(None if d is None else d[0][-FRAMES:])
        for key, ws in (("theirs", th), ("ours", ou)):
            ok = [(i, w) for i, w in zip(part, ws) if w is not None]
            if ok:
                lg = sc.logits(sc.tokens(np.stack([w for _, w in ok]))).cpu().numpy()
                for (i, _), l in zip(ok, lg):
                    res[key][i] = float(1 / (1 + math.exp(-l)))
        if (s // B) % 10 == 0:
            pf.write_text(json.dumps(res)); print(f"nexar {s + len(part)}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
        if dl.hit():
            pf.write_text(json.dumps(res)); print("MAX-MIN reached; rerun to resume"); sys.exit(3)
    pf.write_text(json.dumps(res))
    summary = {}
    for key in ("theirs", "ours"):
        json.dump(res[key], open(out / f"nexar_scores_{key}.json", "w"))
        o = official(res[key], sol); summary[key] = o
        print(f"NEXAR official test, window rule '{key}': Public mAP {o['Public']['mAP']:.4f}  Private mAP {o['Private']['mAP']:.4f}  "
              f"allAP {o['all_AP']:.4f} allAUC {o['all_AUC']:.4f} missing {o['missing']}", flush=True)
    print(f"their reported (results/risk.json): Public {THEIR_REPORTED['Public']}  Private {THEIR_REPORTED['Private']}")
    json.dump(summary, open(out / "nexar_official.json", "w"), indent=1)
    # a few seconds of bookkeeping for the audit: the file the box ran, the scores' mean
    print("NEXAR DONE", flush=True)


# ----------------------------------------------------------------------------- vn

def read_manifest(vn_dir):
    return [json.loads(l) for l in (Path(vn_dir) / "manifest.jsonl").read_text().splitlines() if l.strip()]


def vn_clips(vn_dir, parts, min_conf=0.5):
    """The clips the existing eval scores: usable rows, events labelled below min_conf left out (vn_finetune.with_labels), parts as asked."""
    out = []
    for m in read_manifest(vn_dir):
        if not int(m["usable"]) or m["split"] not in parts:
            continue
        conf = m["confidence"] if m["confidence"] not in ("", None) else None
        if m["class"] != "normal" and conf is not None and conf < min_conf:
            continue
        out.append(dict(id=m["clip"], cls=m["class"], part=m["split"], path=str(Path(vn_dir) / m["file"]),
                        end=None if m["class"] == "normal" else float(m["event_time"]), n=40 if m["class"] != "normal" else 80,
                        source_kind=m["source_kind"], foreign=int(m.get("foreign") or 0), confidence=conf))
    return out


def window_ends(n_frames, cls):
    """vn_finetune.score_clips: every frame of an event clip, every 2nd frame of a normal clip (last frame always included)."""
    return list(range(n_frames - 1, FRAMES - 2, -(1 if cls != "normal" else 2)))[::-1]


def windows_of(frames, ends):
    return np.stack([frames[[max(0, e - FRAMES + 1 + j) for j in range(FRAMES)]] for e in ends])


def cmd_vn(a):
    clips = vn_clips(a.vn_dir, set(a.parts.split(",")))
    print(f"{len(clips)} VN clips in parts {a.parts}: " + str({k: sum(c['cls'] == k for c in clips) for k in ('crash', 'near_miss', 'normal')}), flush=True)
    sc, dl = Scorer(a), Deadline(a.max_min)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pf = out / "vn_partial.npz"
    done = {}
    if pf.exists():
        z = np.load(pf); done = {k: z[k] for k in z.files if not k.startswith("map|")}; print("resumed", len(done), "clips", flush=True)
    maps = {}
    if a.maps_every and (out / "vn_maps_partial.npz").exists():
        z = np.load(out / "vn_maps_partial.npz"); maps = {k: z[k] for k in z.files}
    t0, gpu_t, n_win, B = time.time(), 0.0, 0, a.batch
    for ci, c in enumerate(clips):
        if c["id"] in done:
            continue
        d = decode_ours(c["path"], c["end"], c["n"], 256)
        if d is None:
            print("skip (too short)", c["id"], flush=True); continue
        frames, times = d
        ends = window_ends(len(frames), c["cls"])
        tg = time.time(); lg = []
        for s in range(0, len(ends), B):
            tok = sc.tokens(windows_of(frames, ends[s:s + B]))
            lg.append(sc.logits(tok).cpu().numpy())
            if a.maps_every and c["cls"] != "normal":
                sel = [j for j, e in enumerate(ends[s:s + B]) if (len(frames) - 1 - e) % a.maps_every == 0]
                if sel:
                    _, gxt, _ = sc.maps(tok[sel])
                    for j, g in zip(sel, gxt):
                        maps[f"{c['id']}|0|{ends[s + j]}"] = g.mean(0).astype(np.float16)  # time-mean gradient x token, raw (as badas_gradmap_vn.npz)
        gpu_t += time.time() - tg; n_win += len(ends)
        lg = np.concatenate(lg)
        done[c["id"]] = np.stack([np.asarray(times, np.float64)[ends], lg.astype(np.float64), np.asarray(ends, np.float64)])  # t, logit, end
        if ci % 25 == 0 or dl.hit():
            np.savez(pf, **done)
            if maps: np.savez(out / "vn_maps_partial.npz", **maps)
            print(f"vn {ci + 1}/{len(clips)} clips, {n_win} windows, {n_win / max(gpu_t, 1e-9):.1f} win/s (gpu part) {(time.time() - t0) / 60:.1f} min", flush=True)
        if dl.hit():
            print("MAX-MIN reached; rerun the same command to resume"); sys.exit(3)
    np.savez(pf, **done)
    sig = lambda x: 1 / (1 + np.exp(-x))
    np.savez_compressed(out / f"scores_{NAME}.npz", **{k: np.stack([v[0], sig(v[1])]) for k, v in done.items()})
    json.dump({k: v[2].astype(int).tolist() for k, v in done.items()}, open(out / f"windows_{NAME}.json", "w"))
    keys = [f"{k}|0|{int(e)}" for k, v in done.items() for e in v[2]]
    lgs = np.concatenate([v[1] for v in done.values()]); ts = np.concatenate([v[0] for v in done.values()])
    np.savez_compressed(out / "teacher_badas3_vn.npz", keys=np.array(keys), logit=lgs.astype(np.float32), p=sig(lgs).astype(np.float32), t=ts.astype(np.float32))
    if maps:
        np.savez(out / "badas3_gradmap_vn.npz", keys=np.array(list(maps)), maps=np.stack(list(maps.values())))
    info = dict(mode=a.mode, clips=len(done), windows=n_win, gpu_windows_per_s=n_win / max(gpu_t, 1e-9), minutes=(time.time() - t0) / 60, parts=a.parts)
    json.dump(info, open(out / "vn_run_info.json", "w"), indent=1); print("VN DONE", info, flush=True)


# ----------------------------------------------------------------------------- open-from-teacher

def cmd_open(a):
    z = np.load(a.teacher); idx = {k: i for i, k in enumerate(z["keys"])}; p = z["p"]
    ends = json.load(open(a.windows)); mine = np.load(a.scores)
    out, miss = {}, 0
    for cid, es in ends.items():
        v = [idx.get(f"{cid}|0|{e}") for e in es]
        if any(i is None for i in v):
            miss += 1; continue
        out[cid] = np.stack([mine[cid][0], p[v].astype(np.float64)])
    np.savez_compressed(a.out, **out)
    print(f"BADAS-Open scores for {len(out)} clips written to {a.out}; {miss} clips had windows missing in teacher_vn.npz (dropped)")


# ----------------------------------------------------------------------------- table (CPU)

def load_scores(path, by_part):
    """{clip id: (times, risks)} split by part. r3_val_test_scores.npz keys carry 'val_' / 'test_' prefixes; other files go by manifest part."""
    z = np.load(path); out = {"val": {}, "test": {}, "train": {}}
    for k in z.files:
        pre = next((p for p in ("val", "test", "train") if k.startswith(p + "_")), None)
        cid = k[len(pre) + 1:] if pre else k
        part = pre or by_part.get(cid)
        if part: out[part][cid] = (z[k][0], z[k][1])
    return out


def cmd_table(a):
    import kdvn_badas as K, vn_finetune as vf
    clips = {c["id"]: c for c in vn_clips(a.vn_dir, {"train", "val", "test"})}
    by_part = {i: c["part"] for i, c in clips.items()}
    res = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        s = load_scores(path.split(",")[0], by_part)
        if "," in path:  # NAME=test.npz,val.npz
            s["val"].update(load_scores(path.split(",")[1], by_part)["val"])
        vc = [c for c in clips.values() if c["part"] == "val" and not c["foreign"]]
        tc = [c for c in clips.values() if c["part"] == "test" and not c["foreign"]]
        r = dict(vn=vf.vn_metrics(s["test"], tc))
        if s["val"] and any(c["cls"] == "normal" and c["id"] in s["val"] for c in vc):
            thr, hours = K.fa_threshold_table(s["val"], vc)
            r["thresholds_at_fa_per_h"], r["val_normal_hours"] = thr, hours
            r["recall"] = {str(b): dict(crash=K.event_recall(s["test"], tc, ("crash",), t), crash_and_near_miss=K.event_recall(s["test"], tc, ("crash", "near_miss"), t),
                                        near_miss=K.event_recall(s["test"], tc, ("near_miss",), t)) for b, t in thr.items()}
        else:
            r["note"] = "no val scores for this model: FA-budget thresholds and recall@FA not computed"
        r["peaks"] = {str(l): K.separation_peaks(s["test"], tc, l) for l in (0.9, 0.971)}
        r["jumpiness"] = K.jumpiness(s["test"], tc)
        res[name] = r
    json.dump(res, open(a.out, "w"), indent=1)
    f = lambda x, d=3: "n/a" if x is None else f"{x:.{d}f}"
    cols = ["model", "crash-v-normal AP", "crash-v-(nm+normal) AP", "(crash+nm)-v-normal AP", "nm peak<0.9", "recall@0.5FA/h (lead s)", "@1", "@2", "crash@1"]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for n, r in res.items():
        v = r["vn"]; rc = r.get("recall", {})
        g = lambda b, k="crash_and_near_miss": "n/a" if b not in rc else f"{f(rc[b][k]['recall'], 2)} ({f(rc[b][k]['lead_median_s'], 2)})"
        print(f"| {n} | {f(v['crash_vs_normal']['AP'])} | {f(v['crash_vs_near_miss_or_normal']['AP'])} | {f(v['crash_or_near_miss_vs_normal']['AP'])} | "
              f"{f(r['peaks']['0.9']['near_miss']['peak_below_level'], 2)} | {g('0.5')} | {g('1.0')} | {g('2.0')} | {g('1.0', 'crash')} |")
    print("(recall cells = crash+near-miss events caught at the threshold giving that many false alerts/h on VN val normal driving, median lead s; last column = crash only at 1 FA/h)")


# ----------------------------------------------------------------------------- bench

def cmd_bench(a):
    import torch
    res = {}
    for mode in a.modes.split(","):
        a.mode = mode; sc = Scorer(a); res[mode] = {}
        for b in (1, 4, 8, 16):
            x = (np.random.RandomState(0).rand(b, 16, 256, 256, 3) * 255).astype(np.uint8)
            try:
                for _ in range(2): sc.logits(sc.tokens(x))
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
                for _ in range(a.iters): sc.logits(sc.tokens(x))
                torch.cuda.synchronize(); dt = (time.time() - t) / a.iters
                res[mode][b] = dict(ms_per_batch=dt * 1e3, windows_per_s=b / dt, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            except torch.cuda.OutOfMemoryError:
                res[mode][b] = "OOM"; torch.cuda.empty_cache()
            print(mode, b, res[mode][b], flush=True)
        del sc; torch.cuda.empty_cache()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, res=res), open(Path(a.out) / "bench.json", "w"), indent=1)
    print("BENCH DONE (their A100 numbers, eager bf16 batch 1: 121 ms/window; compiled 36 ms)")


# ----------------------------------------------------------------------------- maps (culprit demo)

def find_demo(cid, vn_dir, nexar_train, nexar_test):
    """-> [(tag, path, event seconds or None)]"""
    if not cid.startswith("nexar:"):
        m = {r["clip"]: r for r in read_manifest(vn_dir)}.get(cid)
        return [(cid, str(Path(vn_dir) / m["file"]), None if m["class"] == "normal" else float(m["event_time"]))] if m else []
    i = cid.split(":")[1].zfill(5); out = []
    for p in Path(nexar_test).glob(f"*/*/{i}.mp4"):
        out.append((f"nexar_test_{i}", str(p), None))
    for p in Path(nexar_train).glob(f"*/{i}.mp4"):
        ev = None
        meta = p.parent / "metadata.csv"
        if meta.exists():
            import pandas as pd
            d = pd.read_csv(meta); col = "file_name" if "file_name" in d.columns else d.columns[0]
            r = d[d[col].astype(str).str.replace(".mp4", "", regex=False) == i]
            if len(r) and "time_of_event" in r and r.time_of_event.notna().any(): ev = float(r.time_of_event.iloc[0])
        out.append((f"nexar_train_{i}", str(p), ev))
    return out


def open_loader(d):
    sys.path.insert(0, f"{d}/src")
    from models.vjepa import VJEPAModel
    t = VJEPAModel(model_name="facebook/vjepa2-vitl-fpc16-256-ssv2", checkpoint_path=f"{d}/weights/badas_open.pth",
                   frame_count=16, img_size=224, target_fps=8.0, use_sliding_window=False)
    t.load()
    return t.model.eval()


def open_gradmap(tnet, x224):
    """kdvn_badas.gradmap recipe for one window batch: gradient x activation on the present patch tokens of BADAS-Open, positive part,
    mean over the 8 time steps -> 16 x 16 (raw), plus BADAS-Open's own probability (T = 2). BADAS-Open input = 224 squash -> 292 resize,
    centre crop 256 (kdvn_badas.teacher_prep)."""
    import torch, torch.nn.functional as F
    dev = next(tnet.parameters()).device
    for p in tnet.parameters(): p.requires_grad_(False)
    M = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1); Sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
    x = torch.from_numpy(x224).to(dev); b, t = x.shape[:2]
    x = x.permute(0, 1, 4, 2, 3).reshape(b * t, 3, 224, 224).float() / 255
    x = F.interpolate(x, size=(292, 292), mode="bilinear", antialias=True, align_corners=False)[:, :, 18:274, 18:274]
    x = (x.reshape(b, t, 3, 256, 256) - M) / Sd
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        f = tnet._extract_video_features(x)
    f = f.detach().float().requires_grad_(True); h = f
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if tnet.has_predictor and tnet.use_future_prediction:
            h = tnet._combine_present_and_future(f, tnet._predict_future_features(f))
        z = tnet.classifier(tnet._apply_temporal_processing(h)).float()
    g, = torch.autograd.grad(z[:, 1].sum(), f)
    cam = torch.relu((g * f).sum(-1)).reshape(b, 8, 16, 16).mean(1)
    return cam.detach().cpu().numpy(), torch.softmax(z.detach() / 2.0, 1)[:, 1].cpu().numpy()


def cmd_maps(a):
    import cv2
    sc = Scorer(a); tnet = None
    if a.open_dir:
        try:
            tnet = open_loader(a.open_dir)
        except Exception as e:  # layout of the BADAS-Open dir is assumed (<dir>/src, <dir>/weights/badas_open.pth): say so and go on
            print("BADAS-Open not loaded, BADAS-3 maps only:", repr(e), flush=True)
    out = Path(a.out) / "maps"; out.mkdir(parents=True, exist_ok=True)
    store, index = {}, []
    ids = a.clips or DEMO
    for cid in ids:
        found = find_demo(cid, a.vn_dir, a.nexar_train, a.nexar_test)
        if not found: print("NOT FOUND", cid, flush=True); continue
        for tag, path, ev in found:
            d256 = decode_ours(path, ev, 40, 256)
            d224 = decode_ours(path, ev, 40, 224)
            if d256 is None or d224 is None: print("too short", tag); continue
            f256, ts = d256; f224, _ = d224
            for tb in a.times:  # seconds before the event (or the clip end)
                e = int(np.argmin(np.abs(np.asarray(ts) - tb)))
                if e < FRAMES - 1: continue
                w = windows_of(f256, [e]); tok = sc.tokens(w)
                att, gxt, risk = sc.maps(tok)
                rec = dict(clip=tag, t=float(ts[e]), end=e, badas3_risk=float(risk[0]))
                m_ax = (att * gxt)[0][-1]; m_ax = m_ax / max(m_ax.sum(), 1e-12)  # hazard.py default: newest tubelet, attention x gradient
                m_g = gxt[0].mean(0)  # time-mean gradient x token = the BADAS-Open gradmap analogue
                m_a = att[0][-1]
                key = f"{tag}|{ts[e]:.3f}"
                store.update({f"{key}|b3_gxt16": m_g, f"{key}|b3_attxgrad_newest16": m_ax, f"{key}|b3_attention_newest16": m_a, f"{key}|b3_gxt14": to14(m_g)})
                panels = [cv2.cvtColor(f224[e], cv2.COLOR_RGB2BGR)]
                def overlay(m14, label):
                    u = cv2.resize(m14 / max(float(m14.max()), 1e-12), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1)
                    heat = cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    o = cv2.addWeighted(panels[0], 0.5, heat, 0.5, 0)
                    cv2.putText(o, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1); return o
                panels.append(overlay(to14(m_g), f"BADAS-3 g*x p={rec['badas3_risk']:.2f}"))
                panels.append(overlay(to14(m_ax), "BADAS-3 att*grad newest"))
                if tnet is not None:
                    cam, po = open_gradmap(tnet, f224[windows_ix(e)][None])
                    import kdvn_badas as K
                    o14 = K.attn_to_14(cam[0]); store[f"{key}|open_gradmap16"] = cam[0]; store[f"{key}|open_gradmap14"] = o14
                    rec["open_p"] = float(po[0]); panels.append(overlay(o14, f"BADAS-Open gradmap p={po[0]:.2f}"))
                cv2.imwrite(str(out / f"{tag}_t{ts[e]:+.2f}.png"), cv2.resize(np.hstack(panels), None, fx=2, fy=2))
                index.append(rec); print(rec, flush=True)
    np.savez(out / "demo_maps.npz", **{k: np.asarray(v, np.float32) for k, v in store.items()})
    json.dump(index, open(out / "index.json", "w"), indent=1); print("MAPS DONE", len(index))


def windows_ix(e): return [max(0, e - FRAMES + 1 + j) for j in range(FRAMES)]


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["nexar", "vn", "maps", "bench", "open-from-teacher", "table"])
    p.add_argument("--model", default=MODEL); p.add_argument("--repo", default=REPO, help="clone of github.com/empiric-earth/badas3")
    p.add_argument("--device", default="cuda:0"); p.add_argument("--mode", default="autocast", choices=["autocast", "bf16"])
    p.add_argument("--batch", type=int, default=8); p.add_argument("--max-min", type=float, default=0); p.add_argument("--out", default=OUT)
    p.add_argument("--test-dir", default=NEXAR_TEST); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--vn-dir", default=VN_DIR); p.add_argument("--parts", default="val,test", help="comma list of train,val,test")
    p.add_argument("--maps-every", type=int, default=0, help="vn: also keep the 16x16 gradient map of every Nth window of crash / near-miss clips")
    p.add_argument("--nexar-train", default=NEXAR_TRAIN); p.add_argument("--nexar-test", default=NEXAR_TEST)
    p.add_argument("--clips", nargs="*", default=None); p.add_argument("--times", nargs="*", type=float, default=[-0.5, -1.0, -1.5, -2.0])
    p.add_argument("--open-dir", default="", help="maps: BADAS-Open dir with src/ and weights/badas_open.pth (layout assumed)")
    p.add_argument("--modes", default="autocast,bf16"); p.add_argument("--iters", type=int, default=10)
    p.add_argument("--teacher", default=""); p.add_argument("--windows", default=""); p.add_argument("--scores", default="")
    p.add_argument("--model-score", dest="model_score", action="append", default=[])
    a = p.parse_args()
    if a.cmd == "table":
        a.model = a.model_score
        if a.out == OUT: a.out = "vn_table.json"
        return cmd_table(a)
    if a.cmd == "open-from-teacher":
        if a.out == OUT: a.out = "scores_BADAS-Open.npz"
        return cmd_open(a)
    {"nexar": cmd_nexar, "vn": cmd_vn, "maps": cmd_maps, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
