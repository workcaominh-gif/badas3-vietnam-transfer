"""BADAS-3.0 as a LABELLER (BOX SCRIPT, one single GPU): run it over our training windows and save its risk / ego / trajectory outputs
as training labels for R6. Not run when written (Mac, no GPU): use --sanity first. Loading + preprocessing are eval_badas3.Scorer
and decode_ours, unchanged (offline, vendored badas3 package @3.14.19, 16 frames @ 8 fps squashed to 256 x 256 INTER_AREA, ImageNet
norm, encoder under bf16 autocast on fp32 weights, heads fp32).

Sources (each becomes one split, one .npz + one index jsonl):
  vn_<part>     VN mp4s of manifest.jsonl (parts train,val,test), from --vn-dir (default: ./work/data/vn-orig if it has manifest.jsonl,
                else ./work/data/vn-finetune = the 224 px copies; the choice is printed and stored in every index row as "src").
                Frames: eval_badas3.decode_ours (same 8 fps grid, 40 frames event clips / 80 normal), clips with low-confidence events KEPT
                (--min-conf 0 default; the training rule is 0.5, filter on the index's "confidence" column).
  nexar_<part>  the Nexar frame cache (--nexar-dir: <part>_*.json + .npy, uint8 n x 224 x 224 x 3 RGB at 8 fps, as fcw_student.load_cache);
                224 -> 256 resize (INTER_LINEAR; the originals are NOT available there: src = "cache224"). Parts: train,val.
Windows: the 16 frames ending at frame e, e = n-1, n-1-stride, ... >= 15 (fastvit_student.window_ends; stride 2 = 0.25 s default), so
keys "id|0|e" line up with fastvit_teacher_scores / kd teacher npz files.

Per window (float16 unless noted), arrays in <out>/<split>.npz, row i = line i of <split>_index.jsonl:
  risk_logit f32, risk_prob f32     the risk head (video only; ONE scalar per window; no multi-horizon / per-path risk exists in BADAS-3)
  speed_mps f32                     the speed head (exp(raw)-0.1); README: under-reads some cameras (~0.76 on Waymo). RAW, no correction
  traj_xy      (6,64,2)             metres, x forward / y left, dt 0.1 s -> 6.4 s, unicycle-integrated from speed_mps (the model's output,
                                    i.e. the "stopping" decode: a braking candidate stays stopped)
  traj_ctrl    (6,64,2)             raw head controls (accel m/s^2, curvature 1/m)
  mode_logit f32 (6)                the selector's ranking (it reads the risk logit); mode_logit_base f32 (6) = the head's own classifier
  mode_prob f32 (6)                 softmax(mode_logit); sel (int8) = argmax
  yaw_rate0 f32, curv0 f32, acc0 f32  of the SELECTED mode at t=0 (curv0 = kappa[sel,0]; yaw_rate0 = speed_mps * curv0, rad/s, left +)
  curv0_all (6) f32                 kappa at t=0 for every mode
  pose_xy (20,2), pose_ctrl (2,19)  the pose head: where the car was over the last 1.9 s (row 19 = anchor), and its (a, kappa) controls
Also saved once: slow_index, slow_bias (the selector's "slow anchor" mode: a fixed bonus on one candidate, NOT a risk), meta json.
NOT available (not invented): per-trajectory risk, a "safe"/"brake" mode flag, ego-pose history input (none exists in our clips; the
model runs with its learned null history block, as in deployment), a sensor speed (head speed is used; scale later if calibrated).

  python label_badas3.py --sanity                       # 20 windows -> prints units to eyeball
  python label_badas3.py run --out ./work/scores/badas3_labels      # everything, resumable
Features (--save-feats, for distilling into a ViT-S): per window, the backbone token grid (B, 2048, 1408) = (T 8 x H 16 x W 16, t-major,
tubelet 2 frames) avg-pooled 4x4x4 -> 2 (time) x 4 x 4 = 32 tokens x 1408, fp16, plus the risk head's pre-logit vectors [LayerNorm(attn-pooled)
(1408) | MLP hidden after GELU (512)] = 1920, fp16. Files per label shard: shard_NNNNN.feat.npy (N,32,1408) and shard_NNNNN.rfeat.npy (N,1920),
row order = that shard's jsonl. ~0.09 MB/window = ~0.9 GB per 10k windows. `merge` also writes <split>_feat_tok.npy / <split>_feat_risk.npy.
  python label_badas3.py run --save-feats          # labels + features together (new splits, e.g. Nexar)
  python label_badas3.py feats                     # features ONLY for shards that already have labels (VN), separate resumable pass; label files untouched
Stops at --max-min (exit 3); rerun the same command to resume (shards are kept; finished clips are skipped).
"""
import os

for _k, _v in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("HF_HUB_DISABLE_TELEMETRY", "1"), ("DO_NOT_TRACK", "1")):
    os.environ.setdefault(_k, _v)

import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import eval_badas3 as E  # Scorer, decode_ours, vn_clips: reused exactly

FRAMES = E.FRAMES
F16 = ("traj_xy", "traj_ctrl", "pose_xy", "pose_ctrl")
KEYS = ("risk_logit", "risk_prob", "speed_mps", "traj_xy", "traj_ctrl", "mode_logit", "mode_logit_base", "mode_prob", "sel",
        "yaw_rate0", "curv0", "acc0", "curv0_all", "pose_xy", "pose_ctrl")


def ends_of(n, stride):
    return sorted(range(n - 1, FRAMES - 2, -stride))


def to256(frames224):
    import cv2
    return np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_LINEAR) for f in frames224])


# ----------------------------------------------------------------------------- clip sources (each yields dict(id, frames, times, meta))

def vn_source(a, part):
    d = Path(a.vn_dir)
    clips = E.vn_clips(str(d), {part}, min_conf=a.min_conf)
    src = "orig" if "orig" in d.name else "vn224" if "finetune" in d.name else d.name

    def load(c):
        got = E.decode_ours(c["path"], c["end"], c["n"], 256)
        if got is None:
            return None
        return dict(id=c["id"], frames=got[0], times=got[1], meta=dict(cls=c["cls"], part=c["part"], confidence=c["confidence"],
                                                                      foreign=c["foreign"], src=src))
    return clips, load


def nexar_source(a, part):
    metas = []
    for p in sorted(Path(a.nexar_dir).glob(f"{part}_*.json")):
        m = json.loads(p.read_text())
        if m["frames"] >= FRAMES and p.with_suffix(".npy").exists():
            m["array"] = str(p.with_suffix(".npy")); metas.append(m)

    def load(m):
        arr = np.load(m["array"])
        return dict(id=m["id"], frames=to256(arr), times=m["times"], meta=dict(cls="crash" if m["label"] else "normal", part=part,
                                                                              label=int(m["label"]), src="cache224"))
    for m in metas:
        m["_key"] = m["id"] if m.get("index", 0) == 0 else f"{m['id']}#{m['index']}"
    return metas, load


# ----------------------------------------------------------------------------- model heads

class Labeller:
    def __init__(self, a):
        self.sc = E.Scorer(a)
        self.torch = self.sc.torch
        sel = getattr(self.sc.m.trajectory_head, "selector", None)
        self.slow_index = int(sel.slow_index) if sel is not None else -1
        self.slow_bias = float(sel.slow_bias) if sel is not None else 0.0
        print(f"selector present={sel is not None} slow_index={self.slow_index} slow_bias={self.slow_bias:.3f}", flush=True)

    def feats(self, tok):
        """tokens (B, 2048, 1408) fp32 -> (feat_tok (B,32,1408), feat_risk (B,1920)) float16 numpy. Token order is (t, h, w), 8 x 16 x 16."""
        torch = self.torch
        with torch.inference_mode():
            B, N, D = tok.shape
            assert N == 8 * 16 * 16, N
            g = tok.view(B, 8, 16, 16, D).permute(0, 4, 1, 2, 3)
            ft = torch.nn.functional.avg_pool3d(g, (4, 4, 4)).flatten(2).transpose(1, 2)  # (B, 32, D), order t, h, w
            rh = self.sc.m.risk_head
            pooled, _ = rh.attn(rh.q.expand(B, -1, -1), tok, tok)
            nrm = rh.norm(pooled.squeeze(1)); hid = rh.mlp[1](rh.mlp[0](nrm))
            lg = rh.mlp[2](hid).squeeze(-1)
            return (ft.half().cpu().numpy(), torch.cat([nrm, hid], 1).half().cpu().numpy(), lg.float().cpu().numpy())

    def run(self, x_uint8, feats=False):
        """uint8 B x 16 x 256 x 256 x 3 -> dict of numpy arrays (full precision); feats=True adds feat_tok, feat_risk, feat_logit."""
        torch = self.torch
        tok = self.sc.tokens(x_uint8)
        extra = {}
        if feats:
            extra = dict(zip(("feat_tok", "feat_risk", "feat_logit"), self.feats(tok)))
        with torch.inference_mode():
            o = self.sc.m.from_tokens(tok, speed_source="head")
            sel = o.trajectory_logits.argmax(1)
            ar = torch.arange(sel.numel(), device=sel.device)
            ctrl = o.trajectory_controls.float()
            curv0_all = ctrl[:, :, 0, 1]
            curv0 = curv0_all[ar, sel]
            v = o.speed_mps.float()
            out = dict(risk_logit=o.risk_logit, risk_prob=o.risk_prob, speed_mps=v, traj_xy=o.trajectory_xy, traj_ctrl=ctrl,
                       mode_logit=o.trajectory_logits, mode_logit_base=o.trajectory_base_logits,
                       mode_prob=torch.softmax(o.trajectory_logits.float(), 1), sel=sel, yaw_rate0=v * curv0, curv0=curv0,
                       acc0=ctrl[ar, sel, 0, 0], curv0_all=curv0_all, pose_xy=o.pose_xy, pose_ctrl=o.pose_controls)
            res = {k: t.float().cpu().numpy() if k != "sel" else t.cpu().numpy() for k, t in out.items()}
            res.update(extra)
            return res


def cast(d):
    out = {}
    for k, v in d.items():
        out[k] = v.astype(np.float16) if k in F16 else v.astype(np.int8) if k == "sel" else v.astype(np.float32)
    return out


# ----------------------------------------------------------------------------- shards / resume / merge

def shard_dir(out, split): return Path(out) / f"{split}_shards"


def done_ids(out, split):
    ids = set()
    for p in sorted(shard_dir(out, split).glob("shard_*.jsonl")):
        for l in p.read_text().splitlines():
            if l.strip():
                ids.add(json.loads(l)["clip"])
    return ids


def write_feat(d, n, ft, rf):
    for suffix, arr in (("feat", ft), ("rfeat", rf)):
        tmp = d / f"shard_{n:05d}.tmp.{suffix}.npy"
        np.save(tmp, arr); os.replace(tmp, d / f"shard_{n:05d}.{suffix}.npy")


def write_shard(out, split, n, buf_arr, rows, feats=None):
    d = shard_dir(out, split); d.mkdir(parents=True, exist_ok=True)
    if feats is not None:  # before the jsonl, which marks the shard done
        write_feat(d, n, np.concatenate([f[0] for f in feats]), np.concatenate([f[1] for f in feats]))
    cat = {k: np.concatenate([b[k] for b in buf_arr]) for k in KEYS}
    tmp = d / f"shard_{n:05d}.tmp.npz"
    np.savez(tmp, **cat); os.replace(tmp, d / f"shard_{n:05d}.npz")
    jt = d / f"shard_{n:05d}.tmp.jsonl"
    jt.write_text("".join(json.dumps(r) + "\n" for r in rows)); os.replace(jt, d / f"shard_{n:05d}.jsonl")  # jsonl last = shard counted done


def merge(out, split, lab_meta, feats_only=False):
    d = shard_dir(out, split)
    names = sorted(p.stem for p in d.glob("shard_*.jsonl"))
    if not names:
        return 0
    arrs, rows = {k: [] for k in KEYS}, []
    for nm in names:
        z = np.load(d / f"{nm}.npz")
        for k in KEYS: arrs[k].append(z[k])
        rows += [json.loads(l) for l in (d / f"{nm}.jsonl").read_text().splitlines() if l.strip()]
    cat = {k: np.concatenate(v) for k, v in arrs.items()}
    assert len(rows) == len(cat["risk_logit"]), (len(rows), len(cat["risk_logit"]))
    for i, r in enumerate(rows): r["i"] = i
    fs = [d / f"{nm}.feat.npy" for nm in names]
    if all(f.exists() for f in fs):  # features present in every shard -> one memmapped file each (no RAM blow-up)
        for suffix, fn in (("feat", "feat_tok"), ("rfeat", "feat_risk")):
            parts = [np.load(d / f"{nm}.{suffix}.npy", mmap_mode="r") for nm in names]
            mm = np.lib.format.open_memmap(Path(out) / f"{split}_{fn}.npy", mode="w+", dtype=np.float16, shape=(sum(len(p) for p in parts),) + parts[0].shape[1:])
            o = 0
            for p in parts: mm[o:o + len(p)] = p; o += len(p)
            mm.flush(); assert o == len(rows)
    if feats_only:
        return len(rows)
    np.savez_compressed(Path(out) / f"{split}.npz", **cat, **lab_meta)
    (Path(out) / f"{split}_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


# ----------------------------------------------------------------------------- run

def label_split(a, lab, split, clips, load, dl, t_all):
    done = done_ids(a.out, split)
    key = lambda c: c.get("_key") or c["id"]
    todo = [c for c in clips if key(c) not in done]
    print(f"[{split}] {len(clips)} clips, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo: return True
    n_shard = len(list(shard_dir(a.out, split).glob("shard_*.jsonl"))) if shard_dir(a.out, split).exists() else 0
    buf, rows, fbuf, t0, nwin, ndone, gpu_t = [], [], [], time.time(), 0, 0, 0.0
    pool = ThreadPoolExecutor(max(1, a.workers))
    futs = [pool.submit(load, c) for c in todo[: a.workers * 2]]; nxt = len(futs)
    for ci, c in enumerate(todo):
        d = futs[ci].result(); futs[ci] = None
        if nxt < len(todo):
            futs.append(pool.submit(load, todo[nxt])); nxt += 1
        else:
            futs.append(None)
        if d is None:
            print("skip (too short / unreadable)", key(c), flush=True)
            continue
        fr = d["frames"]; ends = ends_of(len(fr), a.stride)
        times = np.asarray(d["times"], np.float64)
        tg = time.time(); res = []; fbuf_c = []
        for s in range(0, len(ends), a.batch):
            es = ends[s:s + a.batch]
            x = np.stack([fr[[max(0, e - FRAMES + 1 + j) for j in range(FRAMES)]] for e in es])
            r = lab.run(x, feats=a.save_feats)
            if a.save_feats: fbuf_c.append((r.pop("feat_tok"), r.pop("feat_risk"))); r.pop("feat_logit")
            res.append(cast(r))
        gpu_t += time.time() - tg
        buf.append({k: np.concatenate([r[k] for r in res]) for k in KEYS})
        if a.save_feats: fbuf.append((np.concatenate([f[0] for f in fbuf_c]), np.concatenate([f[1] for f in fbuf_c])))
        for e in ends:
            rows.append(dict(clip=key(c), split=split, end=int(e), t=round(float(times[e]), 4), **d["meta"]))
        nwin += len(ends); ndone += 1
        flush = ndone % a.shard_clips == 0 or ci == len(todo) - 1 or dl.hit()
        if flush and buf:
            write_shard(a.out, split, n_shard, buf, rows, fbuf if a.save_feats else None); n_shard += 1; buf, rows, fbuf = [], [], []
        if ndone % 10 == 0 or flush:
            el = time.time() - t0; cps = ndone / el
            print(f"[{split}] {ndone}/{len(todo)} clips {nwin} win | {cps:.2f} clips/s {nwin / max(gpu_t, 1e-9):.1f} win/s(gpu) | "
                  f"{el / 60:.1f} min, ETA {(len(todo) - ndone) / max(cps, 1e-9) / 60:.1f} min", flush=True)
        if dl.hit():
            print("MAX-MIN reached; rerun the same command to resume", flush=True); return False
    return True


def cmd_run(a, lab):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dl, t_all = E.Deadline(a.max_min), time.time()
    meta = dict(slow_index=np.array(lab.slow_index), slow_bias=np.array(lab.slow_bias), stride=np.array(a.stride),
                meta_json=np.array(json.dumps(dict(mode=a.mode, vn_dir=a.vn_dir, nexar_dir=a.nexar_dir, speed="head, raw",
                                                   model=a.model, units="traj m (x fwd, y left), dt 0.1 s; speed m/s; yaw_rate rad/s"))))
    plan = [(f"vn_{p}", vn_source(a, p)) for p in a.vn_parts.split(",") if p] + [(f"nexar_{p}", nexar_source(a, p)) for p in a.nexar_parts.split(",") if p]
    complete = True
    for split, (clips, load) in plan:
        if not clips:
            print(f"[{split}] NO CLIPS found (check paths); skipping", flush=True); continue
        ok = label_split(a, lab, split, clips, load, dl, t_all)
        n = merge(a.out, split, meta); print(f"[{split}] merged {n} windows -> {out / (split + '.npz')}", flush=True)
        if not ok: sys.exit(3)
    print(f"LABELS DONE {(time.time() - t_all) / 60:.1f} min", flush=True)


def cmd_feats(a, lab):
    """Features ONLY, for shards that already have labels and no .feat.npy. Reads each shard's index rows (clip, end) in order, re-decodes the
    clips (same source/decoder as the labelling), writes shard_NNNNN.feat.npy / .rfeat.npy. Never touches label files. Resume = skip shards
    that have both files. Safety: the risk logit recomputed from the tokens is compared with the saved label; the max |diff| is printed."""
    dl, t0 = E.Deadline(a.max_min), time.time()
    plan = [(f"vn_{p}", vn_source(a, p)) for p in a.vn_parts.split(",") if p] + [(f"nexar_{p}", nexar_source(a, p)) for p in a.nexar_parts.split(",") if p]
    worst, nwin = 0.0, 0
    for split, (clips, load) in plan:
        d = shard_dir(a.out, split)
        if not d.exists(): continue
        by = {(c.get("_key") or c["id"]): c for c in clips}
        todo = [p for p in sorted(d.glob("shard_*.jsonl")) if not (p.with_suffix(".feat.npy").exists() and p.with_suffix(".rfeat.npy").exists())]
        print(f"[{split}] feats: {len(todo)} shards to do", flush=True)
        for p in todo:
            n = int(p.stem.split("_")[1]); rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            saved = np.load(p.with_suffix(".npz"))["risk_logit"]; assert len(saved) == len(rows)
            ft, rf = [None] * len(rows), [None] * len(rows)
            i = 0
            while i < len(rows):
                j = i
                while j < len(rows) and rows[j]["clip"] == rows[i]["clip"]: j += 1
                dd = load(by[rows[i]["clip"]]); assert dd is not None, rows[i]["clip"]
                fr = dd["frames"]
                for s in range(i, j, a.batch):
                    idx = list(range(s, min(j, s + a.batch)))
                    x = np.stack([fr[[max(0, rows[k]["end"] - FRAMES + 1 + q) for q in range(FRAMES)]] for k in idx])
                    t, r, lg = lab.feats(lab.sc.tokens(x))
                    worst = max(worst, float(np.abs(lg - saved[idx]).max()))
                    for q, k in enumerate(idx): ft[k], rf[k] = t[q], r[q]
                nwin += j - i; i = j
            write_feat(d, n, np.stack(ft), np.stack(rf))
            el = time.time() - t0
            print(f"[{split}] shard {n} feats done; {nwin} win, {nwin / el:.1f} win/s, max|risk_logit diff vs saved label| {worst:.4f}", flush=True)
            if dl.hit(): print("MAX-MIN reached; rerun to resume", flush=True); sys.exit(3)
    print(f"FEATS DONE {(time.time() - t0) / 60:.1f} min; run `merge` to build the per-split feature files", flush=True)


def cmd_sanity(a, lab):
    """20 windows from the first clips found: print units so they can be eyeballed (no files written)."""
    srcs = [(f"vn_{p}", vn_source(a, p)) for p in a.vn_parts.split(",") if p] + [(f"nexar_{p}", nexar_source(a, p)) for p in a.nexar_parts.split(",") if p]
    xs, tags = [], []
    for split, (clips, load) in srcs:
        for c in clips[:6]:
            d = load(c)
            if d is None: continue
            ends = ends_of(len(d["frames"]), a.stride)
            for e in ends[:: max(1, len(ends) // 3)][:3]:
                xs.append(d["frames"][[max(0, e - FRAMES + 1 + j) for j in range(FRAMES)]]); tags.append((split, c["id"], e))
            if len(xs) >= 20: break
        if len(xs) >= 20: break
    assert xs, "no clips found: check --vn-dir / --nexar-dir"
    xs = xs[:20]; tags = tags[:20]
    r = lab.run(np.stack(xs[: a.batch]), feats=True) if len(xs) <= a.batch else None
    if r is None:
        parts = [lab.run(np.stack(xs[s:s + a.batch]), feats=True) for s in range(0, len(xs), a.batch)]
        r = {k: np.concatenate([p[k] for p in parts]) for k in KEYS + ("feat_tok", "feat_risk", "feat_logit")}
    np.set_printoptions(precision=2, suppress=True, linewidth=160)
    print(f"\nSANITY {len(xs)} windows")
    for i, t in enumerate(tags):
        s = r["sel"][i]; xy = r["traj_xy"][i, s]
        print(f"{t[0]:9s} {t[1][:22]:22s} e={t[2]:3d} risk={r['risk_prob'][i]:.3f} v={r['speed_mps'][i]:5.1f} m/s ({r['speed_mps'][i] * 3.6:5.1f} km/h) "
              f"sel={s} p={r['mode_prob'][i, s]:.2f} acc0={r['acc0'][i]:+.2f} curv0={r['curv0'][i]:+.4f} yaw0={r['yaw_rate0'][i]:+.3f} rad/s "
              f"end(6.4s)=({xy[-1, 0]:.1f},{xy[-1, 1]:+.1f}) m")
    v = r["speed_mps"]
    print(f"features: tok {r['feat_tok'].shape} {r['feat_tok'].dtype} (finite {np.isfinite(r['feat_tok']).all()}, std {r['feat_tok'].astype(np.float32).std():.2f}), "
          f"risk {r['feat_risk'].shape}; risk logit recomputed from features' path vs head: max|diff| {np.abs(r['feat_logit'] - r['risk_logit']).max():.5f} (expect ~0)")
    print(f"\nspeed m/s: min {v.min():.1f} med {np.median(v):.1f} max {v.max():.1f}  (urban VN expect ~0-15; a 0 median or >40 = suspect)")
    print(f"mode prob mean per mode {r['mode_prob'].mean(0)}   selected modes {np.bincount(r['sel'].astype(int), minlength=6)}")
    print(f"traj_xy[:, :, -1] x-forward at 6.4 s per mode (mean) {r['traj_xy'][:, :, -1, 0].mean(0)}  |y| mean {np.abs(r['traj_xy'][:, :, -1, 1]).mean(0)}")
    print(f"check: x(6.4 s) of selected ~ speed*6.4 within braking: ratio median {np.median(r['traj_xy'][np.arange(len(v)), r['sel'].astype(int), -1, 0] / np.maximum(v * 6.4, 0.5)):.2f}")
    print(f"pose_xy (past 1.9 s) row0 (oldest) mean {r['pose_xy'][:, 0].mean(0)}  row19 {r['pose_xy'][:, 19].mean(0)} (anchor, expect ~0,0; row0 x expect ~ -speed*1.9)")
    print(f"curv0 range {r['curv0'].min():+.4f}..{r['curv0'].max():+.4f} 1/m (|k|<0.5); acc0 range {r['acc0'].min():+.2f}..{r['acc0'].max():+.2f} m/s^2 (|a|<5)")
    print(f"risk logit {r['risk_logit'].min():+.2f}..{r['risk_logit'].max():+.2f}; slow_index={lab.slow_index} (selector bonus {lab.slow_bias:.2f}); no per-path risk exists")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", nargs="?", default="run", choices=["run", "merge", "feats"])
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--model", default=E.MODEL); p.add_argument("--repo", default=E.REPO)
    p.add_argument("--device", default="cuda:0"); p.add_argument("--mode", default="autocast", choices=["autocast", "bf16"])
    p.add_argument("--batch", type=int, default=8); p.add_argument("--stride", type=int, default=2, help="window stride in 8 fps frames (2 = 0.25 s)")
    p.add_argument("--max-min", type=float, default=0); p.add_argument("--out", default="./work/scores/badas3_labels")
    p.add_argument("--vn-dir", default=None, help="default: ./work/data/vn-orig if it holds manifest.jsonl, else ./work/data/vn-finetune")
    p.add_argument("--vn-parts", default="train,val,test"); p.add_argument("--min-conf", type=float, default=0.0)
    p.add_argument("--nexar-dir", default="./work/data/nexar"); p.add_argument("--nexar-parts", default="train,val")
    p.add_argument("--workers", type=int, default=3, help="clip decode threads (overlap with the GPU)")
    p.add_argument("--shard-clips", type=int, default=50)
    p.add_argument("--save-feats", action="store_true", help="also store pooled backbone tokens + risk-head pre-logit features per window")
    a = p.parse_args()
    if a.vn_dir is None:
        a.vn_dir = "./work/data/vn-orig" if (Path("./work/data/vn-orig") / "manifest.jsonl").exists() else "./work/data/vn-finetune"
    print(f"VN frames from {a.vn_dir} ({'ORIGINAL resolution' if 'orig' in a.vn_dir else '224 px copies / as given'}); nexar cache {a.nexar_dir}", flush=True)
    if a.cmd == "merge":
        for sp in [f"vn_{x}" for x in a.vn_parts.split(",")] + [f"nexar_{x}" for x in a.nexar_parts.split(",")]:
            print(sp, merge(a.out, sp, {}, feats_only=True))
        return
    lab = Labeller(a)
    (cmd_sanity if a.sanity else cmd_feats if a.cmd == "feats" else cmd_run)(a, lab)


if __name__ == "__main__":
    main()
