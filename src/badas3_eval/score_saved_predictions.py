"""Score the BADAS-3 repo's SAVED Kaggle single-window predictions with OUR official rule (no GPU, no model).

Rule = fcw_student.official: mean AP over the groups of Nexar's solution.csv, Public and Private apart (the same rule as
Nexar's evaluate_submission.py). Their file holds one window per clip (the last window), clip_id = 5-digit Nexar id, so it
maps 1:1 to solution.csv. Also prints their own reported numbers (results/risk.json) next to ours as a self-check.

  python score_saved_predictions.py --repo <clone of github.com/empiric-earth/badas3> \
      --solution "./data/nexar-test/solution.csv" [--set kaggle_single_window] [--json out.json]
Needs numpy, pandas, scikit-learn only (no torch)."""
import argparse, gzip, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score

# models listed by the repo manifest (BADAS-Open has no kaggle file: it is scored by our own run on the box)
THEIR_NAME = {"badas_3_0": "BADAS-3.0", "badas_2_0": "BADAS-2.0", "badas_2_0_flash": "BADAS-2.0 Flash",
              "badas_2_0_flash_lite": "BADAS-2.0 Flash-Lite", "badas_2_0_re_run": "BADAS-2.0 (re-run)",
              "badas_1_0": "BADAS-1.0", "cosmos_badas": "Cosmos (BADAS FT)", "cosmos_vanilla": "Cosmos (vanilla)",
              "gemini_2_5_pro": "Gemini 2.5 Pro", "gemini_badas": "Gemini (BADAS FT)", "qwen3_vl_2b": "Qwen3-VL-2B"}


def load(path):
    """{clip_id: probability}; if a clip has several windows keep the LAST by timestamp (single_window has one)."""
    best = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            c = str(r["clip_id"]).zfill(5)
            if c not in best or r["timestamp"] >= best[c][0]:
                best[c] = (r["timestamp"], float(r["probability"]))
    return {c: v[1] for c, v in best.items()}


def official(scores, sol):
    sol = sol.copy()
    sol["score"] = sol.id.map(lambda i: scores.get(f"{int(i):05d}", 0.0))
    out = {}
    for u in ("Public", "Private"):
        part = sol[sol.Usage == u]
        gs = {int(g): float(AP(d.target, d.score)) for g, d in part.groupby("group")}
        out[u] = {"mAP": float(np.mean(list(gs.values()))), "groups": gs}
    out["all_AP"] = float(AP(sol.target, sol.score)); out["all_AUC"] = float(roc_auc_score(sol.target, sol.score))
    out["missing"] = int(sum(f"{int(i):05d}" not in scores for i in sol.id))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--solution", required=True)
    ap.add_argument("--set", default="kaggle_single_window"); ap.add_argument("--json", default="")
    a = ap.parse_args()
    sol = pd.read_csv(a.solution)
    pred_dir = Path(a.repo) / "results" / "predictions" / "risk"
    theirs = json.load(open(Path(a.repo) / "results" / "risk.json"))["models"]
    rows, res = [], {}
    for f in sorted(pred_dir.glob(f"*__{a.set}.jsonl.gz")):
        key = f.name.split("__")[0]
        name = THEIR_NAME.get(key, key)
        o = official(load(f), sol); res[key] = o
        t = theirs.get(name, {}).get(a.set, {}).get("groups", {})
        rows.append((name, o["Public"]["mAP"], o["Private"]["mAP"], t.get("Public", {}).get("mean_ap"),
                     t.get("Private", {}).get("mean_ap"), o["all_AP"], o["all_AUC"], o["missing"]))
    rows.sort(key=lambda r: -(r[1] + r[2]))
    print(f"set={a.set}   OURS = fcw_student.official rule on solution.csv ({len(sol)} clips)   THEIRS = results/risk.json mean_ap")
    print(f"{'model':24s} {'pub(ours)':>9s} {'priv(ours)':>10s} {'pub(their)':>10s} {'priv(their)':>11s} {'allAP':>7s} {'allAUC':>7s} miss")
    fm = lambda x: "   n/a" if x is None else f"{x:.4f}"
    for r in rows:
        print(f"{r[0]:24s} {r[1]:9.4f} {r[2]:10.4f} {fm(r[3]):>10s} {fm(r[4]):>11s} {r[5]:7.4f} {r[6]:7.4f} {r[7]}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
