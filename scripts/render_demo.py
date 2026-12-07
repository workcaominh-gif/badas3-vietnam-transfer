"""Render the demo video: Nexar public-test clips with the saved BADAS-3.0 score of each clip's last window, then the Vietnamese table.

BADAS-3.0 weights are not in this repo and not downloaded here. What is drawn is a SAVED output of our earlier run: one risk value per
clip (the window ending at the last frame, the window the Nexar official score uses). It is shown over the last 2 s of the clip, which is
the span of that window. The risk is not recomputed by this script. Needs opencv-python, numpy and ffmpeg only (no torch).

  python scripts/render_demo.py --clips media/clips/nexar_00002.mp4 media/clips/nexar_00009.mp4 media/clips/nexar_01044.mp4 media/clips/nexar_01056.mp4 \
      --scores results/demo_scores.json --out demo.mp4 --gif demo_preview.gif
"""
import argparse, json, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np


class Writer:
    """raw BGR frames -> h264 through an ffmpeg pipe (OpenCV's mp4v writer produced decode glitches)."""
    def __init__(self, path, fps, size):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                                   "-r", str(fps), "-i", "-", "-vcodec", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(img.tobytes())

    def release(self):
        self.p.stdin.close()
        self.p.wait()

W, VH, PH = 640, 360, 180
LABEL = {"00002": 1, "00009": 1, "01044": 0, "01056": 0}  # Nexar solution.csv `target`, public split


def clip_video(path, risk, label, out):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vw = Writer(out, fps, (W, VH + PH))
    for k in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        t, dur = k / fps, n / fps
        img = cv2.resize(fr, (W, VH)) if fr.shape[:2] != (VH, W) else fr
        img = cv2.vconcat([img, np.full((PH, W, 3), 28, np.uint8)])
        live = t >= dur - 2.0
        if live and risk >= 0.5:
            cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 200) if risk >= 0.9 else (0, 120, 240), -1)
            cv2.putText(img, f"WARNING  (BADAS-3.0 last-window risk {risk:.2f})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"{Path(path).stem}  t={t:4.1f}s", (10, VH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        p = img[VH:]
        cv2.putText(p, "BADAS-3.0 risk, last 2 s window (saved output of our run, one value per clip)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        x0, x1, y = 10, W - 10, 60
        cv2.rectangle(p, (x0, y), (x1, y + 28), (70, 70, 70), 1)
        cv2.line(p, (x0 + (x1 - x0) // 2, y - 6), (x0 + (x1 - x0) // 2, y + 34), (0, 170, 255), 1)
        cv2.putText(p, "0.5", (x0 + (x1 - x0) // 2 - 10, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 170, 255), 1)
        if live:
            cv2.rectangle(p, (x0 + 1, y + 1), (x0 + int((x1 - x0) * risk), y + 27), (60, 60, 230) if risk >= 0.5 else (90, 200, 90), -1)
            cv2.putText(p, f"{risk:.3f}", (x0 + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(p, "window not complete yet", (x0 + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(p, "Nexar label: " + ("collision / near-collision" if label else "no collision"), (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p, "Footage: Nexar Collision Prediction dataset (public test split)", (10, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()


def card(lines, out, secs=7):
    img = np.full((VH + PH, W, 3), 20, np.uint8)
    for i, (l, big) in enumerate(lines):
        cv2.putText(img, l, (20, 40 + 27 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6 if big else 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    vw = Writer(out, 30, (W, VH + PH))
    for _ in range(secs * 30):
        vw.write(img)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gif")
    a = ap.parse_args()
    scores = json.load(open(a.scores))
    tmp = Path(tempfile.mkdtemp())
    parts = []
    for c in a.clips:
        cid = Path(c).stem.split("_")[-1]
        o = tmp / f"{cid}.mp4"
        clip_video(c, scores[cid], LABEL[cid], o)
        parts.append(o)
        print(cid, "label", LABEL[cid], "BADAS-3.0 last-window risk", round(scores[cid], 3))
    card([("Same model on Vietnamese test clips (9 crash, 225 normal)", 1), ("crash vs normal average precision:", 0), ("", 0),
          ("  BADAS-3.0      0.573", 1), ("  BADAS-Open     0.642", 1), ("  R3 (our fine-tune) 0.910", 1), ("", 0),
          ("Nexar official test (our run): 0.943 public / 0.956 private mAP.", 0), ("Vietnamese clips are third-party and not shown.", 0), ("", 0),
          ("Nexar citation: Moura, Daniel C., and Zvitia, Orly. 'Nexar Collison", 0), ("Dataset.' Hugging Face, 2025,", 0),
          ("huggingface.co/datasets/nexar-ai/nexar_collision_prediction", 0)], tmp / "card.mp4")
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts + [tmp / "card.mp4"]))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vcodec", "libx264", "-crf", "28",
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-r", "30", "-an", a.out], check=True)
    print("wrote", a.out)
    if a.gif:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "7", "-t", "6", "-i", a.out, "-vf",
                        "fps=8,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse", a.gif], check=True)
        print("wrote", a.gif)


if __name__ == "__main__":
    main()
