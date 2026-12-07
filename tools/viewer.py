"""NextEye inspection viewer: play the test images one by one like a video, see the
defect heatmap only when the model flags a defect, and tune the threshold live.

Usage (from the repo root, Windows paths shown):
    python tools\\viewer.py --model runs\\bottle_vae_200\\best.pt --data data\\mvtec\\bottle\\test
    python tools\\viewer.py --model ... --data ... --threshold 0.11
    python tools\\viewer.py --model ... --data ... --shuffle --seed 42
    python tools\\viewer.py --model ... --data ... --no-show --save demo.mp4

Needs a GUI build of OpenCV to open the window: pip install opencv-python
(--no-show --save works with opencv-python-headless too.)

Keys:
    SPACE  pause / play          D or ->  next image        A or <-  previous image
    W      threshold up          S        threshold down    Q / ESC  quit
    (you can also drag the "threshold" slider at the top of the window)
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from aead.data import IMAGE_EXTS, preprocess
from aead.inference import Predictor
from aead.visualize import heatmap_overlay

SLIDER_MAX = 1000
# BGR colours
GREEN, RED, WHITE, GREY = (90, 200, 90), (60, 60, 235), (245, 245, 245), (170, 170, 170)
BG, PANEL_BG, ACCENT = (26, 18, 14), (40, 30, 24), (255, 180, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER_H, FOOTER_H, PAD = 84, 150, 16


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help=".pt, .onnx or .xml")
    p.add_argument("--data", required=True, help="test folder with good/ and defect sub-folders")
    p.add_argument("--logo", default="nexteye_logo_transparent.png",
                   help="logo PNG with transparency (shown in the header)")
    p.add_argument("--delay", type=int, default=900, help="milliseconds per image when playing")
    p.add_argument("--size", type=int, default=420, help="display size of each panel")
    p.add_argument("--threshold", type=float, help="start threshold (default: the model's own)")
    p.add_argument("--save", help="optional: also write the playback to this .mp4 file")
    p.add_argument("--no-show", action="store_true", help="do not open a window (with --save)")
    p.add_argument("--shuffle", action="store_true", help="play the images in random order")
    p.add_argument("--seed", type=int, help="fix the shuffle order (repeatable)")
    return p.parse_args()


def load_logo(path, height):
    """Read a PNG with alpha and scale it to the header height. Returns (bgr, alpha) or None."""
    if not path or not Path(path).exists():
        print(f"(logo not found at {path}, continuing without it)")
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    w = int(img.shape[1] * height / img.shape[0])
    img = cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA)
    return img[..., :3].astype(np.float32), img[..., 3:].astype(np.float32) / 255.0


def paste_logo(canvas, logo, x, y):
    if logo is None:
        return
    bgr, a = logo
    h, w = bgr.shape[:2]
    roi = canvas[y:y + h, x:x + w].astype(np.float32)
    canvas[y:y + h, x:x + w] = (bgr * a + roi * (1 - a)).astype(np.uint8)


def load_all(predictor, test_dir):
    """Score every test image once, so moving the threshold later is instant."""
    items = []
    for path in sorted(p for p in Path(test_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        defect = path.parent.name
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        pred = predictor.predict(img)
        items.append({"path": path, "defect": defect, "is_bad": defect != "good",
                      "img": preprocess(img, predictor.image_size), "score": pred.score,
                      "amap": pred.anomaly_map})
        print(f"{len(items):3d}  {defect:15s} score={pred.score:.4f}  {path.name}")
    return items


def counts(items, thr):
    tp = sum(i["is_bad"] and i["score"] > thr for i in items)
    fn = sum(i["is_bad"] and i["score"] <= thr for i in items)
    fp = sum(not i["is_bad"] and i["score"] > thr for i in items)
    tn = sum(not i["is_bad"] and i["score"] <= thr for i in items)
    return tp, fn, fp, tn


def text(img, t, x, y, color=WHITE, scale=0.6, thick=1):
    cv2.putText(img, t, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def label(img, t, x, y, scale=0.55):
    """Text on a dark tag so it stays readable on bright images."""
    (tw, th), base = cv2.getTextSize(t, FONT, scale, 1)
    cv2.rectangle(img, (x - 6, y - th - 6), (x + tw + 6, y + base + 2), BG, -1)
    text(img, t, x, y, WHITE, scale, 1)


def centered(img, t, cx, y, color, scale, thick=2):
    (tw, _), _ = cv2.getTextSize(t, FONT, scale, thick)
    text(img, t, cx - tw // 2, y, color, scale, thick)


def draw(item, idx, total, thr, items, vmax, size, paused, logo):
    rgb = np.clip(item["img"], 0, 1)
    said_bad = item["score"] > thr
    correct = said_bad == item["is_bad"]
    verdict_col = RED if said_bad else GREEN

    # Left panel: the product image; when flagged, outline the defect region in red.
    left = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    left = cv2.resize(left, (size, size), interpolation=cv2.INTER_CUBIC)
    if said_bad:
        amap = item["amap"]
        level = max(thr, 0.6 * float(amap.max()))   # keep only the hottest part of the map
        region = cv2.resize((amap > level).astype(np.uint8), (size, size),
                            interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > 0.002 * size * size]
        cv2.drawContours(left, contours, -1, RED, 3, cv2.LINE_AA)

    # Right panel: heatmap only for defects; a clean "OK" card for good parts.
    if said_bad:
        right = cv2.cvtColor(heatmap_overlay(rgb, item["amap"], vmax), cv2.COLOR_RGB2BGR)
        right = cv2.resize(right, (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        right = (cv2.resize(cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                            (size, size)) * 0.25).astype(np.uint8)
        cv2.circle(right, (size // 2, size // 2 - 30), 60, GREEN, 6, cv2.LINE_AA)
        cv2.polylines(right, [np.array([[size // 2 - 30, size // 2 - 30],
                                        [size // 2 - 8, size // 2 - 6],
                                        [size // 2 + 32, size // 2 - 56]])], False, GREEN, 8,
                      cv2.LINE_AA)
        centered(right, "NO DEFECT", size // 2, size // 2 + 80, GREEN, 1.0)

    W = PAD * 3 + size * 2
    H = HEADER_H + size + FOOTER_H + PAD * 2
    canvas = np.full((H, W, 3), BG, np.uint8)

    # Header: logo left, title + live status right.
    paste_logo(canvas, logo, PAD, (HEADER_H - (logo[0].shape[0] if logo else 0)) // 2)
    (tw, _), _ = cv2.getTextSize("AI VISUAL INSPECTION", FONT, 0.7, 2)
    text(canvas, "AI VISUAL INSPECTION", W - PAD - tw, 38, WHITE, 0.7, 2)
    status = "PAUSED" if paused else "LIVE"
    (sw, _), _ = cv2.getTextSize(status, FONT, 0.55, 1)
    cv2.circle(canvas, (W - PAD - sw - 14, 62), 6, (80, 80, 80) if paused else RED, -1,
               cv2.LINE_AA)
    text(canvas, status, W - PAD - sw, 67, GREY, 0.55)
    cv2.line(canvas, (PAD, HEADER_H - 2), (W - PAD, HEADER_H - 2), (70, 55, 45), 1)

    # Panels with a verdict-coloured frame.
    y0 = HEADER_H + PAD
    for i, panel in enumerate((left, right)):
        x0 = PAD + i * (size + PAD)
        canvas[y0:y0 + size, x0:x0 + size] = panel
        cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + size + 1, y0 + size + 1), verdict_col, 3)
    label(canvas, "INPUT", PAD + 10, y0 + 26)
    label(canvas, "DEFECT MAP" if said_bad else "RESULT", PAD * 2 + size + 10, y0 + 26)

    # Footer: verdict badge, details and live statistics.
    fy = y0 + size + PAD
    cv2.rectangle(canvas, (PAD, fy), (W - PAD, H - PAD), PANEL_BG, -1)
    badge = "DEFECT" if said_bad else "OK"
    cv2.rectangle(canvas, (PAD + 14, fy + 16), (PAD + 194, fy + 70), verdict_col, -1)
    centered(canvas, badge, PAD + 104, fy + 55, WHITE, 1.1, 3)
    tx = PAD + 214
    text(canvas, f"[{idx + 1}/{total}]  {item['path'].parent.name} / {item['path'].name}", tx,
         fy + 34, WHITE, 0.6, 1)
    text(canvas, f"score {item['score']:.4f}    threshold {thr:.4f}", tx, fy + 62, ACCENT,
         0.6, 1)
    text(canvas, f"ground truth: {'DEFECT' if item['is_bad'] else 'GOOD'}   ->   "
         f"{'CORRECT' if correct else 'WRONG'}", PAD + 14, fy + 102,
         GREEN if correct else RED, 0.6, 2)
    tp, fn, fp, tn = counts(items, thr)
    text(canvas, f"all {total} images at this threshold:  caught {tp}   missed {fn}   "
         f"false alarms {fp}   correct OK {tn}", PAD + 14, fy + 130, GREY, 0.5, 1)
    return canvas


def main():
    a = parse_args()
    predictor = Predictor.load(a.model, "auto" if a.model.endswith(".pt") else "cpu")
    items = load_all(predictor, a.data)
    if a.shuffle:
        random.Random(a.seed).shuffle(items)
    vmax = predictor.calibration.get("map_vis_max", 1.0)
    max_score = max(i["score"] for i in items) * 1.2
    thr = a.threshold if a.threshold is not None else predictor.threshold
    logo = load_logo(a.logo, HEADER_H - 24)
    print(f"\nModel threshold: {predictor.threshold:.4f}   starting at: {thr:.4f}")

    win = "NextEye inspection viewer"
    if not a.no_show:
        try:
            cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        except cv2.error:
            raise SystemExit(
                "This OpenCV build cannot open windows (opencv-python-headless).\n"
                "Fix:  pip uninstall -y opencv-python-headless opencv-python && "
                "pip install opencv-python\n"
                "Or record without a window:  --no-show --save demo.mp4"
            ) from None
        cv2.createTrackbar("threshold", win, int(thr / max_score * SLIDER_MAX), SLIDER_MAX,
                           lambda v: None)
    writer, idx, paused = None, 0, False
    while 0 <= idx < len(items):
        if not a.no_show:
            thr = cv2.getTrackbarPos("threshold", win) / SLIDER_MAX * max_score
        frame = draw(items[idx], idx, len(items), thr, items, vmax, a.size, paused, logo)
        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         1000 / a.delay, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        if a.no_show:
            idx += 1
            continue
        cv2.imshow(win, frame)
        key = cv2.waitKeyEx(0 if paused else a.delay)
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("a"), 2424832):          # A or left arrow
            idx = max(0, idx - 1)
        elif key in (ord("w"), ord("s")):          # nudge the threshold by 1% of the range
            step = SLIDER_MAX // 100 * (1 if key == ord("w") else -1)
            pos = min(SLIDER_MAX, max(0, cv2.getTrackbarPos("threshold", win) + step))
            cv2.setTrackbarPos("threshold", win, pos)
        elif key in (ord("d"), 2555904) or (key == -1 and not paused):  # D, right arrow, timer
            idx += 1
    if writer:
        writer.release()
        print(f"Video saved to {a.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
