#!/usr/bin/env python3
"""
Standalone headless capture + colour-extraction script for Slow Lamp (no LEDs,
no GPIO, no animation thread, no cv2 GUI window).

Matches integrated/fgc_arnab.py camera setup, foreground-diff extraction, and
cover.py archive.png encoding, while also saving each full captured image PNG
and whole-image 5-colour palette separately for future analysis.

Outputs (inside --out-dir, default: capture_data):
  archive.png        Production 4x3-block PNG archive (5 foreground-diff colours)
  traces.txt         Production Trace text log (compatible with visualizer/)
  images/<ts>.png    Full-resolution lossless RGB capture for every tick
  whole_archive.png  Same 4x3-block PNG format for the 5 whole-image colours
  records.jsonl      Structured JSON log with both diff & whole 5-colour palettes

Usage on Raspberry Pi:
  python3 arnab_scratchpad/local_pi_experiments/capture_only.py --out-dir ~/slowlamp_captures --interval-min 30

Quick single-cycle check (baseline + 1 diff capture after 5 s):
  python3 arnab_scratchpad/local_pi_experiments/capture_only.py --out-dir /tmp/cap_test --interval-min 0.083 --max-captures 2
"""

import argparse
import json
import math
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Production constants (match integrated/fgc_arnab.py & kmeans_lab_medoids_spread.py)
IMAGE_SIZE = (2028, 1520)
EXPOSURE_US = [1000000, 250000, 62500]
COLOUR_GAINS_4200K = (3.04, 1.66)
DIFF_THRESHOLD = 13
NUM_COLORS = 5
OVERSAMPLE_FACTOR = 3
MIN_SPREAD_DIST = 12.0  # CIELAB units

# cover.py archive.png layout constants
BLOCK_W = 4
BLOCK_H = 3
BLOCKS_PER_ROW = 24

_stop_requested = False


def _handle_signal(signum, _frame):
    global _stop_requested
    print(f"\nReceived signal {signum}, finishing current step and exiting...", flush=True)
    _stop_requested = True


# ── Colour extraction (matches integrated/kmeans_lab_medoids_spread.py & fgc_arnab.py) ──

def rgb_to_lab_chroma(rgb):
    """CIELAB chroma sqrt(a^2 + b^2) for a single uint8 RGB triplet (D65 sRGB)."""
    arr = np.array([[rgb[:3]]], dtype=np.float32) / 255.0
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0]
    return float(math.hypot(float(lab[1]), float(lab[2])))


def extract_palette(pixels_rgb, k=NUM_COLORS):
    """Exact algorithm from integrated/kmeans_lab_medoids_spread.py."""
    pixels_rgb = np.asarray(pixels_rgb, dtype=np.uint8).reshape(-1, 3)
    k_over = max(k + 1, k * OVERSAMPLE_FACTOR)
    if len(pixels_rgb) < k_over:
        return np.array([[255, 255, 255]] * k, dtype=np.uint8), np.zeros(k, dtype=np.int64)

    lab = cv2.cvtColor(pixels_rgb[np.newaxis, :, :].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab_flat = lab.reshape(-1, 3).astype(np.float32)

    try:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.2)
        _, labels, centers = cv2.kmeans(
            lab_flat, k_over, None, criteria, 10, cv2.KMEANS_PP_CENTERS
        )
        labels = labels.flatten()
        counts = np.bincount(labels, minlength=k_over)

        candidates_lab = []
        candidates_rgb = []
        sorted_indices = np.argsort(-counts)
        for idx in sorted_indices:
            if counts[idx] == 0:
                continue
            mask = labels == idx
            cluster_lab = lab_flat[mask]
            cluster_rgb = pixels_rgb[mask]
            dists = np.linalg.norm(cluster_lab - centers[idx], axis=1)
            medoid_idx = int(np.argmin(dists))
            candidates_lab.append(cluster_lab[medoid_idx])
            candidates_rgb.append(cluster_rgb[medoid_idx])

        candidates_lab = np.array(candidates_lab)
        candidates_rgb = np.array(candidates_rgb)
        kept_counts = np.array([counts[idx] for idx in sorted_indices if counts[idx] > 0], dtype=np.int64)

        if len(candidates_lab) < k:
            return np.array([[255, 255, 255]] * k, dtype=np.uint8), np.zeros(k, dtype=np.int64)

        selected = [0]
        remaining = list(range(1, len(candidates_lab)))
        while len(selected) < k and remaining:
            best, best_dist = -1, -1.0
            for i in remaining:
                min_d = min(
                    float(np.linalg.norm(candidates_lab[i] - candidates_lab[j]))
                    for j in selected
                )
                if min_d > best_dist:
                    best_dist, best = min_d, i

            if best_dist >= MIN_SPREAD_DIST:
                selected.append(best)
                remaining.remove(best)
            else:
                selected.append(remaining[0])
                remaining.pop(0)

        dominant_colors = np.array([candidates_rgb[i] for i in selected], dtype=np.uint8)
        dominant_counts = np.array([kept_counts[i] for i in selected], dtype=np.int64)

        order = np.argsort(-dominant_counts)
        return dominant_colors[order], dominant_counts[order]
    except Exception as exc:
        print(f"[WARN] extract_palette failed: {exc}", flush=True)
        return np.array([[255, 255, 255]] * k, dtype=np.uint8), np.zeros(k, dtype=np.int64)


def split_vibrant(dominant_colors, counts):
    """Pick the highest-CIELAB-chroma colour as vibrant; remaining 4 as supplemental."""
    vr_idx = 0
    max_chroma = -1.0
    for i, col in enumerate(dominant_colors):
        ch = rgb_to_lab_chroma(col)
        if ch >= max_chroma:
            max_chroma = ch
            vr_idx = i

    vibrant_color = [int(v) for v in dominant_colors[vr_idx]]
    vibrant_count = int(counts[vr_idx])
    other_colors = [[int(v) for v in dominant_colors[i]] for i in range(len(dominant_colors)) if i != vr_idx]
    other_counts = [int(counts[i]) for i in range(len(dominant_colors)) if i != vr_idx]
    return vibrant_color, vibrant_count, other_colors, other_counts


def extract_diff_palette(current_img, previous_img, k=NUM_COLORS):
    """Exact foreground-subtraction + 5-colour extraction from integrated/fgc_arnab.py."""
    diff = cv2.subtract(current_img, previous_img) + cv2.subtract(previous_img, current_img)
    fgmask = (np.max(diff, axis=2) >= DIFF_THRESHOLD).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
    fgimg = cv2.bitwise_and(current_img, current_img, mask=morph)

    pixels = fgimg.reshape(-1, 3)
    img_no_black = pixels[~np.all(pixels == 0, axis=1)]
    changed_pixels = int(len(img_no_black))

    if len(img_no_black) * 3 <= k * OVERSAMPLE_FACTOR * 3:
        white = [255, 255, 255]
        return white, 0, [white] * (k - 1), [0] * (k - 1), changed_pixels

    dom_colors, dom_counts = extract_palette(img_no_black, k=k)
    vr_col, vr_cnt, supp_cols, supp_cnts = split_vibrant(dom_colors, dom_counts)
    return vr_col, vr_cnt, supp_cols, supp_cnts, changed_pixels


def extract_whole_palette(img_rgb, k=NUM_COLORS, max_pixels=200000):
    """Extract 5-colour palette from the entire image (uniformly strided if max_pixels > 0)."""
    pixels = img_rgb.reshape(-1, 3)
    scale = 1.0
    if max_pixels > 0 and len(pixels) > max_pixels:
        stride = max(1, len(pixels) // max_pixels)
        pixels = pixels[::stride]
        scale = float(img_rgb.shape[0] * img_rgb.shape[1]) / float(len(pixels))

    dom_colors, dom_counts = extract_palette(pixels, k=k)
    scaled_counts = np.round(dom_counts * scale).astype(np.int64)
    vr_col, vr_cnt, supp_cols, supp_cnts = split_vibrant(dom_colors, scaled_counts)
    return vr_col, vr_cnt, supp_cols, supp_cnts


# ── cover.py-compatible archive.png writer (atomic, safe against corruption) ──

def _encode_24bit_pixel(val):
    v = int(val) & 0xFFFFFF
    return (v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, 0)


def _encode_color_pixel(rgb):
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), 255)


def _encode_32bit_timestamp(ts_hour):
    v = int(ts_hour)
    return (v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF)


def _get_existing_blocks(filename):
    if not os.path.exists(filename):
        return []
    try:
        img = Image.open(filename).convert("RGBA")
    except Exception as exc:
        bad = f"{filename}.unreadable-{int(time.time())}"
        os.replace(filename, bad)
        print(f"[WARN] Archive {filename} unreadable ({exc}); moved aside to {bad}", flush=True)
        return []

    w, h = img.size
    blocks = []
    for r in range(h // BLOCK_H):
        for c in range(w // BLOCK_W):
            crop = img.crop((c * BLOCK_W, r * BLOCK_H, (c + 1) * BLOCK_W, (r + 1) * BLOCK_H))
            pixels = list(crop.getdata())
            if len(pixels) == 12 and pixels != [(0, 0, 0, 0)] * 12:
                blocks.append(pixels)
    return blocks


def append_cover_archive(filename, vr_col, vr_cnt, supp_cols, supp_cnts, hour_posix, is_fast_track=False):
    """Append one 4x3 block to a cover.py-compatible archive.png atomically."""
    status_pixel = (255, 255, 0, 255) if is_fast_track else (194, 2, 113, 255)
    new_block = [
        # Row 1
        _encode_24bit_pixel(vr_cnt),
        _encode_color_pixel(supp_cols[0]),
        _encode_24bit_pixel(supp_cnts[0]),
        _encode_32bit_timestamp(hour_posix),
        # Row 2
        _encode_color_pixel(supp_cols[3]),
        _encode_color_pixel(vr_col),
        _encode_color_pixel(supp_cols[1]),
        _encode_24bit_pixel(supp_cnts[3]),
        # Row 3
        _encode_24bit_pixel(supp_cnts[2]),
        _encode_color_pixel(supp_cols[2]),
        _encode_24bit_pixel(supp_cnts[1]),
        status_pixel,
    ]

    all_blocks = _get_existing_blocks(filename)
    all_blocks.append(new_block)

    total = len(all_blocks)
    grid_rows = math.ceil(total / BLOCKS_PER_ROW)
    grid_cols = min(total, BLOCKS_PER_ROW)
    out = Image.new("RGBA", (grid_cols * BLOCK_W, grid_rows * BLOCK_H), (0, 0, 0, 0))
    for i, block_pixels in enumerate(all_blocks):
        tile = Image.new("RGBA", (BLOCK_W, BLOCK_H))
        tile.putdata(block_pixels)
        out.paste(tile, ((i % BLOCKS_PER_ROW) * BLOCK_W, (i // BLOCKS_PER_ROW) * BLOCK_H))

    tmp = f"{filename}.tmp"
    with open(tmp, "wb") as f:
        out.save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, filename)
    return total


def format_trace_line(vr_col, vr_cnt, supp_cols, supp_cnts, dt_local):
    """Exact Trace.print_trace() format from integrated/helper_classes.py."""
    main_str = (
        f"mode: vaooo; main_color (rgb) #{vr_cnt}: "
        f"({vr_col[0]}, {vr_col[1]}, {vr_col[2]});"
    )
    supp_parts = "".join(
        f" #{cnt} ({col[0]}, {col[1]}, {col[2]}),"
        for col, cnt in zip(supp_cols, supp_cnts)
    )
    ts_str = dt_local.strftime("%Y-%m-%d %H:%M:%S")
    return f"{main_str} supplemental_colors: [{supp_parts}]; @ {ts_str} \n"


def save_rgb_png_atomic(img_rgb, path):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        Image.fromarray(img_rgb).save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ── Camera backends ──

def detect_default_tuning():
    here = Path(__file__).resolve().parent
    repo_root = Path(__file__).resolve().parents[2]
    model_path = Path("/proc/device-tree/model")
    model = ""
    if model_path.exists():
        model = model_path.read_bytes().decode("utf-8", errors="ignore").lower()
    fname = "imx477_lamp.json" if "pi 5" in model else "imx477_lamp_4b.json"
    for cand in (here / fname, repo_root / "integrated" / fname):
        if cand.exists():
            return str(cand)
    return ""


class PiCameraCapture:
    def __init__(self, tuning_path=""):
        from picamera2 import Picamera2

        if tuning_path:
            print(f"Loading tuning file: {tuning_path}", flush=True)
            tuning = Picamera2.load_tuning_file(tuning_path)
            self.camera = Picamera2(tuning=tuning)
        else:
            print("Using stock Picamera2 tuning", flush=True)
            self.camera = Picamera2()

        cfg = self.camera.create_still_configuration(
            main={"format": "RGB888", "size": IMAGE_SIZE},
            controls={"AwbEnable": False, "ColourGains": COLOUR_GAINS_4200K},
        )
        self.camera.configure(cfg)

    def capture(self):
        frames = []
        self.camera.start(show_preview=False)
        try:
            for exp in EXPOSURE_US:
                self.camera.set_controls({"ExposureTime": exp, "AnalogueGain": 1.0})
                time.sleep(0.05)
                frames.append(self.camera.capture_array())
        finally:
            self.camera.stop()

        mertens = cv2.createMergeMertens()
        fused = mertens.process(frames)
        frame = np.clip(fused * 255.0, 0, 255).astype(np.uint8)
        # Picamera2 RGB888 is BGR in memory; matches integrated/fgc_arnab.py line 307
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self):
        self.camera.close()


class WebcamCapture:
    def __init__(self, index=0):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {index}")

    def capture(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Webcam capture failed")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


class SyntheticCapture:
    """Deterministic synthetic frames for local testing without camera hardware."""
    def __init__(self):
        self.n = 0

    def capture(self):
        img = np.full((240, 320, 3), (180, 175, 165), dtype=np.uint8)
        img[20:100, 20:140] = (40, 90, 170)
        img[120:220, 180:300] = (200, 140, 50)
        if self.n % 2 == 1:
            img[60:180, 80:220] = (210, 55, 65)
            img[140:210, 30:110] = (50, 165, 95)
            img[30:90, 200:290] = (145, 70, 185)
        self.n += 1
        return img

    def close(self):
        pass


# ── Main loop ──

def sleep_until(target_ts):
    while not _stop_requested:
        rem = target_ts - time.time()
        if rem <= 0:
            return
        time.sleep(min(rem, 1.0))


def main():
    parser = argparse.ArgumentParser(description="Slow Lamp headless 30-min capture + colour logger")
    parser.add_argument("--out-dir", default="capture_data", help="Output directory (default: capture_data)")
    parser.add_argument("--interval-min", type=float, default=30.0, help="Minutes between captures (default: 30)")
    parser.add_argument("--start-delay-min", type=float, default=0.0, help="Minutes to wait on startup before first capture (default: 0)")
    parser.add_argument("--tuning", default=None, help="Path to Picamera2 tuning JSON (auto-detected if omitted; pass '' for stock)")
    parser.add_argument("--whole-max-pixels", type=int, default=200000, help="Uniform pixel cap for whole-image k-means (0 = full 3MP, default: 200000)")
    parser.add_argument("--max-captures", type=int, default=0, help="Stop after N captures (0 = run forever)")
    parser.add_argument("--webcam", action="store_true", help="Use OpenCV webcam instead of Picamera2")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic test frames (no camera)")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    out_dir = Path(args.out_dir).expanduser().resolve()
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    archive_png = str(out_dir / "archive.png")
    whole_archive_png = str(out_dir / "whole_archive.png")
    traces_txt = out_dir / "traces.txt"
    records_jsonl = out_dir / "records.jsonl"

    if args.start_delay_min > 0:
        print(
            f"Waiting {args.start_delay_min:g} min before first capture (out -> {out_dir})...",
            flush=True,
        )
        sleep_until(time.time() + args.start_delay_min * 60.0)
        if _stop_requested:
            print("Stopped during startup delay.", flush=True)
            return

    if args.synthetic:
        cam = SyntheticCapture()
    elif args.webcam:
        cam = WebcamCapture()
    else:
        tuning = detect_default_tuning() if args.tuning is None else args.tuning
        cam = PiCameraCapture(tuning_path=tuning)

    interval_s = args.interval_min * 60.0
    previous_img = None
    capture_idx = 0
    next_tick = time.time()

    print(
        f"Started capture_only -> {out_dir} (every {args.interval_min:g} min)",
        flush=True,
    )

    try:
        while not _stop_requested:
            if capture_idx > 0:
                sleep_until(next_tick)
                if _stop_requested:
                    break

            tick_start = time.time()
            # Drift-free scheduling; if a capture overran, skip cleanly ahead
            next_tick = tick_start + interval_s
            dt_local = datetime.now().astimezone()
            ts_unix = int(tick_start)
            hour_posix = ts_unix // 3600
            stamp = dt_local.strftime("%Y%m%d_%H%M%S")

            t0 = time.perf_counter()
            current_img = cam.capture()
            t_cap = time.perf_counter() - t0

            img_rel = f"images/{stamp}.png"
            save_rgb_png_atomic(current_img, str(out_dir / img_rel))

            t1 = time.perf_counter()
            w_vr, w_vr_cnt, w_supp, w_supp_cnt = extract_whole_palette(
                current_img, k=NUM_COLORS, max_pixels=args.whole_max_pixels
            )
            append_cover_archive(
                whole_archive_png, w_vr, w_vr_cnt, w_supp, w_supp_cnt, hour_posix
            )

            diff_record = None
            saved_to_archive = False
            if previous_img is not None:
                d_vr, d_vr_cnt, d_supp, d_supp_cnt, changed_px = extract_diff_palette(
                    current_img, previous_img, k=NUM_COLORS
                )
                diff_record = {
                    "vibrant": {"rgb": d_vr, "count": d_vr_cnt},
                    "supplemental": [
                        {"rgb": c, "count": n} for c, n in zip(d_supp, d_supp_cnt)
                    ],
                    "changed_pixels": changed_px,
                    "empty": d_supp_cnt[0] == 0,
                }
                with open(traces_txt, "a", encoding="utf-8") as tf:
                    tf.write(format_trace_line(d_vr, d_vr_cnt, d_supp, d_supp_cnt, dt_local))
                    tf.flush()

                if d_supp_cnt[0] > 0:
                    append_cover_archive(
                        archive_png, d_vr, d_vr_cnt, d_supp, d_supp_cnt, hour_posix
                    )
                    saved_to_archive = True

            t_ext = time.perf_counter() - t1

            record = {
                "capture_index": capture_idx,
                "timestamp_iso": dt_local.isoformat(timespec="seconds"),
                "timestamp_unix": ts_unix,
                "hour_posix": hour_posix,
                "image_file": img_rel,
                "image_shape": list(current_img.shape[:2]),
                "saved_to_archive_png": saved_to_archive,
                "diff_palette": diff_record,
                "whole_palette": {
                    "vibrant": {"rgb": w_vr, "count": w_vr_cnt},
                    "supplemental": [
                        {"rgb": c, "count": n} for c, n in zip(w_supp, w_supp_cnt)
                    ],
                },
                "timing_s": {
                    "capture": round(t_cap, 3),
                    "extract_and_save": round(t_ext, 3),
                },
            }
            with open(records_jsonl, "a", encoding="utf-8") as rf:
                rf.write(json.dumps(record) + "\n")
                rf.flush()

            if diff_record is None:
                print(
                    f"[{stamp}] baseline saved ({img_rel}) | whole vibrant={w_vr} "
                    f"(cap {t_cap:.2f}s, ext {t_ext:.2f}s)",
                    flush=True,
                )
            else:
                status = "saved archive.png" if saved_to_archive else "empty diff (skipped archive.png)"
                print(
                    f"[{stamp}] #{capture_idx} {status} | diff vibrant={diff_record['vibrant']['rgb']} "
                    f"({diff_record['changed_pixels']} px) | whole vibrant={w_vr} "
                    f"(cap {t_cap:.2f}s, ext {t_ext:.2f}s)",
                    flush=True,
                )

            previous_img = current_img
            capture_idx += 1
            if args.max_captures > 0 and capture_idx >= args.max_captures:
                break
    finally:
        cam.close()
        print("Camera closed cleanly.", flush=True)


if __name__ == "__main__":
    main()
