#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Capsule bounce trajectory tracker.

Detects white capsules in high-speed video using HSV segmentation,
contour filtering, and bounce segmentation.
"""

import cv2
import numpy as np
import pandas as pd
import logging
import sys
import csv
import time
import os
import glob
import yaml


# ============================================================
# Config loading
# ============================================================
def load_config(path="config.yaml"):
    """Load config from YAML, falling back to defaults."""
    defaults = {
        "detection": {
            "min_area": 400,
            "max_area": 800,
            "min_convexity": 0.6,
            "sat_max": 80,
            "v_min": 180,
            "morph_kernel_size": 5,
        },
        "bounce": {
            "undetected_threshold": 300,
            "min_bounce_frames": 10,
        },
        "mask": {
            "left_percent": 0.18,
            "right_percent": 0.20,
        },
        "runtime": {
            "show_tracking": False,
            "save_video": False,
            "detail_log": False,
            "display_scale": 0.5,
        },
    }
    if os.path.exists(path):
        with open(path, "r", encoding='utf-8') as f:
            user = yaml.safe_load(f) or {}
        # Merge user config into defaults
        for section, keys in user.items():
            if section in defaults and isinstance(keys, dict):
                defaults[section].update(keys)
    return defaults


# ============================================================
# Helper functions
# ============================================================
def progress_bar(current, total, bar_length=40, fps=None, eta=None):
    if total == 0:
        return
    frac = current / total
    filled = int(bar_length * frac)
    bar = "█" * filled + "░" * (bar_length - filled)
    parts = [f"  [{bar}] {frac*100:5.1f}% ({current}/{total})"]
    if fps is not None:
        parts.append(f"  {fps:.1f} fps")
    if eta is not None:
        parts.append(f"  ETA {eta}")
    sys.stdout.write("\r" + "".join(parts))
    sys.stdout.flush()
    if current == total:
        sys.stdout.write("\n")


def apply_roi_mask(image, left_percent, right_percent):
    if image is None:
        return image
    h, w = image.shape[:2]
    if left_percent > 0:
        left_w = int(w * left_percent)
        if left_w > 0:
            image[:, :left_w] = 0
    if right_percent > 0:
        right_w = int(w * right_percent)
        if right_w > 0:
            image[:, w - right_w:] = 0
    return image


def get_capsule_contour_and_angle(frame, cfg, log_detail=False):
    """HSV segmentation, returns contour, center, long-axis angle (0~180°)."""
    det = cfg["detection"]
    mask_cfg = cfg["mask"]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = cv2.inRange(s, 0, det["sat_max"]) & cv2.inRange(v, det["v_min"], 255)
    mask = apply_roi_mask(mask, mask_cfg["left_percent"], mask_cfg["right_percent"])

    kernel_size = det["morph_kernel_size"]
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask_pixel_count = cv2.countNonZero(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    all_candidates = []

    if not contours:
        if log_detail:
            detail = {
                "reason": "no_contours", "mask_pixels": mask_pixel_count,
                "num_candidates": 0, "best_area": 0, "best_convexity": 0,
                "all_candidates": [],
            }
            return None, None, None, detail
        return None, None, None, None

    best_contour = None
    best_area = 0
    best_convexity = 0
    reject_reasons = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0

        candidate_info = {"area": area, "convexity": convexity}

        if area < det["min_area"]:
            candidate_info["rejected"] = f"area<{det['min_area']}"
            reject_reasons.append(candidate_info["rejected"])
            all_candidates.append(candidate_info)
            continue
        if area > det["max_area"]:
            candidate_info["rejected"] = f"area>{det['max_area']}"
            reject_reasons.append(candidate_info["rejected"])
            all_candidates.append(candidate_info)
            continue
        if convexity < det["min_convexity"]:
            candidate_info["rejected"] = f"convexity<{det['min_convexity']}"
            reject_reasons.append(candidate_info["rejected"])
            all_candidates.append(candidate_info)
            continue

        candidate_info["rejected"] = None
        candidate_info["passed"] = True
        all_candidates.append(candidate_info)

        if area > best_area:
            best_area = area
            best_contour = cnt
            best_convexity = convexity

    hsv_stats = {}
    if best_contour is not None:
        cnt_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(cnt_mask, [best_contour], -1, 255, -1)
        hsv_stats = {
            "mean_s": cv2.mean(s, mask=cnt_mask)[0],
            "mean_v": cv2.mean(v, mask=cnt_mask)[0],
        }

    if best_contour is None:
        if log_detail:
            detail = {
                "reason": "no_valid_contour", "mask_pixels": mask_pixel_count,
                "num_candidates": len(all_candidates), "best_area": 0, "best_convexity": 0,
                "all_candidates": all_candidates, "rejects": reject_reasons[:5],
            }
            return None, None, None, detail
        return None, None, None, None

    M = cv2.moments(best_contour)
    if M["m00"] == 0:
        if log_detail:
            detail = {
                "reason": "zero_moment", "mask_pixels": mask_pixel_count,
                "num_candidates": len(all_candidates),
                "best_area": best_area, "best_convexity": best_convexity,
                "all_candidates": all_candidates, "rejects": reject_reasons[:5],
                **hsv_stats,
            }
            return best_contour, None, None, detail
        return best_contour, None, None, None

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    center = (cx, cy)

    rect = cv2.minAreaRect(best_contour)
    (w, h) = rect[1]
    angle = rect[2]
    long_axis_angle = (angle + 90 if w < h else angle) % 180
    if long_axis_angle < 0:
        long_axis_angle += 180

    if log_detail:
        detail = {
            "reason": "detected", "mask_pixels": mask_pixel_count,
            "num_candidates": len(all_candidates),
            "best_area": best_area, "best_convexity": best_convexity,
            "all_candidates": all_candidates,
            "rejects": [], "cx": cx, "cy": cy, **hsv_stats,
        }
        return best_contour, center, long_axis_angle, detail
    return best_contour, center, long_axis_angle, None


def draw_long_axis(frame, center, angle_deg, length=40):
    rad = np.deg2rad(angle_deg)
    dx = int(np.cos(rad) * length)
    dy = int(np.sin(rad) * length)
    cv2.line(frame, (center[0] - dx, center[1] - dy),
             (center[0] + dx, center[1] + dy), (255, 0, 0), 2)


def resize_display(frame, scale):
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))


def write_bounce_csv(bounce_data, bounce_num, out_dir):
    """Write a single bounce segment to its CSV file."""
    bounce_dir = os.path.join(out_dir, f"bounce{bounce_num}")
    os.makedirs(bounce_dir, exist_ok=True)
    df = pd.DataFrame(bounce_data,
                      columns=["frame", "x_px", "y_px", "angle_deg", "detected", "bounce_id"])
    df.to_csv(os.path.join(bounce_dir, "data.csv"), index=False)
    frame_start = df["frame"].min()
    frame_end = df["frame"].max()
    real_count = sum(1 for t in bounce_data if t[4])
    msg = (f"  bounce{bounce_num}: frames {frame_start}-{frame_end} "
           f"({len(df)} total, {real_count} detected, "
           f"{real_count/len(df)*100:.1f}% rate)")
    print(msg)


# ============================================================
# Main processing
# ============================================================
def process_video(video_path, cfg):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(".", video_name)
    os.makedirs(out_dir, exist_ok=True)

    log_file = os.path.join(out_dir, "tracking.log")
    local_log = logging.getLogger(video_name)
    local_log.handlers = []
    local_log.setLevel(logging.INFO)
    local_log.addHandler(logging.FileHandler(log_file, mode="w", encoding="utf-8"))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    local_log.info(f"Video: {width}x{height}, {fps:.2f}fps, {total_frames} frames")
    print(f"\n>>> Processing: {video_path} ({width}x{height}, {fps:.2f}fps, {total_frames} frames)")

    rt = cfg["runtime"]
    out_video = None
    if rt["save_video"]:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_video = cv2.VideoWriter(
            os.path.join(out_dir, "tracked_with_axis.mp4"), fourcc, fps, (width, height))

    frame_idx = 0
    current_bounce = 0
    consecutive_undetected = 0
    bounce_has_detection = False
    start_time = time.time()
    trajectory = []
    current_bounce_data = []
    bounce_done_data = {}

    detail_csv = None
    detail_writer = None
    if rt["detail_log"]:
        detail_csv = open(os.path.join(out_dir, "detection_detail.csv"),
                          "w", newline="", encoding="utf-8")
        detail_writer = csv.writer(detail_csv)
        detail_writer.writerow([
            "frame", "detected", "mask_pixels",
            "best_area", "best_convexity", "mean_s", "mean_v",
            "num_candidates",
            "c1_area", "c1_convexity", "c1_rejected",
            "c2_area", "c2_convexity", "c2_rejected",
            "c3_area", "c3_convexity", "c3_rejected",
            "c4_area", "c4_convexity", "c4_rejected",
            "c5_area", "c5_convexity", "c5_rejected",
            "reject_reason", "cx", "cy", "angle", "bounce_id",
        ])

    bounce_cfg = cfg["bounce"]
    min_bounce = bounce_cfg["min_bounce_frames"]
    undet_thresh = bounce_cfg["undetected_threshold"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        contour, center, angle, detail = get_capsule_contour_and_angle(
            frame, cfg, log_detail=rt["detail_log"])
        detected = center is not None and angle is not None

        if detected:
            consecutive_undetected = 0
            if not bounce_has_detection:
                local_log.info(f"Frame {frame_idx}: bounce{current_bounce} starts")
            bounce_has_detection = True
        else:
            consecutive_undetected += 1
            if consecutive_undetected >= undet_thresh:
                if bounce_has_detection:
                    local_log.info(
                        f"Frame {frame_idx}: bounce{current_bounce} ends, "
                        f"{consecutive_undetected} undetected frames")
                    real_count = sum(1 for t in current_bounce_data if t[4])
                    if real_count >= min_bounce:
                        bounce_done_data[current_bounce] = current_bounce_data
                        write_bounce_csv(bounce_done_data[current_bounce], current_bounce, out_dir)
                    current_bounce_data = []
                    current_bounce += 1
                    bounce_has_detection = False
                consecutive_undetected = 0

        if not detected:
            center = None

        x = center[0] if center else None
        y = center[1] if center else None
        record = (frame_idx, x, y, angle if detected else None, detected, current_bounce)
        trajectory.append(record)
        current_bounce_data.append(record)

        # Detail log
        if rt["detail_log"]:
            reject_info = ""
            if detail.get("rejects"):
                reject_info = "; ".join(detail["rejects"])
            if detail["reason"] == "no_contours":
                reject_info = "no_contours"
            elif detail["reason"] == "no_valid_contour":
                reject_info = "no_valid: " + "; ".join(detail.get("rejects", []))
            elif detail["reason"] == "zero_moment":
                reject_info = "zero_moment"

            all_cands = detail.get("all_candidates", [])
            cand_fields = []
            for i in range(5):
                if i < len(all_cands):
                    c = all_cands[i]
                    cand_fields.extend([f"{c['area']:.1f}", f"{c['convexity']:.3f}",
                                        c.get("rejected", "")])
                else:
                    cand_fields.extend(["", "", ""])

            detail_writer.writerow([
                frame_idx, 1 if detected else 0, detail.get("mask_pixels", 0),
                f"{detail['best_area']:.1f}", f"{detail['best_convexity']:.3f}",
                f"{detail.get('mean_s', ''):.1f}" if detail.get("mean_s") else "",
                f"{detail.get('mean_v', ''):.1f}" if detail.get("mean_v") else "",
                detail["num_candidates"], *cand_fields, reject_info,
                x if x is not None else "", y if y is not None else "",
                f"{angle:.1f}" if angle is not None else "", current_bounce,
            ])

        # Visualization
        if rt["show_tracking"] or rt["save_video"]:
            display = frame.copy()
            mask_cfg = cfg["mask"]
            left_w = int(width * mask_cfg["left_percent"])
            right_w = int(width * mask_cfg["right_percent"])
            if left_w > 0:
                cv2.rectangle(display, (0, 0), (left_w, height), (0, 0, 0), 2)
            if right_w > 0:
                cv2.rectangle(display, (width - right_w, 0), (width, height), (0, 0, 0), 2)

            if detected and contour is not None:
                cv2.drawContours(display, [contour], -1, (0, 255, 0), 2)

            for t in trajectory:
                if t[4] and t[5] == current_bounce and t[1] is not None:
                    cv2.circle(display, (t[1], t[2]), 2, (255, 0, 255), -1)

            if center is not None:
                cv2.circle(display, center, 5, (0, 0, 255), -1)
                if detected and angle is not None:
                    draw_long_axis(display, center, angle, length=40)

            status = "DETECT" if detected else "MISS"
            cv2.putText(display, f"Frame: {frame_idx}   {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, f"Bounce: {current_bounce + 1}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if rt["show_tracking"]:
                resized = resize_display(display, rt["display_scale"])
                cv2.imshow("Capsule Tracking", resized)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                cv2.waitKey(1)
            if rt["save_video"] and out_video:
                out_video.write(display)

        frame_idx += 1
        if frame_idx % 10 == 0:
            elapsed = time.time() - start_time
            fps_val = frame_idx / elapsed
            remaining = (total_frames - frame_idx) / fps_val if fps_val > 0 else 0
            eta_str = time.strftime("%H:%M:%S", time.gmtime(remaining))
            progress_bar(min(frame_idx, total_frames), total_frames, fps=fps_val, eta=eta_str)

    if detail_csv:
        detail_csv.close()

    # Final bounce
    if current_bounce_data:
        real_count = sum(1 for t in current_bounce_data if t[4])
        if real_count >= min_bounce:
            bounce_done_data[current_bounce] = current_bounce_data
            write_bounce_csv(current_bounce_data, current_bounce, out_dir)

    cap.release()
    if out_video:
        out_video.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    kept = len(bounce_done_data)
    print(f"\n    {kept} bounce segment(s) written to {out_dir}/")
    local_log.info(f"Done: {kept} bounce segment(s)")


if __name__ == "__main__":
    cfg = load_config()
    video_files = sorted(glob.glob("*.MOV") + glob.glob("*.mov") + glob.glob("*.MP4") + glob.glob("*.mp4"))
    video_files = sorted(set(video_files))

    if not video_files:
        print("Error: no .MOV files found in current directory")
        sys.exit(1)

    print(f"Found {len(video_files)} video(s):")
    for v in video_files:
        print(f"  - {v}")

    for path in video_files:
        process_video(path, cfg)

    print("\nAll done!")
