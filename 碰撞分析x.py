#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
半自动碰撞分析器（增强版：输出所有拟合优度 R²）
1. 逐个片段弹出轨迹图，鼠标点击选择碰撞点（可多点）
2. 外推法计算精确碰撞时刻、碰撞点坐标、角度、速度/角速度
3. 输出前后段 x(t), y(t), angle(t) 的线性相关系数 R²
4. 汇总所有结果到 CSV（含 R² 列）
5. 生成 Origin 脚本和 PNG 标记图
"""

import os
import sys
import argparse
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def unwrap_angle(angles_deg):
    """展开角度，避免 0-180° 跳变"""
    angles_rad = np.deg2rad(angles_deg)
    unwrapped = np.unwrap(angles_rad, period=np.pi)
    return np.rad2deg(unwrapped)

def fit_line(x, y):
    """
    线性回归，返回 (slope, intercept, r_squared)
    r_squared = 相关系数 r 的平方，范围 [0,1]
    """
    if len(x) < 2:
        return None, None, None
    slope, intercept, r_value, _, _ = stats.linregress(x, y)
    r_squared = r_value ** 2
    return slope, intercept, r_squared

def compute_collision_by_extrapolation(df, click_frame, pre_n, post_n, use_theta=False):
    """
    根据用户点击的近似帧号，外推精确碰撞时刻及运动参数
    返回字典包含:
        tc, x_tc, y_tc, theta_tc,
        vx_before, vy_before, omega_before,
        vx_after, vy_after, omega_after,
        r_x_before, r_x_after,      # x(t) 拟合 R²
        r_y_before, r_y_after,      # y(t) 拟合 R²
        r_theta_before, r_theta_after  # θ(t) 拟合 R²
    """
    valid = df[df['detected'] == True].copy().sort_values('frame')
    if click_frame not in valid['frame'].values:
        idx = (valid['frame'] - click_frame).abs().idxmin()
    else:
        idx = valid[valid['frame'] == click_frame].index[0]
    pos = valid.index.get_loc(idx)

    pre = valid.iloc[max(0, pos - pre_n):pos]
    post = valid.iloc[pos+1:min(len(valid), pos+1+post_n)]
    if len(pre) < 2 or len(post) < 2:
        return None

    t_pre = pre['frame'].values
    t_post = post['frame'].values
    x_pre = pre['x_px'].values
    y_pre = pre['y_px'].values
    x_post = post['x_px'].values
    y_post = post['y_px'].values
    ang_pre = unwrap_angle(pre['angle_deg'].values)
    ang_post = unwrap_angle(post['angle_deg'].values)

    # 拟合 x(t)
    a_x_pre, b_x_pre, r_x_pre = fit_line(t_pre, x_pre)
    a_x_post, b_x_post, r_x_post = fit_line(t_post, x_post)
    # 拟合 y(t)
    a_y_pre, b_y_pre, r_y_pre = fit_line(t_pre, y_pre)
    a_y_post, b_y_post, r_y_post = fit_line(t_post, y_post)
    # 拟合 angle(t)
    a_theta_pre, b_theta_pre, r_theta_pre = fit_line(t_pre, ang_pre)
    a_theta_post, b_theta_post, r_theta_post = fit_line(t_post, ang_post)

    # 外推依据：x 坐标（默认）或角度
    if use_theta:
        if a_theta_pre is None or a_theta_post is None or a_theta_pre == a_theta_post:
            return None
        tc = (b_theta_post - b_theta_pre) / (a_theta_pre - a_theta_post)
        theta_tc = a_theta_pre * tc + b_theta_pre
        # 碰撞点坐标：用碰撞前 x(t), y(t) 拟合计算
        x_tc = a_x_pre * tc + b_x_pre if a_x_pre is not None else x_pre[-1]
        y_tc = a_y_pre * tc + b_y_pre if a_y_pre is not None else y_pre[-1]
        # 速度（斜率）
        vx_before = a_x_pre if a_x_pre is not None else 0.0
        vy_before = a_y_pre if a_y_pre is not None else 0.0
        omega_before = a_theta_pre if a_theta_pre is not None else 0.0
        vx_after = a_x_post if a_x_post is not None else 0.0
        vy_after = a_y_post if a_y_post is not None else 0.0
        omega_after = a_theta_post if a_theta_post is not None else 0.0
    else:
        # 使用 x 坐标外推（默认）
        if a_x_pre is None or a_x_post is None or a_x_pre == a_x_post:
            return None
        tc = (b_x_post - b_x_pre) / (a_x_pre - a_x_post)
        x_tc = a_x_pre * tc + b_x_pre
        # y 和角度用前段拟合
        y_tc = a_y_pre * tc + b_y_pre if a_y_pre is not None else y_pre[-1]
        theta_tc = a_theta_pre * tc + b_theta_pre if a_theta_pre is not None else ang_pre[-1]
        # 速度
        vx_before = a_x_pre if a_x_pre is not None else 0.0
        vy_before = a_y_pre if a_y_pre is not None else 0.0
        omega_before = a_theta_pre if a_theta_pre is not None else 0.0
        vx_after = a_x_post if a_x_post is not None else 0.0
        vy_after = a_y_post if a_y_post is not None else 0.0
        omega_after = a_theta_post if a_theta_post is not None else 0.0

    return {
        'tc': tc,
        'x_tc': x_tc,
        'y_tc': y_tc,
        'theta_tc': theta_tc,
        'vx_before': vx_before,
        'vy_before': vy_before,
        'vx_after': vx_after,
        'vy_after': vy_after,
        'omega_before': omega_before,
        'omega_after': omega_after,
        'r_x_before': r_x_pre if r_x_pre is not None else np.nan,
        'r_x_after': r_x_post if r_x_post is not None else np.nan,
        'r_y_before': r_y_pre if r_y_pre is not None else np.nan,
        'r_y_after': r_y_post if r_y_post is not None else np.nan,
        'r_theta_before': r_theta_pre if r_theta_pre is not None else np.nan,
        'r_theta_after': r_theta_post if r_theta_post is not None else np.nan,
    }

def plot_and_pick(df, bounce_name, idx, total):
    """绘制轨迹图，返回用户点击的帧号列表"""
    valid = df[df['detected'] == True].sort_values('frame')
    if len(valid) < 3:
        return []
    x = valid['x_px'].values
    y = valid['y_px'].values
    frames = valid['frame'].values

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(x, y, 'b-', alpha=0.7)
    sc = ax.scatter(x, y, c=frames, cmap='viridis', s=30)
    ax.scatter(x[0], y[0], c='green', s=100, marker='o', label='Start')
    ax.scatter(x[-1], y[-1], c='red', s=100, marker='s', label='End')
    ax.set_title(f'[{idx}/{total}] {bounce_name}\nClick on collision point(s), then press Enter or close window')
    ax.set_xlabel('X (px)')
    ax.set_ylabel('Y (px)')
    plt.colorbar(sc, label='Frame')
    ax.legend()
    plt.tight_layout()

    print(f"  >>> 请在图窗口中用鼠标左键点击碰撞点（可多个），完成后按 Enter 键或关闭窗口 <<<")
    pts = plt.ginput(n=-1, timeout=0, show_clicks=True)
    plt.close(fig)

    selected_frames = []
    for (cx, cy) in pts:
        dist = (x - cx)**2 + (y - cy)**2
        nearest_idx = np.argmin(dist)
        selected_frames.append(frames[nearest_idx])
    uniq = []
    for f in selected_frames:
        if f not in uniq:
            uniq.append(f)
    return uniq

def save_origin_script(csv_path, res_list, bounce_name, fps, time_unit):
    """生成 Origin 脚本"""
    out_dir = os.path.dirname(csv_path)
    script_path = os.path.join(out_dir, f"{bounce_name}_collision.ogs")
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(f'// Origin script for {bounce_name}\n')
        f.write(f'fname$ = "{csv_path}";\n')
        f.write('impASC fname:=fname$ options.sparklines:=0 options.delim:=comma;\n')
        f.write('wks.col2.lname$ = "X";\n')
        f.write('wks.col3.lname$ = "Y";\n')
        f.write('plotxy (2,3) plot:=201; // scatter\n')
        f.write('plotxy (2,3) plot:=200 o:=<new>; // line\n')
        for i, res in enumerate(res_list):
            xc = res['x_tc']
            yc = res['y_tc']
            f.write(f'worksheet -s 2;\n')
            f.write('newbook;\n')
            f.write(f'wks.col1.addvalue({xc});\n')
            f.write(f'wks.col2.addvalue({yc});\n')
            f.write('plotxy (1,2) plot:=201;\n')
            f.write('layer.curve.color = color(red);\n')
            f.write('layer.curve.symbolsize = 12;\n')
            f.write('layer.curve.symbolshape = 18;\n')
            f.write(f'label -a "Collision {i+1}\\nt={res["tc"]:.2f} frame";\n')
        label_str = ""
        for i, res in enumerate(res_list):
            label_str += f"Collision {i+1}:\\n  Before: vx={res['vx_before']:.2f}, vy={res['vy_before']:.2f}, ω={res['omega_before']:.2f}\\n  After: vx={res['vx_after']:.2f}, vy={res['vy_after']:.2f}, ω={res['omega_after']:.2f}\\n\\n"
        f.write(f'label -a "{label_str}";\n')
        f.write('layer.xaxis.label.text$ = "X (px)";\n')
        f.write('layer.yaxis.label.text$ = "Y (px)";\n')
        f.write(f'layer.title.text$ = "{bounce_name} - Collision Analysis";\n')
    print(f"  生成 Origin 脚本: {script_path}")

def save_marked_png(df, res_list, bounce_dir, bounce_name):
    """保存 PNG 标记图"""
    valid = df[df['detected'] == True].sort_values('frame')
    x = valid['x_px'].values
    y = valid['y_px'].values
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(x, y, 'b-', alpha=0.7)
    ax.scatter(x, y, c='blue', s=20)
    for res in res_list:
        ax.scatter(res['x_tc'], res['y_tc'], s=200, facecolors='none', edgecolors='red', linewidth=2)
        ax.annotate(f"t={res['tc']:.1f}", (res['x_tc'], res['y_tc']), fontsize=8, color='red')
    ax.set_title(f'{bounce_name} - Collision points')
    ax.set_xlabel('X (px)')
    ax.set_ylabel('Y (px)')
    out_png = os.path.join(bounce_dir, f'{bounce_name}_collisions.png')
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  保存 PNG 标记图: {out_png}")

def process_one_bounce(csv_path, pre_n, post_n, use_theta, fps, time_unit, idx, total):
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    df = df[df['detected'] == True].copy()
    if len(df) < 5:
        print(f"  有效检测点不足5，跳过")
        return []

    bounce_dir = os.path.dirname(csv_path)
    bounce_name = os.path.basename(bounce_dir)
    parent = os.path.basename(os.path.dirname(bounce_dir))
    print(f"\n[{idx}/{total}] 处理 {parent}/{bounce_name}")

    click_frames = plot_and_pick(df, bounce_name, idx, total)
    if not click_frames:
        print("  未选择碰撞点，跳过")
        return []

    results = []
    for cf in click_frames:
        res = compute_collision_by_extrapolation(df, cf, pre_n, post_n, use_theta)
        if res is None:
            print(f"  外推失败 (帧 {cf})")
            continue
        # 单位转换
        if time_unit == 'real' and fps > 0:
            factor = fps
            for key in ['vx_before','vy_before','vx_after','vy_after','omega_before','omega_after']:
                res[key] *= factor
        res['video'] = parent
        res['bounce'] = bounce_name
        res['csv_path'] = csv_path
        results.append(res)

        # 打印拟合优度
        print(f"    碰撞点帧 {cf}:")
        print(f"      x(t):  R²_before={res['r_x_before']:.4f}, R²_after={res['r_x_after']:.4f}")
        print(f"      y(t):  R²_before={res['r_y_before']:.4f}, R²_after={res['r_y_after']:.4f}")
        print(f"      angle: R²_before={res['r_theta_before']:.4f}, R²_after={res['r_theta_after']:.4f}")

    if not results:
        return []

    save_origin_script(csv_path, results, bounce_name, fps, time_unit)
    save_marked_png(df, results, bounce_dir, bounce_name)
    return results

def main():
    parser = argparse.ArgumentParser(description="半自动碰撞分析器（默认使用 x 坐标外推）")
    parser.add_argument("--input", "-i", required=True, help="根目录（递归搜索 bounce*/data.csv）")
    parser.add_argument("--fps", type=float, default=300.0, help="视频帧率（仅当 unit=real 时用于速度转换）")
    parser.add_argument("--unit", choices=['frame','real'], default='frame', help="速度单位")
    parser.add_argument("--pre", type=int, default=5, help="碰撞前拟合帧数")
    parser.add_argument("--post", type=int, default=5, help="碰撞后拟合帧数")
    parser.add_argument("--use_theta", action="store_true", help="使用角度外推（若未加此参数则默认使用 x 坐标外推）")
    parser.add_argument("--use_x", action="store_true", help="使用 x 坐标外推（默认行为，保留该参数仅为兼容）")
    args = parser.parse_args()

    # 默认使用 x 外推：如果 --use_theta 未指定，则 use_theta=False
    # 如果同时指定了 --use_x 或 --use_theta，按 --use_theta 优先（因为它是显式请求角度）
    if args.use_theta:
        use_theta = True
    else:
        use_theta = False

    root_dir = args.input
    if not os.path.isdir(root_dir):
        print(f"错误：文件夹不存在 {root_dir}")
        sys.exit(1)

    csv_files = glob.glob(os.path.join(root_dir, "**", "bounce*", "data.csv"), recursive=True)
    if not csv_files:
        print(f"在 {root_dir} 未找到任何 bounce*/data.csv 文件")
        sys.exit(1)

    total = len(csv_files)
    print(f"找到 {total} 个弹跳片段，将依次处理。")
    print("操作说明：每个片段会弹出轨迹图窗口，请用鼠标左键单击碰撞点（可多点），完成后关闭窗口或按 Enter。")
    print("外推方式：默认使用 x 坐标线性外推；若需使用角度外推，请添加 --use_theta 参数。")

    all_results = []
    for i, csv_path in enumerate(sorted(csv_files), 1):
        res_list = process_one_bounce(csv_path, args.pre, args.post, use_theta, args.fps, args.unit, i, total)
        all_results.extend(res_list)

    if all_results:
        df_out = pd.DataFrame(all_results)
        column_order = [
            'video', 'bounce', 'tc', 'x_tc', 'y_tc', 'theta_tc',
            'vx_before', 'vy_before', 'omega_before',
            'vx_after', 'vy_after', 'omega_after',
            'r_x_before', 'r_x_after',
            'r_y_before', 'r_y_after',
            'r_theta_before', 'r_theta_after',
            'csv_path'
        ]
        df_out = df_out[column_order]
        out_csv = os.path.join(root_dir, "collision_analysis_with_r2.csv")
        df_out.to_csv(out_csv, index=False)
        print(f"\n✅ 分析完成！汇总文件已保存: {out_csv}")
        print("汇总文件包含以下列：", column_order)
    else:
        print("没有成功分析任何碰撞点。")

if __name__ == "__main__":
    main()