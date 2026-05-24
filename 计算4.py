import pandas as pd
import numpy as np

# ======================== 参数设置（单位：米）=======================
H = 0.03                     # 胶囊总长 30 mm = 0.03 m
R = 0.01                     # 端部半球半径 10 mm = 0.01 m
PIXEL_SIZE_M = 1.022e-3      # 1 像素 = 0.001022 米
FPS = 240.0                  # 帧率

# 物理合理性过滤条件
MAX_THETA_DEG = 180.0
MIN_VY_BEFORE = 0.0
MAX_VY_AFTER = 0.0
E_MIN, E_MAX = 0.0, 1.0
MU_MIN, MU_MAX = -10.0, 10.0
# ==========================================================

def normalize_theta(theta_deg):
    """归一化到 [0, 180)"""
    return theta_deg % 180

def compute_X_Y(theta_deg):
    """
    返回接触点相对于质心的坐标 (X, Y)
    X 保留符号，Y 非负
    """
    theta_rad = np.deg2rad(theta_deg)
    X = (H / 2) * np.cos(theta_rad)          # 保留符号
    Y = (H / 2) * np.abs(np.sin(theta_rad)) + R
    return X, Y

def compute_physical(row):
    theta_orig = row['theta_tc']
    theta_norm = normalize_theta(theta_orig)
    if theta_norm < 0 or theta_norm >= MAX_THETA_DEG:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    # 速度转换：像素/帧 -> 米/秒
    vx_b = row['vx_before'] * PIXEL_SIZE_M * FPS
    vy_b = row['vy_before'] * PIXEL_SIZE_M * FPS
    vx_a = row['vx_after']  * PIXEL_SIZE_M * FPS
    vy_a = row['vy_after']  * PIXEL_SIZE_M * FPS
    # 角速度：度/帧 -> 弧度/秒
    omega_b = np.deg2rad(row['omega_before']) * FPS
    omega_a = np.deg2rad(row['omega_after'])  * FPS

    X, Y = compute_X_Y(theta_norm)

    denom = vy_b + omega_b * X
    if abs(denom) < 1e-9:
        e = np.nan
    else:
        e = - (vy_a + omega_a * X) / denom
        if e < E_MIN or e > E_MAX:
            e = np.nan

    delta_vx = vx_a - vx_b
    delta_vy = vy_a - vy_b
    mu = delta_vx / delta_vy if abs(delta_vy) > 1e-9 else np.nan
    if mu is not np.nan and (mu < MU_MIN or mu > MU_MAX):
        mu = np.nan

    delta_omega = omega_a - omega_b
    if abs(delta_omega) < 1e-9:
        I_m = np.nan
    else:
        I_m = (delta_vx * Y + delta_vy * X) / delta_omega
        if I_m < 0:
            I_m = np.nan

    return e, mu, I_m, X, Y

def main():
    input_csv = "filtered_collision_abs_r_gt_0.94.csv"
    output_csv = "collision_analysis_corrected_mm_unit.csv"
    diagnostic_csv = "collision_analysis_diagnostic_mm.csv"

    df = pd.read_csv(input_csv)
    required = ['theta_tc', 'vx_before', 'vy_before', 'vx_after', 'vy_after',
                'omega_before', 'omega_after', 'tc', 'video', 'bounce']
    for col in required:
        if col not in df.columns:
            raise KeyError(f"CSV 缺少列: {col}")

    mask_vy_before = df['vy_before'] > MIN_VY_BEFORE
    mask_vy_after = df['vy_after'] < MAX_VY_AFTER
    mask_tc = df['tc'] >= 0
    valid_mask = mask_vy_before & mask_vy_after & mask_tc

    df_valid = df[valid_mask].copy()
    df_invalid = df[~valid_mask].copy()

    print(f"原始数据行数: {len(df)}")
    print(f"基本过滤后剩余: {len(df_valid)}")
    print(f"剔除行数（速度方向/帧号异常）: {len(df_invalid)}")

    results = []
    for idx, row in df_valid.iterrows():
        e, mu, I_m, X, Y = compute_physical(row)
        if np.isnan(e) and np.isnan(mu) and np.isnan(I_m):
            df_invalid = pd.concat([df_invalid, row.to_frame().T], ignore_index=True)
            continue
        results.append({
            'video': row['video'],
            'bounce': row['bounce'],
            'tc_frame': row['tc'],
            'theta_orig_deg': row['theta_tc'],
            'theta_norm_deg': normalize_theta(row['theta_tc']),
            'X_m': X,
            'Y_m': Y,
            'e': e,
            'mu_eff': mu,
            'I_over_m_m2': I_m,
        })

    df_out = pd.DataFrame(results)
    df_out.to_csv(output_csv, index=False)
    print(f"\n修正结果已保存至: {output_csv}")

    if len(df_invalid) > 0:
        df_invalid[['video','bounce','tc','theta_tc','vy_before','vy_after']].to_csv(diagnostic_csv, index=False)
        print(f"被剔除的数据已保存至: {diagnostic_csv}")

    valid_e = df_out['e'].notna().sum()
    print(f"\n有效的 e 值个数: {valid_e} / {len(df_out)}")
    if valid_e > 0:
        print("\n有效 e 值样例:")
        print(df_out[df_out['e'].notna()][['video','bounce','e','mu_eff']].head(10))
    else:
        print("\n警告：没有计算出任何有效的 e。请检查原始数据中角度是否在合理范围。")

if __name__ == "__main__":
    main()