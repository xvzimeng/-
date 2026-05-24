import pandas as pd

# 读取 CSV 文件
df = pd.read_csv('collision_analysis_with_r2.csv')

# 定义需要检查的列
r_cols = ['r_x_before', 'r_x_after', 'r_y_before', 'r_y_after', 'r_theta_before', 'r_theta_after']

# 确保这些列是数值类型
for col in r_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 筛选条件：所有 r 的绝对值都大于 0.94 且非空
condition = (df[r_cols].abs() > 0.94).all(axis=1) & df[r_cols].notna().all(axis=1)
filtered_df = df[condition]

# 输出结果
print(f"符合条件的行数：{len(filtered_df)}")
print(filtered_df)

# 保存到新文件（可选）
filtered_df.to_csv('filtered_collision_abs_r_gt_0.94.csv', index=False)