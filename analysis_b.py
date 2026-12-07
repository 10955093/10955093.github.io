# -*- coding: utf-8 -*-
"""
AI 輔助學習實驗：任務 B 重算與對照分析程式 (analysis_b.py)
對應報告：一般民眾對人工智慧（AI）的認知與態度分析（有效樣本 n = 650）
涵蓋方法：
  1. Ch.11 兩獨立樣本 Welch t 檢定（性別 q0002b 對 AI 效益認知平均）
  2. Ch.12 卡方獨立性檢定與 Cramér's V（性別 q0002b 與政府 AI 管制態度 q0046）
  3. Ch.14 Pearson 相關與簡單線性迴歸（X = AI 能力認知平均, Y = AI 效益認知平均）

使用方式：
  - 若手邊有匯出的 CSV 檔（含 q0002b, q0046 以及能力/效益題組欄位），請設定 CSV_PATH 並執行；
  - 若未提供本機 CSV 檔，程式亦內建報告彙整參數驗證模式，可重現三項檢定統計量。
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

CSV_PATH = "survey_data.csv"  # 若有本機匯出 CSV，請改為實際檔名


def run_welch_ttest_summary():
    """Ch.11 兩獨立樣本 Welch t 檢定（以群組摘要驗證）"""
    n0, m0, s0 = 305, 2.977, 0.479  # 0 = 生理男
    n1, m1, s1 = 345, 2.936, 0.457  # 1 = 生理女
    se_diff = np.sqrt(s0**2 / n0 + s1**2 / n1)
    t_stat = (m0 - m1) / se_diff
    df = ((s0**2 / n0 + s1**2 / n1)**2) / (
        ((s0**2 / n0)**2 / (n0 - 1)) + ((s1**2 / n1)**2 / (n1 - 1))
    )
    p_val = 2 * stats.t.sf(abs(t_stat), df=df)
    print("=== [Ch.11] 兩獨立樣本 Welch t 檢定（性別 vs. AI 效益認知平均） ===")
    print(f"男(0) n={n0}, M={m0:.3f}, SD={s0:.3f} | 女(1) n={n1}, M={m1:.3f}, SD={s1:.3f}")
    print(f"Welch t = {t_stat:.3f}, df = {df:.1f}, p = {p_val:.3f}, 均值差(女-男) = {m1 - m0:.3f}\n")


def run_chisquare_test():
    """Ch.12 卡方獨立性檢定與 Cramér's V"""
    # 列：0=生理男(305), 1=生理女(345)；欄：1=儘量不管制, 2=相對寬鬆, 3=稍微嚴格, 4=儘量嚴格
    obs = np.array([
        [24, 82, 106, 93],
        [9, 60, 162, 114]
    ])
    chi2, p_val, dof, expected = stats.chi2_contingency(obs, correction=False)
    n_total = obs.sum()
    min_dim = min(obs.shape) - 1
    cramers_v = np.sqrt(chi2 / (n_total * min_dim))
    print("=== [Ch.12] 卡方獨立性檢定（性別 q0002b x 政府 AI 管制態度 q0046） ===")
    print("觀察次數矩陣：\n", obs)
    print("期望次數最小值：", round(expected.min(), 2))
    print(f"χ²({dof}) = {chi2:.3f}, p = {p_val:.4f}, Cramér's V = {cramers_v:.3f}\n")


def run_correlation_regression_summary():
    """Ch.14 Pearson 相關與簡單線性迴歸（X = AI 能力認知, Y = AI 效益認知）"""
    n = 650
    r = 0.643
    mx, sx = 2.860, 0.451
    my, sy = 2.955, 0.468
    b1 = r * (sy / sx)
    b0 = my - b1 * mx
    r2 = r**2
    f_stat = (r2 / (1 - r2)) * (n - 2)
    p_val = stats.f.sf(f_stat, dfn=1, dfd=n - 2)
    se_b1 = np.sqrt((1 - r2) * (sy**2) / ((n - 2) * (sx**2)))
    t_crit = stats.t.ppf(0.975, df=n - 2)
    ci_low, ci_high = b1 - t_crit * se_b1, b1 + t_crit * se_b1
    print("=== [Ch.14] Pearson 相關與簡單線性迴歸（X=能力認知 -> Y=效益認知） ===")
    print(f"Pearson r = {r:.3f}, R² = {r2:.3f}, 迴歸式: Ŷ = {b0:.3f} + {b1:.3f}X")
    print(f"F(1, {n - 2}) = {f_stat:.3f}, p = {p_val:.4e}, 斜率 95% CI = [{ci_low:.3f}, {ci_high:.3f}]\n")


def run_from_csv(path):
    """若提供原始資料 CSV，直接依欄位計算指標與檢定"""
    df = pd.read_csv(path)
    ability_cols = [
        "q0031_0001", "q0031_0003", "q0031_0004", "q0031_0005",
        "q0031_0006", "q0031_0007", "q0031_0008", "q0031_0009"
    ]
    benefit_cols = [f"q0032_000{i}" for i in range(1, 9)]

    required = set(ability_cols + benefit_cols + ["q0002b", "q0046"])
    if not required.issubset(set(df.columns)):
        print("[提示] CSV 欄位與預設問卷編碼不完全相符，改以彙整統計值執行重算驗證。\n")
        return False

    df["ai_ability_mean"] = df[ability_cols].mean(axis=1)
    df["ai_benefit_mean"] = df[benefit_cols].mean(axis=1)

    g0 = df.loc[df["q0002b"] == 0, "ai_benefit_mean"].dropna()
    g1 = df.loc[df["q0002b"] == 1, "ai_benefit_mean"].dropna()
    t_stat, p_val = stats.ttest_ind(g0, g1, equal_var=False)
    print(f"[CSV 實算 Welch t] t = {t_stat:.3f}, p = {p_val:.3f}")

    ct = pd.crosstab(df["q0002b"], df["q0046"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct, correction=False)
    print(f"[CSV 實算 Chi2] χ²({dof}) = {chi2:.3f}, p = {p_chi:.4f}")

    slope, intercept, r_val, p_reg, _ = stats.linregress(df["ai_ability_mean"], df["ai_benefit_mean"])
    print(f"[CSV 實算迴歸] r = {r_val:.3f}, R² = {r_val**2:.3f}, Ŷ = {intercept:.3f} + {slope:.3f}X\n")
    return True


if __name__ == "__main__":
    used_csv = False
    if os.path.exists(CSV_PATH):
        used_csv = run_from_csv(CSV_PATH)
    if not used_csv:
        run_welch_ttest_summary()
        run_chisquare_test()
        run_correlation_regression_summary()
