import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# 設定參數
mu = 2.0
sigma = 2.0
n_simulations = 10000
sample_sizes_hist = [1, 5, 30, 100]
sample_sizes_line = [1, 2, 5, 10, 20, 30, 50, 100, 200]

# 設定亂數種子以確保結果可重現
np.random.seed(42)

# 1. 進行模擬並儲存資料
sim_results = {}
summary_records = []

for n in sample_sizes_line:
    # 從平均數為 2 的指數分配中抽取 (10000, n) 矩陣並計算每列平均數
    samples = np.random.exponential(scale=mu, size=(n_simulations, n))
    sample_means = np.mean(samples, axis=1)
    sim_results[n] = sample_means
    
    summary_records.append({
        '樣本數_n': n,
        '模擬平均數': round(np.mean(sample_means), 3),
        '模擬標準差': round(np.std(sample_means, ddof=1), 3),
        '理論標準誤': round(sigma / np.sqrt(n), 3)
    })

# 匯出摘要與模擬數據 CSV (供 Moodle 與 GitHub 繳交)
df_summary = pd.DataFrame(summary_records)
df_summary.to_csv('clt_summary.csv', index=False, encoding='utf-8-sig')
df_raw = pd.DataFrame({f'n_{n}': sim_results[n] for n in sample_sizes_hist})
df_raw.to_csv('clt_simulation_data.csv', index=False, encoding='utf-8-sig')

# 2. 繪製圖表一：不同樣本數的直方圖
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'Noto Sans CJK TC']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('中央極限定理模擬：樣本平均數的分配逐漸接近常態', fontsize=16)

for ax, n in zip(axes.flatten(), sample_sizes_hist):
    data = sim_results[n]
    se = sigma / np.sqrt(n)
    x = np.linspace(0, 6, 300)
    
    ax.hist(data, bins=40, range=(0, 6), density=True, alpha=0.7, edgecolor='white')
    ax.plot(x, norm.pdf(x, mu, se), color='darkorange', lw=2.5, label='理論常態分配')
    ax.axvline(mu, color='tab:blue', linestyle='--', lw=2, label=f'母體平均數 μ={int(mu)}')
    ax.set_title(f'樣本數 n = {n}')
    ax.set_xlabel('樣本平均數')
    ax.set_ylabel('機率密度')
    ax.set_xlim(0, 6)
    ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('clt_histograms.png', dpi=300)

# 3. 繪製圖表二：樣本數與標準誤折線圖
plt.figure(figsize=(10, 6))
sim_stds = [np.std(sim_results[n], ddof=1) for n in sample_sizes_line]
theo_ses = [sigma / np.sqrt(n) for n in sample_sizes_line]

plt.plot(sample_sizes_line, sim_stds, 'o-', lw=2.5, label='模擬標準差')
plt.plot(sample_sizes_line, theo_ses, 's--', lw=2.5, label='理論標準誤 σ/√n')
plt.title('樣本數增加時，樣本平均數的標準誤逐漸下降', fontsize=14)
plt.xlabel('樣本數 n')
plt.ylabel('樣本平均數的標準差')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('clt_standard_error.png', dpi=300)
