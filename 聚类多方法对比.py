# 聚类多方法对比
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, adjusted_rand_score
import warnings

warnings.filterwarnings('ignore')

# 加载数据
print("加载清洗后的数据...")
train = pd.read_excel('train_clean.xlsx')
test = pd.read_excel('test_clean.xlsx')
df = pd.concat([train, test], axis=0, ignore_index=True)
print(f"原始总样本数: {len(df)}")

# 提取时间特征
df['time'] = pd.to_datetime(df['time'])
df['hour'] = df['time'].dt.hour
df['month'] = df['time'].dt.month

# 异常值过滤
initial_len = len(df)
conditions = [
    (df['Temp_C'] >= -5) & (df['Temp_C'] <= 40),
    (df['pH'] >= 6) & (df['pH'] <= 9),
    (df['Sal'] >= 0) & (df['Sal'] <= 40),
    (df['Wujidan'] >= 0) & (df['Wujidan'] <= 20),
    (df['DO_ppm'] >= 0) & (df['DO_ppm'] <= 15),
    (df['Cond_mS'] >= 0) & (df['Cond_mS'] <= 70)
]
for cond in conditions:
    df = df[cond]
print(f"过滤后样本数: {len(df)}，删除了 {initial_len - len(df)} 条异常记录")

# 选择聚类特征
cluster_features = ['Sal', 'Temp_C', 'Wujidan', 'DO_ppm', 'pH', 'Cond_mS']
available_features = [f for f in cluster_features if f in df.columns]
print(f"用于聚类的特征: {available_features}")

X = df[available_features].copy()
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=available_features)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# 定义多种聚类方法
clustering_algorithms = {
    'KMeans (k=8)': KMeans(n_clusters=8, random_state=42, n_init=10),
    'Agglomerative (k=8)': AgglomerativeClustering(n_clusters=8),
    'DBSCAN (eps=0.5, min_samples=10)': DBSCAN(eps=0.5, min_samples=10),
    'GMM (k=8)': GaussianMixture(n_components=8, random_state=42)
}

# 存储结果
results = {}
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(15, 12))
for i, (name, model) in enumerate(clustering_algorithms.items(), 1):
    print(f"\n运行 {name}...")
    try:
        if name.startswith('DBSCAN'):
            labels = model.fit_predict(X_scaled)
            n_clusters_actual = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            print(f"  实际簇数: {n_clusters_actual}, 噪声点: {n_noise}")
        else:
            labels = model.fit_predict(X_scaled)
            n_clusters_actual = len(set(labels))

        if n_clusters_actual >= 2 and len(set(labels)) > 1:
            sil = silhouette_score(X_scaled, labels)
            print(f"  轮廓系数: {sil:.4f}")
        else:
            sil = -1
            print("  无法计算轮廓系数（簇数<2或全噪声）")

        results[name] = {'labels': labels, 'n_clusters': n_clusters_actual, 'silhouette': sil}

        # 绘制PCA降维散点图
        plt.subplot(2, 2, i)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', s=1, alpha=0.6)
        plt.title(f'{name}\n簇数={n_clusters_actual}, 轮廓系数={sil:.3f}')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.colorbar(scatter)
    except Exception as e:
        print(f"  运行失败: {e}")
        plt.subplot(2, 2, i)
        plt.text(0.5, 0.5, f'{name}\n运行失败', ha='center', va='center')
        results[name] = None

plt.tight_layout()
plt.savefig('clustering_comparison_pca.png', dpi=150)
plt.show()

# 对比结果汇总
print("\n===== 聚类方法对比汇总 =====")
print("方法\t\t\t簇数\t轮廓系数")
for name, res in results.items():
    if res is not None:
        print(f"{name:30s}\t{res['n_clusters']}\t{res['silhouette']:.4f}")
    else:
        print(f"{name:30s}\t失败\t-")

# 选择最佳方法（例如轮廓系数最高）并保存标签
best_method = max(results, key=lambda x: results[x]['silhouette'] if results[x] is not None else -1)
print(f"\n最佳聚类方法: {best_method} (轮廓系数={results[best_method]['silhouette']:.4f})")
df['cluster_best'] = results[best_method]['labels']

# 输出最佳方法的各簇均值
print("\n最佳聚类方法的各簇特征均值:")
for i in sorted(set(df['cluster_best'])):
    if i == -1:
        print(f"\n噪声点 (标签-1) 样本数: {sum(df['cluster_best'] == -1)}")
        continue
    print(f"\n簇 {i} 样本数: {sum(df['cluster_best'] == i)}")
    print(df[df['cluster_best'] == i][available_features].mean())

# 保存结果
df.to_excel('clustering_results.xlsx', index=False)
print("\n聚类结果已保存至 clustering_results.xlsx")