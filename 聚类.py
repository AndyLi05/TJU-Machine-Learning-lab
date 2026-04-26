# 聚类
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

import warnings
warnings.filterwarnings('ignore')

# 加载数据
print("加载清洗后的数据...")
train = pd.read_excel('train_clean.xlsx')
test = pd.read_excel('test_clean.xlsx')
# 聚类无需划分训练集和测试集，因此合并
df = pd.concat([train, test], axis=0, ignore_index=True)
print(f"原始总样本数: {len(df)}")

# 提取时间特征，将小时和月份作为新列
df['time'] = pd.to_datetime(df['time'])
df['hour'] = df['time'].dt.hour
df['month'] = df['time'].dt.month

# 处理matplot绘图显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']      # 黑体
plt.rcParams['axes.unicode_minus'] = False        # 正常显示负号

# 异常值过滤
initial_len = len(df)

# 定义各参数的合理范围（根据海洋环境常识调整）
conditions = [
    (df['Temp_C'] >= -5) & (df['Temp_C'] <= 40),  # 温度
    (df['pH'] >= 6) & (df['pH'] <= 9),  # pH
    (df['Sal'] >= 0) & (df['Sal'] <= 40),  # 盐度
    (df['Wujidan'] >= 0) & (df['Wujidan'] <= 20),  # 无机氮 mg/L
    (df['DO_ppm'] >= 0) & (df['DO_ppm'] <= 15),  # 溶解氧 mg/L
    (df['Cond_mS'] >= 0) & (df['Cond_mS'] <= 70)  # 电导率 mS/cm
]

# 合并所有条件，更新剔除异常值之后的df
for cond in conditions:
    df = df[cond]

print(f"过滤后样本数: {len(df)}，删除了 {initial_len - len(df)} 条异常记录")

# 选择聚类特征
cluster_features = ['Sal', 'Temp_C', 'Wujidan', 'DO_ppm', 'pH', 'Cond_mS']
# 检查列是否存在
available_features = [f for f in cluster_features if f in df.columns]
print(f"用于聚类的特征: {available_features}")

if len(available_features) < 3:
    raise ValueError("可用特征太少，请检查列名")

# 提取特征数据并处理缺失值
X = df[available_features].copy()
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=available_features)

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# 利用肘部法则寻找KMeans聚类的最佳k值
inertias = []
K_range = range(2, 10)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('聚类数 k')
plt.ylabel('惯性')
plt.title('肘部法则确定最佳k值')
plt.grid(True)
plt.savefig('elbow_method.png', dpi=150)
plt.show()

k = 8
print(f"选择聚类数: {k}")

# KMeans聚类
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

# 统计各簇样本数
print("\n各簇样本数:")
print(df['cluster'].value_counts().sort_index())

# 簇中心可视化（雷达图）
# 获取簇中心（原始尺度）
cluster_centers_scaled = kmeans.cluster_centers_
cluster_centers = scaler.inverse_transform(cluster_centers_scaled)
center_df = pd.DataFrame(cluster_centers, columns=available_features)
center_df['cluster'] = range(k)

# 绘制雷达图
from math import pi


def radar_chart(center_df):
    features = available_features
    N = len(features)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for i in range(k):
        values = center_df.loc[i, features].values.flatten().tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=f'簇 {i}')
        ax.fill(angles, values, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features)
    ax.set_title('各簇特征均值轮廓 (雷达图)')
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
    plt.tight_layout()
    plt.savefig('cluster_radar.png', dpi=150)
    plt.show()


radar_chart(center_df)

# 特征均值条形图
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for idx, feat in enumerate(available_features):
    sns.barplot(data=df, x='cluster', y=feat, ax=axes[idx], palette='viridis')
    axes[idx].set_title(f'{feat} 各簇均值')
    axes[idx].set_xlabel('簇')
plt.tight_layout()
plt.savefig('cluster_feature_means.png', dpi=150)
plt.show()

# PCA降维可视化
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df['pca1'] = X_pca[:, 0]
df['pca2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster', palette='Set1', alpha=0.6)
plt.title('KMeans聚类结果 (PCA降维)')
plt.savefig('cluster_pca.png', dpi=150)
plt.show()

# 簇的时间分布分析
# 各簇在不同月份的比例
month_cluster = pd.crosstab(df['month'], df['cluster'], normalize='index')
month_cluster.plot(kind='bar', stacked=True, figsize=(12, 6), colormap='Set2')
plt.title('各簇在月份中的分布比例')
plt.xlabel('月份')
plt.ylabel('比例')
plt.legend(title='簇')
plt.tight_layout()
plt.savefig('cluster_month_distribution.png', dpi=150)
plt.show()

# 各簇在不同小时的比例
hour_cluster = pd.crosstab(df['hour'], df['cluster'], normalize='index')
hour_cluster.plot(kind='line', marker='o', figsize=(12, 6))
plt.title('各簇在一天中的变化趋势')
plt.xlabel('小时')
plt.ylabel('比例')
plt.legend(title='簇')
plt.grid(True)
plt.tight_layout()
plt.savefig('cluster_hour_distribution.png', dpi=150)
plt.show()

# 输出各簇特征均值
print("\n各簇特征均值（原始单位）:")
for i in range(k):
    print(f"\n簇 {i} 样本数: {sum(df['cluster'] == i)}")
    cluster_mean = df[df['cluster'] == i][available_features].mean()
    print(cluster_mean.to_string())


# 构建海洋状态分类表格
# 计算每个簇的各项指标均值
cluster_profiles = []
for i in range(k):
    cluster_data = df[df['cluster'] == i]
    sal = cluster_data['Sal'].mean()
    temp = cluster_data['Temp_C'].mean()
    wuji = cluster_data['Wujidan'].mean()
    do = cluster_data['DO_ppm'].mean()
    cluster_profiles.append({
        'cluster': i,
        'Sal': sal,
        'Temp_C': temp,
        'Wujidan': wuji,
        'DO_ppm': do
    })

profile_df = pd.DataFrame(cluster_profiles)

# 计算全局中位数作为阈值
sal_median = df['Sal'].median()
temp_median = df['Temp_C'].median()
wuji_median = df['Wujidan'].median()
do_median = df['DO_ppm'].median()


# 定义状态判断函数
def classify_water_mass(sal, temp, wuji, do,
                        sal_m, temp_m, wuji_m, do_m):
    statuses = []

    # 盐度 + 温度组合（主要分类）
    if sal > sal_m and temp < temp_m:
        statuses.append("低温高盐水团")
    elif sal < sal_m and temp > temp_m:
        statuses.append("高温低盐水团")
    elif sal > sal_m and temp > temp_m:
        statuses.append("高温高盐水团（暖盐）")
    elif sal < sal_m and temp < temp_m:
        statuses.append("低温低盐水团（冷淡）")
    else:
        statuses.append("过渡水团")

    # 营养盐特征（无机氮）
    if wuji > wuji_m * 1.2:
        statuses.append("高营养盐")
    elif wuji < wuji_m * 0.8:
        statuses.append("低营养盐")
    else:
        statuses.append("中等营养盐")

    # 溶解氧特征
    if do > do_m * 1.1:
        statuses.append("高溶解氧")
    elif do < do_m * 0.9:
        statuses.append("低溶解氧")
    else:
        statuses.append("中等溶解氧")

    return statuses


# 为每个簇生成状态描述
status_descriptions = {}
status_matrix = {f"簇{i}": [] for i in range(k)}

for i in range(k):
    row = profile_df[profile_df['cluster'] == i].iloc[0]
    statuses = classify_water_mass(
        row['Sal'], row['Temp_C'], row['Wujidan'], row['DO_ppm'],
        sal_median, temp_median, wuji_median, do_median
    )
    status_descriptions[i] = " + ".join(statuses)

    # 记录每个子状态的匹配情况
    for status in statuses:
        if status not in status_matrix[f"簇{i}"]:
            status_matrix[f"簇{i}"].append(status)

# 构建完整的打勾表格
# 定义所有可能的状态类别（作为行索引）
all_statuses = [
    "低温高盐水团",
    "高温低盐水团",
    "高温高盐水团（暖盐）",
    "低温低盐水团（冷淡）",
    "过渡水团",
    "高营养盐",
    "中等营养盐",
    "低营养盐",
    "高溶解氧",
    "中等溶解氧",
    "低溶解氧"
]

# 创建DataFrame，初始填充空字符串
check_df = pd.DataFrame("", index=all_statuses, columns=[f"簇{i}" for i in range(k)])

# 打勾（使用✓符号）
for cluster_idx in range(k):
    matched_statuses = status_matrix[f"簇{cluster_idx}"]
    for status in matched_statuses:
        if status in check_df.index:
            check_df.loc[status, f"簇{cluster_idx}"] = "✓"

# 添加每个簇的详细信息行
detail_rows = pd.DataFrame(index=[
    f"盐度均值", f"温度均值", f"无机氮均值", f"溶解氧均值"
], columns=[f"簇{i}" for i in range(k)])

for i in range(k):
    row = profile_df[profile_df['cluster'] == i].iloc[0]
    detail_rows.loc["盐度均值", f"簇{i}"] = f"{row['Sal']:.2f}"
    detail_rows.loc["温度均值", f"簇{i}"] = f"{row['Temp_C']:.2f}°C"
    detail_rows.loc["无机氮均值", f"簇{i}"] = f"{row['Wujidan']:.3f}"
    detail_rows.loc["溶解氧均值", f"簇{i}"] = f"{row['DO_ppm']:.2f}"

# 输出表格
print("\n" + "=" * 80)
print("海洋状态分类表格（✓表示该簇具备该特征）")
print("=" * 80)

# 使用pandas的样式功能美化输出
from IPython.display import display, HTML

# 如果在控制台运行，直接打印
print("\n【特征匹配表】")
print(check_df.to_string())

print("\n" + "-" * 80)
print("【各簇详细参数】")
print(detail_rows.to_string())

print("\n" + "-" * 80)
print("【综合状态描述】")
for i in range(k):
    print(f"簇{i}: {status_descriptions[i]}")

print("=" * 80)

# 保存为CSV文件
check_df.to_csv("cluster_status_matrix.csv", encoding='utf-8-sig')
detail_rows.to_csv("cluster_details.csv", encoding='utf-8-sig')
print("\n表格已保存为 CSV 文件")