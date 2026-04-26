# 周期性分析
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
print("加载清洗后的数据...")
train = pd.read_excel('train_clean.xlsx')
train['time'] = pd.to_datetime(train['time'])

# 提取盐度和营养盐列
target_sal = 'Sal'
nutrient_cols = ['PO4_Conc', 'NH3_Conc', 'NO2_Conc', 'NO3_Conc', 'Wujidan']

# 确保这些列存在
available_nutrients = [col for col in nutrient_cols if col in train.columns]
print(f"可用营养盐列: {available_nutrients}")

# 日周期分析
# 提取小时和月份
train['hour'] = train['time'].dt.hour
train['month'] = train['time'].dt.month

# 计算每小时的平均盐度和营养盐（所有天数的平均）
hourly_sal = train.groupby('hour')[target_sal].mean()
hourly_nutrients = train.groupby('hour')[available_nutrients].mean()

# 绘图：日周期变化
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# 盐度日周期
axes[0].plot(hourly_sal.index, hourly_sal.values, marker='o', linestyle='-', color='b')
axes[0].set_title('盐度日周期变化 (平均每小时)')
axes[0].set_xlabel('小时 (0-23)')
axes[0].set_ylabel('盐度 (Sal)')
axes[0].grid(True)
# 营养盐日周期
if not available_nutrients:
    axes[1].text(0.5, 0.5, '无营养盐数据', ha='center', va='center')
else:
    for col in available_nutrients:
        axes[1].plot(hourly_nutrients.index, hourly_nutrients[col], marker='.', label=col)
    axes[1].set_title('营养盐日周期变化')
    axes[1].set_xlabel('小时 (0-23)')
    axes[1].set_ylabel('浓度')
    axes[1].legend()
    axes[1].grid(True)
plt.tight_layout()
plt.savefig('daily_cycle.png', dpi=150)
plt.show()

# 季节变化分析
# 按月聚合（取每月均值）
cols_to_resample = [target_sal] + available_nutrients
train_monthly = train.set_index('time').resample('M')[cols_to_resample].mean()
train_monthly['month_num'] = train_monthly.index.month

# 绘图：盐度季节变化
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(train_monthly.index, train_monthly[target_sal], marker='o', linestyle='-', color='darkgreen')
ax.set_title('盐度季节变化 (月平均)')
ax.set_xlabel('时间')
ax.set_ylabel('盐度')
ax.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('seasonal_salinity.png', dpi=150)
plt.show()

# 如果有营养盐，绘制季节变化子图
if available_nutrients:
    fig, axes = plt.subplots(len(available_nutrients), 1, figsize=(12, 3*len(available_nutrients)), sharex=True)
    if len(available_nutrients) == 1:
        axes = [axes]
    for i, col in enumerate(available_nutrients):
        axes[i].plot(train_monthly.index, train_monthly[col], marker='s', linestyle='--', color='coral')
        axes[i].set_title(f'{col} 季节变化')
        axes[i].set_ylabel('浓度')
        axes[i].grid(True)
    plt.xlabel('时间')
    plt.tight_layout()
    plt.savefig('seasonal_nutrients.png', dpi=150)
    plt.show()

# STL 周期分解（以盐度为例）
# 需要时间序列完整且等间隔（日数据即可）
train_daily = train.set_index('time').resample('D')[target_sal].mean().dropna()
# 如果数据太少，跳过
if len(train_daily) >= 60:  # 至少两个月
    stl = STL(train_daily, period=7)  # 假设周期为7天
    result = stl.fit()
    fig = result.plot()
    fig.set_size_inches(12, 8)
    plt.suptitle('盐度时间序列 STL 分解 (日数据, 周期=7天)')
    plt.tight_layout()
    plt.savefig('stl_decomposition.png', dpi=150)
    plt.show()
else:
    print("日数据不足60点，跳过STL分解")

# 自相关函数（验证周期）
train_hourly = train.set_index('time').resample('H')[target_sal].mean().dropna()
fig, ax = plt.subplots(figsize=(10, 4))
plot_acf(train_hourly, lags=48, ax=ax)  # 展示48小时
ax.axvline(x=24, color='r', linestyle='--', label='24小时滞后')
ax.legend()
ax.set_title('盐度小时数据的自相关函数 (ACF) - 验证日周期')
plt.tight_layout()
plt.savefig('acf.png', dpi=150)
plt.show()

# 用箱线图展示日变化和季节变化
# 日变化箱线图（展示所有小时的数据分布）
fig, ax = plt.subplots(figsize=(12, 5))
sns.boxplot(data=train, x='hour', y=target_sal, hue='hour', palette='viridis', legend=False, ax=ax)
ax.set_title('盐度按小时的分布 (箱线图)')
ax.set_xlabel('小时')
ax.set_ylabel('盐度')
plt.tight_layout()
plt.savefig('daily_boxplot.png', dpi=150)
plt.show()

# 季节箱线图（按月）
fig, ax = plt.subplots(figsize=(12, 5))
sns.boxplot(data=train, x='month', y=target_sal, hue='month', palette='coolwarm', legend=False, ax=ax)
ax.set_title('盐度按月份的分布 (箱线图)')
ax.set_xlabel('月份')
ax.set_ylabel('盐度')
plt.tight_layout()
plt.savefig('monthly_boxplot.png', dpi=150)
plt.show()

print("周期性分析完成，所有图表已保存。")