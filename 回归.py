# 回归
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 回归模型
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# 忽略警告
import warnings
warnings.filterwarnings('ignore')

# 加载清洗后的数据
print("加载清洗后的数据...")
train = pd.read_excel('train_clean.xlsx')
test = pd.read_excel('test_clean.xlsx')

# 打印数据集的维数
print(f"训练集形状: {train.shape}")
print(f"测试集形状: {test.shape}")

# 选择特征和目标变量
# 目标变量
target_col = 'Wujidan'  # 可修改为营养盐

# 特征列：排除时间列和目标列，其他全部作为特征
# feature_cols = [col for col in train.columns if col not in ['time', target_col]]
exclude_nutrients = ['PO4_Conc', 'NH3_Conc', 'NO2_Conc', 'NO3_Conc']

# 特征列：排除时间列、目标列以及其他营养盐列
feature_cols = [col for col in train.columns if col not in ['time', target_col] + exclude_nutrients]
print(f"特征数量: {len(feature_cols)}")
print(f"目标变量: {target_col}")

# 从训练集和测试集中提取特征矩阵X和标签向量y
X_train = train[feature_cols]
y_train = train[target_col]
X_test = test[feature_cols]
y_test = test[target_col]  # 如果测试集没有真实值，可以只预测不评估

# 检查测试集是否有目标变量
has_y_test = target_col in test.columns
if not has_y_test:
    print("注意: 测试集中没有目标变量，将只输出预测结果，不进行评估。")

# 特征标准化，对训练集进行拟合，学习参数并进行转换，测试集用从训练集学习的参数进行转换
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 定义多个回归模型，用于后面的评估与效果对比
models = {
    'Linear Regression': LinearRegression(), # 线性回归
    'Ridge': Ridge(alpha=1.0), # L2正则化 岭回归
    'Lasso': Lasso(alpha=0.01), #L1正则化 Lasso回归
    'Decision Tree': DecisionTreeRegressor(random_state=42), # 决策树模型
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42), # 集成学习bagging 随机森林模型
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0), # 极端梯度提升
    'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1), # 支持向量机
    'MLP': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42) # 多层感知机回归
}

# 训练并评估模型
results = []
for name, model in models.items():
    print(f"\n训练 {name}...")
    try:
        # 对于某些模型需要先标准化
        if name in ['SVR', 'MLP', 'Ridge', 'Lasso']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled if has_y_test else X_train_scaled)
            # 用MSE,MAE,R^2来评估模型的预测效果
            if has_y_test:
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                print(f"  MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
                results.append({'Model': name, 'MSE': mse, 'MAE': mae, 'R2': r2})
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test if has_y_test else X_train)
            if has_y_test:
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                print(f"  MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
                results.append({'Model': name, 'MSE': mse, 'MAE': mae, 'R2': r2})
    # 捕获异常
    except Exception as e:
        print(f"  模型 {name} 训练失败: {e}")

# 结果汇总与可视化
# 如果有评估结果，转换为DataFrame并按R²降序排序，打印表格
if has_y_test and results:
    results_df = pd.DataFrame(results).sort_values('R2', ascending=False)
    print("\n" + "=" * 50)
    print("模型性能对比（按 R2 排序）:")
    print(results_df.to_string(index=False))

    # 画柱状图对比R²
    positive_df = results_df[results_df['R2'] > 0]
    plt.figure(figsize=(8, 5))
    sns.barplot(data=positive_df, x='R2', y='Model', palette='viridis')
    plt.title(f'R² comparison (target: {target_col})')
    plt.xlabel('R² Score')
    plt.tight_layout()
    plt.savefig('regression_r2_comparison.png', dpi=150)
    plt.show()

    best_model_name = results_df.iloc[0]['Model']
    print(f"\n最佳模型: {best_model_name}")
else:
    # 如果没有测试集标签，只输出测试集预测结果
    print("\n测试集无目标变量，输出各模型预测结果示例：")
    for name, model in models.items():
        if name in ['SVR', 'MLP', 'Ridge', 'Lasso']:
            pred = model.predict(X_test_scaled)
        else:
            pred = model.predict(X_test)
        print(f"{name} 预测值前5个: {pred[:5]}")


# 特征重要性分析,用随机森林
if 'Random Forest' in models and has_y_test:
    rf = models['Random Forest']
    # 重新训练随机森林模型，重要性按降序排列
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    plt.figure(figsize=(12, 8))
    # 绘制水平条形图显示前20个最重要特征，保存并显示
    importances.head(20).plot(kind='barh')
    plt.title('Random Forest Feature Importance (Top 20)')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.show()