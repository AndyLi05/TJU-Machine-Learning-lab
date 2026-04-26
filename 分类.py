# 分类
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

# 加载数据
print("加载清洗后的数据...")
train = pd.read_excel('train_clean.xlsx')
test = pd.read_excel('test_clean.xlsx')
# 这里将原始划分好的训练集和测试集合并，之后按比例重新划分分类所用的训练集和测试集
df = pd.concat([train, test], axis=0, ignore_index=True)
print(f"总样本数: {len(df)}")

# 构造目标变量：无机氮（Wujidan）等级
target_col = 'Wujidan'
if target_col not in df.columns:
    raise ValueError(f"列 {target_col} 不存在，请检查列名")

# 使用三分位数划分为低、中、高三类
q_low = df[target_col].quantile(0.33)
q_high = df[target_col].quantile(0.67)

# 分类函数
def classify_nutrient(val):
    if val <= q_low:
        return 0  # 低
    elif val <= q_high:
        return 1  # 中
    else:
        return 2  # 高

# 生成分类所用的标签列
df['nutrient_class'] = df[target_col].apply(classify_nutrient)
print(f"营养盐 {target_col} 等级分布:\n{df['nutrient_class'].value_counts()}")


# 选择特征：只保留非营养盐的环境因子
# 定义需要排除的列：时间列、目标列、新生成的等级列、无意义列、以及所有营养盐相关列
exclude_cols = [
    'time', target_col, 'nutrient_class', 'ZDMC', 'Version',
    # 营养盐相关列（避免数据泄露）
    'PO4_Conc', 'NH3_Conc', 'NO2_Conc', 'NO3_Conc'
]

feature_cols = [col for col in df.columns if col not in exclude_cols]
print(f"使用特征数量（仅环境因子）: {len(feature_cols)}")
print("特征列表:", feature_cols)

X = df[feature_cols]
y = df['nutrient_class']

# 理论上数据清洗之后应该已经没有缺失值，这里为了稳健再处理一遍
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

# 重新划分训练集和测试集（70% 训练，30% 测试）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"训练集样本: {len(X_train)}, 测试集样本: {len(X_test)}")

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 定义并训练多个分类模型
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}

results = []
best_model = None
best_f1 = 0
best_y_pred = None

for name, model in models.items():
    print(f"\n训练 {name}...")
    if name in ['SVM (RBF)', 'Logistic Regression', 'KNN']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"  准确率: {acc:.4f}, 加权F1: {f1:.4f}")
    results.append({'Model': name, 'Accuracy': acc, 'F1': f1})

    if f1 > best_f1:
        best_f1 = f1
        best_model = name
        best_y_pred = y_pred

print(f"\n最佳模型: {best_model} (F1={best_f1:.4f})")

plt.rcParams['font.sans-serif'] = ['SimHei']   # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 混淆矩阵可视化
cm = confusion_matrix(y_test, best_y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['低', '中', '高'], yticklabels=['低', '中', '高'])
plt.xlabel('预测等级')
plt.ylabel('真实等级')
plt.title(f'混淆矩阵 - {best_model} ')
plt.tight_layout()
plt.savefig('confusion_matrix_env.png', dpi=150)
plt.show()


# 特征重要性（随机森林）
if 'Random Forest' in models:
    rf = models['Random Forest']
    rf.fit(X_train, y_train)
    # 显示对无机氮含量等级影响最大的10个环境特征
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    importances.head(10).plot(kind='barh')
    plt.title('随机森林特征重要性 (环境因子预测无机氮等级)')
    plt.xlabel('重要性')
    plt.tight_layout()
    plt.savefig('classification_feature_importance_env.png', dpi=150)
    plt.show()
    print("\n最重要的5个特征:")
    print(importances.head(5))

# 输出分类报告
print("\n分类报告（最佳模型）:")
print(classification_report(y_test, best_y_pred, target_names=['低', '中', '高']))