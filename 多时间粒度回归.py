# 多时间粒度回归分析
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 加载小时级数据
train_hour = pd.read_excel('train_clean.xlsx')
test_hour = pd.read_excel('test_clean.xlsx')

# 将时间列设为索引，以便resample
train_hour = train_hour.set_index('time')
test_hour = test_hour.set_index('time')

# 定义目标变量和特征列（假设目标为 Sal，删除无意义列）
target = 'Sal'
features = [col for col in train_hour.columns if col != target]

# 生成天级数据（取日平均）
train_day = train_hour.resample('D').mean()
test_day = test_hour.resample('D').mean()

# 生成月级数据（取月平均）
train_month = train_hour.resample('M').mean()
test_month = test_hour.resample('M').mean()

# 定义评估函数
def evaluate_model(X_train, y_train, X_test, y_test, name=''):
    # 将训练集和测试集分别清理（避免交叉污染）
    # 清理训练集：删除 y_train 或 X_train 中有 NaN 的行
    train_df = X_train.copy()
    train_df[target] = y_train
    train_df.dropna(inplace=True)
    if len(train_df) == 0:
        print(f"{name}: 训练集无有效样本，跳过")
        return None, None
    X_train_clean = train_df.drop(columns=[target])
    y_train_clean = train_df[target]

    # 清理测试集
    test_df = X_test.copy()
    test_df[target] = y_test
    test_df.dropna(inplace=True)
    if len(test_df) == 0:
        print(f"{name}: 测试集无有效样本，跳过")
        return None, None
    X_test_clean = test_df.drop(columns=[target])
    y_test_clean = test_df[target]

    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='constant', fill_value=0)
    X_train_filled = imputer.fit_transform(X_train_clean)
    X_test_filled = imputer.transform(X_test_clean)

    # 使用支持 NaN 的模型（HistGradientBoostingRegressor）或随机森林
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train_filled, y_train_clean)

    y_pred = model.predict(X_test_filled)
    r2 = r2_score(y_test_clean, y_pred)
    mae = mean_absolute_error(y_test_clean, y_pred)
    print(f"{name}: R2={r2:.4f}, MAE={mae:.4f}  (样本数: 训练{len(X_train_clean)}, 测试{len(X_test_clean)})")
    return r2, mae

# 分别在三个粒度上评估
print("=== 小时粒度 ===")
evaluate_model(train_hour[features], train_hour[target],
               test_hour[features], test_hour[target], "小时")

print("=== 天粒度 ===")
# 天级数据可能样本量减少，需确保特征存在
evaluate_model(train_day[features], train_day[target],
               test_day[features], test_day[target], "天")

print("=== 月粒度 ===")
evaluate_model(train_month[features], train_month[target],
               test_month[features], test_month[target], "月")