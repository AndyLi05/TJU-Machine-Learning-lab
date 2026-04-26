# 数据处理
import pandas as pd
import numpy as np

# 处理数据
# 训练集文件
train_files = {
    'water': '训练集/03.水质数据_训练集.xlsx',
    'current': '训练集/01.海流数据_训练集.xlsx',
    'wave': '训练集/02.波浪数据_训练集.xlsx',
    'meteo': '训练集/04.气象数据_训练集.xlsx',
    'device': '训练集/05.设备状态数据_训练集.xlsx'
}
# 测试集文件
test_files = {
    'water': '测试集/03.水质数据_测试集.xlsx',
    'current': '测试集/01.海流数据_测试集.xlsx',
    'wave': '测试集/02.波浪数据_测试集.xlsx',
    'meteo': '测试集/04.气象数据_测试集.xlsx',
    'device': '测试集/05.设备状态数据_测试集.xlsx'
}

# 时间序列下处理缺失值
class TimeSeriesMissingHandler:
    def __init__(self, time_col='time', window_hours=6, drop_threshold=0.3,
                 interpolate_threshold=0.05, rolling_threshold=0.3):
        self.time_col = time_col
        self.window_hours = window_hours
        self.drop_threshold = drop_threshold
        self.interpolate_threshold = interpolate_threshold
        self.columns_to_drop = []  # 需要删除的列
        self.columns_to_interpolate = []  # 使用插值的列
        self.columns_to_roll = []  # 使用滚动中位数的列

    def fit(self, df_train):
        # 统计每列的缺失率
        missing_ratio = df_train.drop(columns=[self.time_col]).isnull().mean()

        for col, ratio in missing_ratio.items():
            # 如果这一列缺失率大于阈值，则把该列加入需要删除的列中
            if ratio >= self.drop_threshold:
                self.columns_to_drop.append(col)
            # 如果缺失值小于另一阈值，则用线性插值来填充
            elif ratio < self.interpolate_threshold:
                self.columns_to_interpolate.append(col)
            # 否则滚动中位数填充
            else:
                self.columns_to_roll.append(col)

        print(f"将删除的列 ({len(self.columns_to_drop)}): {self.columns_to_drop}")
        print(f"使用线性插值的列 ({len(self.columns_to_interpolate)}): {self.columns_to_interpolate[:5]}...")
        print(f"使用滚动中位数的列 ({len(self.columns_to_roll)}): {self.columns_to_roll[:5]}...")
        return self

    # 使用过去window_hours小时的中位数填充缺失值，不使用未来数据
    def _rolling_median_fill(self, df, col):
        # 确保按时间排序
        df = df.sort_values(self.time_col).copy()
        # 将时间列设为索引，以便使用 rolling 的时间窗口
        df_indexed = df.set_index(self.time_col)
        # 计算滚动中位数（基于过去时间窗口，closed='left' 表示不包括当前时刻）
        rolling_median = df_indexed[col].rolling(
            window=f'{self.window_hours}H',
            min_periods=1,
            closed='left'
        ).median()
        # 填充缺失值
        filled = df_indexed[col].fillna(rolling_median)
        # 如果填充后仍有缺失（比如开头几个点没有历史数据），则用全局中位数填充
        filled = filled.fillna(df_indexed[col].median())
        # 重置索引
        df[col] = filled.values
        return df

    # 对数据集应用缺失值处理（训练集或测试集）
    def transform(self, df):
        df = df.copy()

        # 确保time列是datetime类型
        df['time'] = pd.to_datetime(df['time'])

        # 删除高缺失列
        df.drop(columns=self.columns_to_drop, errors='ignore', inplace=True)

        # 线性插值（基于时间）
        for col in self.columns_to_interpolate:
            if col not in df.columns:
                continue
            # 确保按时间排序
            df = df.sort_values(self.time_col)
            # 临时将 time 设为索引
            df_temp = df.set_index(self.time_col)
            # 对指定列进行时间插值
            df_temp[col] = df_temp[col].interpolate(method='time', limit_direction='both')
            # 将插值结果复制回原 DataFrame
            df[col] = df_temp[col].values

        # 滚动中位数填充
        for col in self.columns_to_roll:
            if col not in df.columns:
                continue
            df = self._rolling_median_fill(df, col)

        # 最后，检查是否还有缺失值
        if df.drop(columns=[self.time_col]).isnull().any().any():
            print("警告：仍有缺失值，使用全局中位数兜底填充")
            for col in df.columns:
                if col != self.time_col and df[col].isnull().any():
                    df[col].fillna(df[col].median(), inplace=True)

        return df

# 数据预处理函数
def load_and_preprocess(filepath):
    df = pd.read_excel(filepath)                     # 读取Excel文件
    df.rename(columns={'DataTime': 'time'}, inplace=True)  # 将列名 'DataTime' 改为 'time'
    df['time'] = pd.to_datetime(df['time'], errors='coerce')  # 转为datetime，无效值变成NaT
    df.dropna(subset=['time'], inplace=True)         # 删除时间列是NaT的行，即无效时间
    df.sort_values('time', inplace=True)             # 按时间从小到大排序
    df.drop_duplicates(subset='time', keep='first', inplace=True)  # 同一时间只保留第一行

    # 将表中的字符串类型数据转换成数值类型
    for col in df.columns:
        if col != 'time':
            # 检查是否为字符串类型
            if df[col].dtype == 'object':
                # 尝试提取数字
                df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)')[0]
                # 转换为数值
                df[col] = pd.to_numeric(df[col], errors='coerce')
            else:
                # 已经是数值类型，直接转换（确保没有其他异常）
                df[col] = pd.to_numeric(df[col], errors='coerce')

    # 删除无分析意义的列
    useless_cols = ['ZDMC', 'Version']  # 无意义的列
    for col in useless_cols:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            print(f"已删除无意义列: {col}")
    return df

# 统一时间，将几个文件中的表格以水质数据采集时间为基准进行合并
def merge_by_time(water_df, other_dfs_dict, tolerance):
    merged = water_df.copy()
    for key, df in other_dfs_dict.items():
        # 删除右表中与左表重复的列（除了 time）
        cols_to_keep = [col for col in df.columns if col not in merged.columns or col == 'time']
        df = df[cols_to_keep]

        merged = pd.merge_asof(
            merged, df,
            on='time',
            direction='nearest',
            tolerance=tolerance
        )
    return merged


# 设置匹配容差
tolerance = pd.Timedelta('1 hour 5 minutes')

# 加载并预处理所有训练集文件
print("加载训练集数据...")
train_water = load_and_preprocess(train_files['water'])
train_current = load_and_preprocess(train_files['current'])
train_wave = load_and_preprocess(train_files['wave'])
train_meteo = load_and_preprocess(train_files['meteo'])
train_device = load_and_preprocess(train_files['device'])

# 加载并预处理所有测试集文件
print("加载测试集数据...")
test_water = load_and_preprocess(test_files['water'])
test_current = load_and_preprocess(test_files['current'])
test_wave = load_and_preprocess(test_files['wave'])
test_meteo = load_and_preprocess(test_files['meteo'])
test_device = load_and_preprocess(test_files['device'])

# 将其他数据放入字典，方便合并
other_train = {
    'current': train_current,
    'wave': train_wave,
    'meteo': train_meteo,
    'device': train_device
}
other_test = {
    'current': test_current,
    'wave': test_wave,
    'meteo': test_meteo,
    'device': test_device
}

# 合并训练集（以水质数据时间为基准）
print("合并训练集...")
train_merged = merge_by_time(train_water, other_train, tolerance)
print(f"训练集合并后形状: {train_merged.shape}")

# 合并测试集
print("合并测试集...")
test_merged = merge_by_time(test_water, other_test, tolerance)
print(f"测试集合并后形状: {test_merged.shape}")

# 缺失值处理
print("初始化缺失值处理器...")
handler = TimeSeriesMissingHandler(
    time_col='time',
    window_hours=6,          # 过去6小时窗口（可根据变量调整）
    drop_threshold=0.9,      # 缺失率>90%则删除该列，这里因为营养盐缺失值较多故该阈值设置比较大，因为营养盐是要观测的指标需保留
    interpolate_threshold=0.05  # 缺失率<5%用线性插值，否则用滚动中位数
)

print("在训练集上拟合缺失值处理策略...")
handler.fit(train_merged)

print("处理训练集缺失值...")
train_clean = handler.transform(train_merged)

print("处理测试集缺失值...")
test_clean = handler.transform(test_merged)

# 检查最终缺失情况
print(f"训练集最终缺失值总数: {train_clean.isnull().sum().sum()}")
print(f"测试集最终缺失值总数: {test_clean.isnull().sum().sum()}")

# 保存清洗后的数据
train_clean.to_excel('train_clean.xlsx', index=False)
test_clean.to_excel('test_clean.xlsx', index=False)
print("清洗后的数据已保存为 train_clean.xlsx 和 test_clean.xlsx")