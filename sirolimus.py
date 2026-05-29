# 二、西罗莫司项目

#%% md

## 1. 数据处理

#%%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, RepeatedKFold
import pandas as pd
import numpy as np

#%% md

### 1.1 读取数据

#%%

seed=42

# 加载数据
df = pd.read_excel(r"/data/西罗莫司.xlsx")

# 特征列，去除 'Total_Dosage' 列
X = df.drop(columns=['Total_Dosage'])
y = df[['Total_Dosage']]  # 只使用 'Total_Dosage' 作为目标变量

# 将数据集拆分为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

cv = RepeatedKFold(n_splits=10, n_repeats=10, random_state=42)


#%% md

## 2. 跑模型

#%%

import pickle
from tabpfn_extensions import TabPFNRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

#%% md

### 2.1 定义并保存模型

#%%

# 固定参数字典
fixed_params = {
    'random_state': seed,  
}

# 使用逐个调参后的最佳参数训练最终模型
tabpfn_best_model = TabPFNRegressor(**fixed_params)
tabpfn_best_model.fit(X_train, y_train['Total_Dosage'])

# 保存训练好的 tabpfn 模型到 pickle 文件
with open(r'/TabPFN_Model.pkl', 'wb') as model_file:
    pickle.dump(tabpfn_best_model, model_file)

#%% md

### 2.2 计算测试集的评价指标

#%%

# 训练最终模型并预测
tabpfn_y_pred = tabpfn_best_model.predict(X_test)

# 转换为 numpy 数组
y_test_array = y_test.values
tabpfn_y_pred_array = np.array(tabpfn_y_pred)

# 计算回归指标和 Bootstrap CI
rmse = np.sqrt(mean_squared_error(y_test_array, tabpfn_y_pred_array))

r2 = r2_score(y_test_array, tabpfn_y_pred_array)

mae = mean_absolute_error(y_test_array, tabpfn_y_pred_array)

# 格式化为字符串："值 (CI下限, CI上限)"
metrics_test = {
    'Test_RMSE': f"{rmse:.2f}",
    'Test_R2': f"{r2:.2f}",
    'Test_MAE': f"{mae:.2f}",
}

# 保存为 DataFrame
metrics_test_df = pd.DataFrame(metrics_test, index=[0])
metrics_test_df
