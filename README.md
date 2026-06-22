# Credit Card Fraud Detection — 数据集说明

## 1. 数据集概况

| 项目 | 内容 |
| --- | --- |
| 名称 | Credit Card Fraud Detection |
| 来源 | [Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| 提供方 | Worldline 与布鲁塞尔自由大学 (ULB) 机器学习组 |
| 原始任务 | 通过匿名化交易数据识别欺诈交易 |
| 文件 | `data/creditcard.csv` (约 144 MB, 284,807 条记录 + 1 行表头) |
| 协议 | Open Database License (ODbL) |

> 这份数据来自欧洲持卡人在 **2013 年 9 月** 连续 **2 天** 的信用卡交易记录。

---

## 2. 字段说明

数据共 **31 列**,全部为数值型:

- **`Time`**:当前交易距数据集中第一笔交易的秒数(整型,秒)
- **`Amount`**:该笔交易的金额(可用于成本敏感学习)
- **`V1` ~ `V28`**:由 PCA 降维得到的主成分(已脱敏,无法反推原始业务字段)
- **`Class`**:标签变量
  - `0` → 正常交易
  - `1` → 欺诈交易

> 由于保密原因,数据提供方无法公开原始特征(如商户、商户类别、地理位置等),所以 V1–V28 是经过 PCA 变换后的结果。

---

## 3. 类别分布(极度不平衡)

| Class | 含义 | 数量 | 占比 |
| --- | --- | --- | --- |
| 0 | 正常 | 284,315 | 99.828% |
| 1 | 欺诈 | 492 | 0.172% |

> 正负样本比例约为 **578 : 1**,属于典型的**极端不平衡二分类**问题。

---

## 4. 建模建议

### 4.1 评价指标

普通 `accuracy` 在这种不平衡比例下几乎没有意义(把所有样本都预测为正常也能拿到 99.8% 的准确率)。
推荐指标:

- **PR-AUC (AUPRC)** — 数据提供方首选
- **ROC-AUC** — 辅助参考
- **Recall / Precision / F1**(针对正类)
- **Confusion Matrix** + 业务成本(误报 vs 漏报的成本不同)

### 4.2 数据预处理

- `Time` 和 `Amount` 量纲与 V1–V28 差异较大,**建议标准化 / 归一化**(例如 `RobustScaler` 或 `StandardScaler`)
- 可以构造 `Hour` 特征(从 `Time` 推算小时),挖掘交易的时间模式
- `Amount` 可做对数变换缓解长尾

### 4.3 处理类别不平衡

可选方案(任选一种或组合):

- **下采样 (Undersampling)**:随机丢弃部分负样本,使比例接近 1:1 或 1:k
- **过采样 (Oversampling)**:`SMOTE`、`Borderline-SMOTE`、`ADASYN` 等
- **类别权重**:`class_weight='balanced'`(在 `sklearn` 模型中直接可用)
- **集成方法**:`BalancedRandomForest`、`EasyEnsemble`

> 划分训练/测试集时务必使用 **分层采样 (stratify)**,保证测试集中正样本比例与原始数据一致。

### 4.4 常用基线模型

- Logistic Regression(线性基线,常带 `class_weight='balanced'`)
- Random Forest / XGBoost / LightGBM(树模型对不平衡更鲁棒)
- 简单 MLP / AutoEncoder(异常检测视角)

---

## 5. 引用

如果这份数据用于论文或报告,请引用以下工作:

```text
Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi.
"Calibrating Probability with Undersampling for Unbalanced Classification."
Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
```

---

## 6. 目录

```text
ML/final-exp/
├── data/
│   └── creditcard.csv         # 数据集 (144 MB, 284,807 条交易)
├── fraud_detection.ipynb      # 作业主笔记本(决策树 + 随机森林)
├── environment.yml            # Conda 环境定义
└── README.md                  # 本文档
```

---

## 7. 如何运行

### 7.1 创建 Conda 环境

仓库根目录已经有 `deeplearning` 环境可直接复用;若需要独立环境,使用本目录的 `environment.yml`:

```bash
cd ML/final-exp
conda env create -f environment.yml
conda activate fraud-detection
```

复用已有 `deeplearning` 环境(只需补装 imbalanced-learn):

```bash
conda activate deeplearning
pip install imbalanced-learn
```

### 7.2 启动并运行笔记本

```bash
cd ML/final-exp
jupyter notebook fraud_detection.ipynb
```

浏览器会自动打开笔记本页面,选择 **Cell → Run All**(或逐个运行)。

### 7.3 脚本式执行(可选,无需打开浏览器)

```bash
cd ML/final-exp
jupyter nbconvert --to notebook --execute fraud_detection.ipynb --inplace
```

执行完毕后,`fraud_detection.ipynb` 中所有 Cell 都已运行过,可视化图表会嵌入到 notebook 中。

### 7.4 关键参数

- 随机种子:`RANDOM_STATE = 42`(全局固定,保证可复现)
- 训练/测试划分:分层 8:2(`stratify=y`)
- 不平衡处理:`class_weight='balanced'` + SMOTE(仅训练集)
- 决策树:`max_depth=12, min_samples_leaf=5`
- 随机森林:`n_estimators=200, max_depth=16, min_samples_leaf=2, n_jobs=-1`

### 7.5 预计耗时(MacBook Air, 8 核)

- 数据加载 + 探索:约 10–15 秒
- SMOTE 过采样:约 5–10 秒
- 决策树训练:< 5 秒
- 随机森林训练(200 棵树):约 30–60 秒
- **总时长:约 1–2 分钟**
