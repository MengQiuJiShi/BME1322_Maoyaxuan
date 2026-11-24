# 从是否狭窄到狭窄程度：Cleveland 心脏病数据的分类与回归

## 1. 总体设计

### 1.1 数据来源与读取

课程提供的 heart_cleveland.csv 来自 UCI Heart Disease 的 Cleveland 子集。每行代表一名受检者，13 个特征对应问诊、体检和专项检查，末列 num 来自造影分级。读入 303 行后保留原始行号以匹配 splits.json；行号只用来查找样本。固定五折按是否阳性分层，各测试折为 61、61、61、60、60 例，每人恰好得到一次折外预测。

### 1.2 三种分类预处理方案与对照设置

| 方案（图表代号） | 训练折内的处理 | 用途 |
|---|---|---|
| 课程标准化（course） | 13 列按训练折中位数补全，保留原始编码，全部做 Z-score | 复现课程设置，作为双核比较的主实验 |
| 不标准化（raw） | 同样用中位数补全，保留 13 列的单位和编码 | 与 course 对照，观察只改变尺度的影响 |
| 自选预处理（robust） | 5 个连续量按中位数填补、按中位数和四分位距缩放；cp、restecg、slope、thal 用众数填补再独热编码；二元列及 ca 用众数填补、保留原值 | 复核前期选出的特征表示，第 4 节统一使用单位权重，第 8 节再调整权重和阈值 |

**表 1 解读。** course 与 raw 的差别是标准化；robust 同时改变了编码、填补及缩放，分数差反映整套处理的效果。三套方案用于分类比较。第 5 节的回归树、岭回归和 Lasso 均只做训练折中位数补全，保持原始量纲。课程基线和第 8 节的扩展模型各自按其指定流程计算。

### 1.3 分类与回归任务的定义及依据

Task A 用 num > 0 作为阳性，回答患者是否存在显著狭窄，直接对应初筛后是否进一步检查。Task B 保留 num 的 0–4 级，回答预测偏离了多少级。num 描述造影所见狭窄程度，ca 是显影的主要血管支数。若把 num 改成普通五分类，错一级和错四级在准确率中都会记成一次错误，且最高等级仅有 13 例，逐类成绩更容易波动。

### 1.4 代码与复现

安装 requirements.txt 后，在 assignment4 目录运行：

```bash
python main.py --data-dir ../assignment4-data
```

main.py 核对行号并生成训练折和测试折；classify.py、regress.py、ablations.py 分别运行原分类、回归和消融实验。report_experiments.py 补算三套分类网格、两种预处理删列、只补全回归及其阈值对照；render_results.py、report_tables.py 与 report_sections.py 把结果写入 figures、tables 和正文。完成一次计算后可用 `python main.py --figures-only` 从已保存结果重建报告表格及常规图表，scan_figures.py 读取各配置的结果，重画正文全部 14 张扫描图。每图 66–400 个不同配置，每种配置评估五折。分布图、树结构图和随机划分对照另计。[逐图配置数、数据表与拟合次数](tables/scan_figure_index.csv)回归树、扩展搜索和分位数变换使用种子 42；随机划分对照用 0–9。所有统计变换只在训练折拟合。

## 2. 数据探索

### 2.1 分级分布、医学含义与量纲

<!-- distribution:start -->

| num | 人数 |
| --- | --- |
| 0 | 164 |
| 1 | 55 |
| 2 | 36 |
| 3 | 35 |
| 4 | 13 |

<!-- distribution:end -->

**表 2 解读。** 164 例为阴性，139 例为阳性；其中 4 级仅有 13 例。这既决定了多数类参考线，也说明严重病例的少数大误差值得在回归中单独检查。

![左为五个严重度等级的人数，右为各等级的运动后 ST 段压低分布](figures/dataset.png)

**图 1 解读。** 图中各级的 oldpeak 有重叠。即使这一特征随严重程度呈现差别，单用一个切点也会把部分患者分错。

| 特征 | 医学含义 | 本样本的取值与单位 |
|---|---|---|
| age | 年龄 | 29–77 岁 |
| sex | 性别编码 | 0 女，1 男 |
| cp | 胸痛类型 | 1 典型心绞痛、2 非典型心绞痛、3 非心绞痛性疼痛、4 无症状 |
| trestbps | 入院静息血压 | 94–200 mmHg |
| chol | 血清胆固醇 | 126–564 mg/dL |
| fbs | 空腹血糖是否超过 120 mg/dL | 0 否，1 是 |
| restecg | 静息心电图 | 0 正常，1 ST–T 异常，2 左室肥厚 |
| thalach | 负荷试验达到的最大心率 | 71–202 次/分 |
| exang | 运动诱发心绞痛 | 0 否，1 是 |
| oldpeak | 运动相对静息引起的 ST 段压低 | 0–6.2，课程表未标单位 |
| slope | 峰值运动时 ST 段斜率 | 1 上斜、2 平直、3 下斜 |
| ca | 荧光透视下显影的主要血管支数 | 0–3 支 |
| thal | 心肌灌注显像 | 3 正常、6 固定缺损、7 可逆缺损 |

**表 3 解读。** 血压、胆固醇和心率的数值范围远大于二元列；直接计算欧氏距离时，这些列会占较大权重。thal 的数字表示检查类别，编码间距也会影响距离，这正是比较独热编码的动机。

### 2.2 缺失值分布与填补方法

ca 缺 4 格，thal 缺 2 格，其余列完整。课程基线、不标准化分类和主回归均按训练折中位数补全，以保留全部 303 例并统一基线口径。自选分类表示对离散列改用训练折众数，可直接取得训练中出现过的类别。测试折始终使用对应训练折得到的填充值。

## 3. 复现核对

### 3.1 课程基线模型与固定参数

分类基线包含 KNN（k=5）、高斯朴素贝叶斯、逻辑回归、线性 SVM（C=1）、RBF SVM（C=1，γ=scale）和深度 3 的分类树。回归基线包含普通线性回归、岭回归（α=1）、Lasso（α=0.01）、RBF SVR（C=1）和深度 3 的回归树。课程使用折内中位数填补，两种树、高斯朴素贝叶斯和普通线性回归保留原尺度，其余七种模型做全列标准化。

### 3.2 课程基线复现结果与逐项差值

核对表的三次运行均使用固定参数，最大绝对差取这三次复现与课程值之差。最右列另列后续主实验选中模型在同一指标上的成绩；仅作背景对照的模型只核验复现。

<details>
<summary>展开 11 个模型、45 项指标的三次复现核对表</summary>

<!-- audit:start -->

<table>
<thead>
<tr><th>模型</th><th>指标</th><th>课程基线</th><th>第 1 次</th><th>第 2 次</th><th>第 3 次</th><th>最大绝对差</th><th>结论</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>KNN (k=5)</td><td>accuracy</td><td>0.821803</td><td>0.821803</td><td>0.821803</td><td>0.821803</td><td>2.78689e-07</td><td>通过</td><td rowspan="1">0.821803</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>KNN (k=5)</td><td>precision</td><td>0.824888</td><td>0.824888</td><td>0.824888</td><td>0.824888</td><td>4.95923e-07</td><td>通过</td><td rowspan="1">0.824888</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>KNN (k=5)</td><td>recall</td><td>0.777249</td><td>0.777249</td><td>0.777249</td><td>0.777249</td><td>3.22751e-07</td><td>通过</td><td rowspan="1">0.777249</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>KNN (k=5)</td><td>f1</td><td>0.799504</td><td>0.799504</td><td>0.799504</td><td>0.799504</td><td>4.78034e-07</td><td>通过</td><td rowspan="1">0.799504</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>KNN (k=5)</td><td>auc</td><td>0.881985</td><td>0.881985</td><td>0.881985</td><td>0.881985</td><td>4.04642e-07</td><td>通过</td><td rowspan="1">0.881985</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Naive Bayes</td><td>accuracy</td><td>0.854645</td><td>0.854645</td><td>0.854645</td><td>0.854645</td><td>1.91257e-07</td><td>通过</td><td rowspan="1">0.854645</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Naive Bayes</td><td>precision</td><td>0.863163</td><td>0.863163</td><td>0.863163</td><td>0.863163</td><td>4.14626e-07</td><td>通过</td><td rowspan="1">0.863163</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Naive Bayes</td><td>recall</td><td>0.820106</td><td>0.820106</td><td>0.820106</td><td>0.820106</td><td>1.79894e-07</td><td>通过</td><td rowspan="1">0.820106</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Naive Bayes</td><td>f1</td><td>0.838457</td><td>0.838457</td><td>0.838457</td><td>0.838457</td><td>4.97095e-07</td><td>通过</td><td rowspan="1">0.838457</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Naive Bayes</td><td>auc</td><td>0.902211</td><td>0.902211</td><td>0.902211</td><td>0.902211</td><td>4.01956e-07</td><td>通过</td><td rowspan="1">0.902211</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Logistic Regression</td><td>accuracy</td><td>0.831585</td><td>0.831585</td><td>0.831585</td><td>0.831585</td><td>3.00546e-07</td><td>通过</td><td rowspan="1">0.831585</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Logistic Regression</td><td>precision</td><td>0.830438</td><td>0.830438</td><td>0.830438</td><td>0.830438</td><td>4.41002e-07</td><td>通过</td><td rowspan="1">0.830438</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Logistic Regression</td><td>recall</td><td>0.798413</td><td>0.798413</td><td>0.798413</td><td>0.798413</td><td>3.01587e-07</td><td>通过</td><td rowspan="1">0.798413</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Logistic Regression</td><td>f1</td><td>0.812617</td><td>0.812617</td><td>0.812617</td><td>0.812617</td><td>4.31842e-07</td><td>通过</td><td rowspan="1">0.812617</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Logistic Regression</td><td>auc</td><td>0.911631</td><td>0.911631</td><td>0.911631</td><td>0.911631</td><td>3.08161e-07</td><td>通过</td><td rowspan="1">0.911631</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>SVM (linear)</td><td>accuracy</td><td>0.834863</td><td>0.834863</td><td>0.834863</td><td>0.834863</td><td>3.87978e-07</td><td>通过</td><td rowspan="1">0.834863</td><td rowspan="1">0.851366</td></tr>
<tr><td>SVM (linear)</td><td>precision</td><td>0.836711</td><td>0.836711</td><td>0.836711</td><td>0.836711</td><td>2.59755e-07</td><td>通过</td><td rowspan="1">0.836711</td><td rowspan="1">0.886642</td></tr>
<tr><td>SVM (linear)</td><td>recall</td><td>0.798413</td><td>0.798413</td><td>0.798413</td><td>0.798413</td><td>3.01587e-07</td><td>通过</td><td rowspan="1">0.798413</td><td rowspan="1">0.776984</td></tr>
<tr><td>SVM (linear)</td><td>f1</td><td>0.815262</td><td>0.815262</td><td>0.815262</td><td>0.815262</td><td>1.84263e-08</td><td>通过</td><td rowspan="1">0.815262</td><td rowspan="1">0.825871</td></tr>
<tr><td>SVM (linear)</td><td>auc</td><td>0.910463</td><td>0.910463</td><td>0.910463</td><td>0.910463</td><td>1.30672e-08</td><td>通过</td><td rowspan="1">0.910463</td><td rowspan="1">0.913169</td></tr>
<tr><td>SVM (RBF)</td><td>accuracy</td><td>0.838087</td><td>0.838087</td><td>0.838087</td><td>0.838087</td><td>4.31694e-07</td><td>通过</td><td rowspan="1">0.838087</td><td rowspan="1">0.841475</td></tr>
<tr><td>SVM (RBF)</td><td>precision</td><td>0.852606</td><td>0.852606</td><td>0.852606</td><td>0.852606</td><td>1.34606e-07</td><td>通过</td><td rowspan="1">0.852606</td><td rowspan="1">0.849461</td></tr>
<tr><td>SVM (RBF)</td><td>recall</td><td>0.783862</td><td>0.783862</td><td>0.783862</td><td>0.783862</td><td>4.33862e-07</td><td>通过</td><td rowspan="1">0.783862</td><td rowspan="1">0.798413</td></tr>
<tr><td>SVM (RBF)</td><td>f1</td><td>0.815278</td><td>0.815278</td><td>0.815278</td><td>0.815278</td><td>1.18108e-07</td><td>通过</td><td rowspan="1">0.815278</td><td rowspan="1">0.821110</td></tr>
<tr><td>SVM (RBF)</td><td>auc</td><td>0.897508</td><td>0.897508</td><td>0.897508</td><td>0.897508</td><td>4.34263e-07</td><td>通过</td><td rowspan="1">0.897508</td><td rowspan="1">0.911555</td></tr>
<tr><td>Decision Tree (d=3)</td><td>accuracy</td><td>0.778634</td><td>0.778634</td><td>0.778634</td><td>0.778634</td><td>1.20219e-07</td><td>通过</td><td rowspan="1">0.778634</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Decision Tree (d=3)</td><td>precision</td><td>0.766305</td><td>0.766305</td><td>0.766305</td><td>0.766305</td><td>2.89692e-07</td><td>通过</td><td rowspan="1">0.766305</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Decision Tree (d=3)</td><td>recall</td><td>0.74709</td><td>0.74709</td><td>0.74709</td><td>0.74709</td><td>5.29101e-08</td><td>通过</td><td rowspan="1">0.747090</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Decision Tree (d=3)</td><td>f1</td><td>0.755238</td><td>0.755238</td><td>0.755238</td><td>0.755238</td><td>3.68922e-07</td><td>通过</td><td rowspan="1">0.755238</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Decision Tree (d=3)</td><td>auc</td><td>0.809088</td><td>0.809088</td><td>0.809088</td><td>0.809088</td><td>2.7862e-07</td><td>通过</td><td rowspan="1">0.809088</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Linear Regression</td><td>r2</td><td>0.522537</td><td>0.522537</td><td>0.522537</td><td>0.522537</td><td>3.30651e-07</td><td>通过</td><td rowspan="1">0.522537</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Linear Regression</td><td>mae</td><td>0.634911</td><td>0.634911</td><td>0.634911</td><td>0.634911</td><td>1.66405e-07</td><td>通过</td><td rowspan="1">0.634911</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Linear Regression</td><td>rmse</td><td>0.842442</td><td>0.842442</td><td>0.842442</td><td>0.842442</td><td>4.38198e-07</td><td>通过</td><td rowspan="1">0.842442</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Ridge (alpha=1)</td><td>r2</td><td>0.52276</td><td>0.52276</td><td>0.52276</td><td>0.52276</td><td>4.95412e-07</td><td>通过</td><td rowspan="1">0.522760</td><td rowspan="1">只补全 0.525690</td></tr>
<tr><td>Ridge (alpha=1)</td><td>mae</td><td>0.634785</td><td>0.634785</td><td>0.634785</td><td>0.634785</td><td>3.33555e-07</td><td>通过</td><td rowspan="1">0.634785</td><td rowspan="1">只补全 0.634185</td></tr>
<tr><td>Ridge (alpha=1)</td><td>rmse</td><td>0.842275</td><td>0.842275</td><td>0.842275</td><td>0.842275</td><td>2.87874e-07</td><td>通过</td><td rowspan="1">0.842275</td><td rowspan="1">只补全 0.839423</td></tr>
<tr><td>Lasso (alpha=0.01)</td><td>r2</td><td>0.525461</td><td>0.525461</td><td>0.525461</td><td>0.525461</td><td>2.96863e-07</td><td>通过</td><td rowspan="1">0.525461</td><td rowspan="1">只补全 0.525123</td></tr>
<tr><td>Lasso (alpha=0.01)</td><td>mae</td><td>0.632992</td><td>0.632992</td><td>0.632992</td><td>0.632992</td><td>4.03063e-07</td><td>通过</td><td rowspan="1">0.632992</td><td rowspan="1">只补全 0.633053</td></tr>
<tr><td>Lasso (alpha=0.01)</td><td>rmse</td><td>0.840237</td><td>0.840237</td><td>0.840237</td><td>0.840237</td><td>3.51217e-07</td><td>通过</td><td rowspan="1">0.840237</td><td rowspan="1">只补全 0.840110</td></tr>
<tr><td>SVR (RBF, C=1)</td><td>r2</td><td>0.43059</td><td>0.43059</td><td>0.43059</td><td>0.43059</td><td>9.5666e-08</td><td>通过</td><td rowspan="1">0.430590</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>SVR (RBF, C=1)</td><td>mae</td><td>0.65973</td><td>0.65973</td><td>0.65973</td><td>0.65973</td><td>3.25917e-07</td><td>通过</td><td rowspan="1">0.659730</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>SVR (RBF, C=1)</td><td>rmse</td><td>0.913401</td><td>0.913401</td><td>0.913401</td><td>0.913401</td><td>4.58872e-07</td><td>通过</td><td rowspan="1">0.913401</td><td rowspan="1">仅作复现对照</td></tr>
<tr><td>Regression Tree (d=3)</td><td>r2</td><td>0.29215</td><td>0.29215</td><td>0.29215</td><td>0.29215</td><td>1.58493e-07</td><td>通过</td><td rowspan="1">0.292150</td><td rowspan="1">深度扫描 0.292150</td></tr>
<tr><td>Regression Tree (d=3)</td><td>mae</td><td>0.712077</td><td>0.712077</td><td>0.712077</td><td>0.712077</td><td>1.39336e-07</td><td>通过</td><td rowspan="1">0.712077</td><td rowspan="1">深度扫描 0.712077</td></tr>
<tr><td>Regression Tree (d=3)</td><td>rmse</td><td>1.0139</td><td>1.0139</td><td>1.0139</td><td>1.0139</td><td>3.5986e-07</td><td>通过</td><td rowspan="1">1.013903</td><td rowspan="1">深度扫描 1.013903</td></tr>
</tbody>
</table>

<!-- audit:end -->

**表 4 解读。** 分类 30 项、回归 15 项在三次运行中均一致。

</details>

最大绝对差约 0.00000050，处于课程输出的舍入量级；没有差值超过 0.01 的项目。

保持课程预处理，只调参时，回归树的最佳深度仍为 3，R² 保持 0.2921；岭回归将 α 从 1 调至 10，R² 从 0.5228 升至 0.5243。[分类扫描表](Baseline/Result/Test_A/Hyperparameter_Sweep.xlsx)与[回归扫描表](Baseline/Result/Test_B/Hyperparameter_Sweep.xlsx)列出各档取值。

## 4. Test A 分类实验

### 4.1 全列标准化下线性核与 RBF 核的性能比较

明细表末两列标明参照配置及其指标，合并的单元格适用于相邻各行。对三种分类表示，固定参照取对应表示下的 C=1，RBF 同时固定 γ=scale。涉及其他模型或评估口径时，表内另行标明。

先固定课程预处理、C=1 和默认判别阈值，RBF 使用 γ=scale。

<!-- matched_fixed:start -->

<table>
<thead>
<tr><th>kernel</th><th>accuracy</th><th>precision</th><th>recall</th><th>f1</th><th>auc</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>linear</td><td>0.834863</td><td>0.836711</td><td>0.798413</td><td>0.815262</td><td>0.910463</td><td rowspan="1">course linear C=1 AUC 0.9105</td><td rowspan="1">course linear AUC 0.9132</td></tr>
<tr><td>rbf</td><td>0.838087</td><td>0.852606</td><td>0.783862</td><td>0.815278</td><td>0.897508</td><td rowspan="1">course rbf C=1 AUC 0.8975</td><td rowspan="1">course rbf AUC 0.9116</td></tr>
</tbody>
</table>

<!-- matched_fixed:end -->

**表 5 解读。** 默认线性核在 AUC 上领先 0.0130，RBF 的准确率高约 0.32 个百分点。初筛中排序与阈值决策承担不同任务，本节预先以**五折平均 AUC**选参，同分再比准确率。细扫后线性核 AUC 为 0.9132，RBF 为 0.9116；线性核的默认阈值准确率也更高（85.14% 对 84.15%），本节选线性核。这个差距不足以说明非线性核普遍占优。

### 4.2 三种预处理下 RBF 核的 C 与 γ 联合扫描

每种预处理都用相同的 20 个 C × 20 个 γ（含 scale），每组跑五折，各得到 400 组。类别权重相同、阈值固定为 0。表中保留每种表示的 AUC 最优点，热力图使用同一色标。[逐组合训练与验证结果](tables/matched_svm.csv)

<!-- matched_rbf:start -->

<table>
<thead>
<tr><th>mode</th><th>C</th><th>gamma</th><th>train_auc</th><th>auc</th><th>accuracy</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>robust</td><td>100</td><td>0.0001</td><td>0.92806</td><td>0.922995</td><td>0.864699</td><td rowspan="1">robust rbf C=1 AUC 0.9029</td><td rowspan="1">robust rbf AUC 0.9230</td></tr>
<tr><td>course</td><td>20</td><td>0.003</td><td>0.927382</td><td>0.911555</td><td>0.841475</td><td rowspan="1">course rbf C=1 AUC 0.8975</td><td rowspan="1">course rbf AUC 0.9116</td></tr>
<tr><td>raw</td><td>100</td><td>scale</td><td>0.890486</td><td>0.87431</td><td>0.808361</td><td rowspan="1">raw rbf C=1 AUC 0.7498</td><td rowspan="1">raw rbf AUC 0.8743</td></tr>
</tbody>
</table>

<!-- matched_rbf:end -->

**表 6 解读。** 全列标准化选 C=20、γ=0.003；不标准化选 C=100、γ=scale；自选表示选 C=100、γ=0.0001。后两者的 C 落在网格上边界，结论限于已扫描范围。scale 由各训练折变换后的维度和总体方差计算。

![课程全列标准化下的 rbf 扫描，400 个配置](figures/scan_rbf_course.png)

**图 2 解读。** 横轴为 γ，纵轴为 C，颜色表示五折验证 AUC。方框位于 C=20、γ=0.003（AUC 0.9116）；沿 C=10 这一行，γ 从 0.01 增至 10 时，验证 AUC 从 0.9049 降到 0.7142。相同的违例惩罚下，缩小每个训练点的影响范围会削弱对新患者的排序能力。

![原量纲只补全下的 rbf 扫描，400 个配置](figures/scan_rbf_raw.png)

**图 3 解读。** 保留原量纲后，最高验证 AUC 为 0.8743，出现在 C=100、γ=scale。固定 C=10、γ=10 时，AUC 只有 0.5000；血压、胆固醇等大数值列放大了样本间的平方距离，同样的 γ 在这里会产生更局部的核。

![稳健缩放与独热编码下的 rbf 扫描，400 个配置](figures/scan_rbf_robust.png)

**图 4 解读。** 稳健缩放与独热编码下，C=100、γ=0.0001 取得最高验证 AUC 0.9230。这个点落在 C 的扫描上界；它说明较小的 γ 与较大的 C 在当前网格中配合较好，图中没有给出继续增大 C 后的结果。

<details>
<summary>固定课程标准化和 C=10，展开每个 γ 的训练与验证 AUC</summary>

<!-- gamma_rows:start -->

<table>
<thead>
<tr><th>gamma</th><th>train_auc</th><th>auc</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>scale</td><td>0.998694</td><td>0.884454</td><td rowspan="20">course rbf C=1 AUC 0.8975</td><td rowspan="20">course rbf AUC 0.9116</td></tr>
<tr><td>1e-06</td><td>0.911338</td><td>0.907909</td></tr>
<tr><td>3e-06</td><td>0.911435</td><td>0.907909</td></tr>
<tr><td>1e-05</td><td>0.911489</td><td>0.907686</td></tr>
<tr><td>0.0001</td><td>0.912792</td><td>0.907471</td></tr>
<tr><td>0.001</td><td>0.91966</td><td>0.909077</td></tr>
<tr><td>0.002</td><td>0.920497</td><td>0.908426</td></tr>
<tr><td>0.003</td><td>0.922911</td><td>0.908512</td></tr>
<tr><td>0.005</td><td>0.9283</td><td>0.910451</td></tr>
<tr><td>0.007</td><td>0.933541</td><td>0.909314</td></tr>
<tr><td>0.01</td><td>0.941133</td><td>0.904939</td></tr>
<tr><td>0.015</td><td>0.952572</td><td>0.899696</td></tr>
<tr><td>0.02</td><td>0.96228</td><td>0.894476</td></tr>
<tr><td>0.03</td><td>0.974848</td><td>0.883538</td></tr>
<tr><td>0.05</td><td>0.989468</td><td>0.887025</td></tr>
<tr><td>0.075</td><td>0.997745</td><td>0.88468</td></tr>
<tr><td>0.1</td><td>0.999959</td><td>0.887087</td></tr>
<tr><td>0.2</td><td>1</td><td>0.879334</td></tr>
<tr><td>1</td><td>1</td><td>0.803155</td></tr>
<tr><td>10</td><td>1</td><td>0.714213</td></tr>
</tbody>
</table>

<!-- gamma_rows:end -->

**表 7 解读。** γ 从 0.01 增至 10 时，训练 AUC 从 0.9411 增至 1.0000，验证 AUC 从 0.9049 降至 0.7142。

</details>

RBF 核取 exp(−γ‖x−x′‖²)，过大的 γ 使相似度随距离迅速衰减，训练点周围很小的邻域就能决定训练排序，新患者却难以得到可靠分数。

### 4.3 三种预处理下线性核的 C 扫描与敏感性

<details>
<summary>展开三种预处理的逐档验证 AUC</summary>

<!-- linear_rows:start -->

<table>
<thead>
<tr><th>C</th><th>course</th><th>raw</th><th>robust</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>0.001</td><td>0.907902</td><td>0.835345</td><td>0.917289</td><td rowspan="70">course linear C=1 AUC 0.9105；raw linear C=1 AUC 0.9087；robust linear C=1 AUC 0.9079</td><td rowspan="70">course linear AUC 0.9132；raw linear AUC 0.9094；robust linear AUC 0.9223</td></tr>
<tr><td>0.00112421</td><td>0.907902</td><td>0.840985</td><td>0.917289</td></tr>
<tr><td>0.00126385</td><td>0.907902</td><td>0.84776</td><td>0.917289</td></tr>
<tr><td>0.00142083</td><td>0.907432</td><td>0.852113</td><td>0.917289</td></tr>
<tr><td>0.00159731</td><td>0.907447</td><td>0.858708</td><td>0.917289</td></tr>
<tr><td>0.00179571</td><td>0.907456</td><td>0.863039</td><td>0.917289</td></tr>
<tr><td>0.00201876</td><td>0.907471</td><td>0.869583</td><td>0.917289</td></tr>
<tr><td>0.00226951</td><td>0.908129</td><td>0.87307</td><td>0.917289</td></tr>
<tr><td>0.00255141</td><td>0.906805</td><td>0.875897</td><td>0.91773</td></tr>
<tr><td>0.00286832</td><td>0.909209</td><td>0.878122</td><td>0.917946</td></tr>
<tr><td>0.003</td><td>0.908553</td><td>0.878786</td><td>0.918626</td></tr>
<tr><td>0.00322459</td><td>0.910293</td><td>0.880742</td><td>0.918417</td></tr>
<tr><td>0.00362512</td><td>0.91073</td><td>0.883816</td><td>0.919293</td></tr>
<tr><td>0.00407539</td><td>0.91096</td><td>0.886002</td><td>0.920389</td></tr>
<tr><td>0.0045816</td><td>0.913169</td><td>0.888165</td><td>0.919707</td></tr>
<tr><td>0.00515068</td><td>0.910279</td><td>0.888836</td><td>0.920807</td></tr>
<tr><td>0.00579044</td><td>0.909817</td><td>0.889716</td><td>0.920334</td></tr>
<tr><td>0.00650968</td><td>0.910051</td><td>0.889911</td><td>0.920777</td></tr>
<tr><td>0.00731824</td><td>0.910504</td><td>0.889691</td><td>0.921669</td></tr>
<tr><td>0.008</td><td>0.910052</td><td>0.890569</td><td>0.920824</td></tr>
<tr><td>0.00822724</td><td>0.910067</td><td>0.890355</td><td>0.920601</td></tr>
<tr><td>0.00924915</td><td>0.911148</td><td>0.891028</td><td>0.921257</td></tr>
<tr><td>0.01</td><td>0.91116</td><td>0.889701</td><td>0.92103</td></tr>
<tr><td>0.010398</td><td>0.910517</td><td>0.890784</td><td>0.921925</td></tr>
<tr><td>0.0116895</td><td>0.910972</td><td>0.892553</td><td>0.921033</td></tr>
<tr><td>0.0131415</td><td>0.910138</td><td>0.89235</td><td>0.920141</td></tr>
<tr><td>0.0147738</td><td>0.909252</td><td>0.894073</td><td>0.919268</td></tr>
<tr><td>0.0166088</td><td>0.909703</td><td>0.895627</td><td>0.919269</td></tr>
<tr><td>0.0186718</td><td>0.909502</td><td>0.897373</td><td>0.92145</td></tr>
<tr><td>0.020991</td><td>0.908616</td><td>0.898666</td><td>0.922337</td></tr>
<tr><td>0.0235983</td><td>0.910356</td><td>0.89998</td><td>0.920337</td></tr>
<tr><td>0.025</td><td>0.909021</td><td>0.901756</td><td>0.91947</td></tr>
<tr><td>0.0265295</td><td>0.908363</td><td>0.901107</td><td>0.91947</td></tr>
<tr><td>0.0298247</td><td>0.907939</td><td>0.902443</td><td>0.920582</td></tr>
<tr><td>0.03</td><td>0.907939</td><td>0.902227</td><td>0.920797</td></tr>
<tr><td>0.0335292</td><td>0.907739</td><td>0.902907</td><td>0.918379</td></tr>
<tr><td>0.0376939</td><td>0.908421</td><td>0.902259</td><td>0.917044</td></tr>
<tr><td>0.0423759</td><td>0.908218</td><td>0.903365</td><td>0.91792</td></tr>
<tr><td>0.0476394</td><td>0.908687</td><td>0.90271</td><td>0.917279</td></tr>
<tr><td>0.05</td><td>0.907374</td><td>0.90336</td><td>0.916638</td></tr>
<tr><td>0.0535567</td><td>0.90738</td><td>0.904234</td><td>0.914682</td></tr>
<tr><td>0.0602089</td><td>0.90826</td><td>0.905109</td><td>0.914033</td></tr>
<tr><td>0.0676875</td><td>0.908714</td><td>0.904438</td><td>0.91339</td></tr>
<tr><td>0.076095</td><td>0.908273</td><td>0.904236</td><td>0.914075</td></tr>
<tr><td>0.0855467</td><td>0.907832</td><td>0.905347</td><td>0.913201</td></tr>
<tr><td>0.0961725</td><td>0.906296</td><td>0.905772</td><td>0.913</td></tr>
<tr><td>0.1</td><td>0.907406</td><td>0.905339</td><td>0.912328</td></tr>
<tr><td>0.108118</td><td>0.909378</td><td>0.905152</td><td>0.91188</td></tr>
<tr><td>0.121547</td><td>0.909147</td><td>0.905377</td><td>0.911449</td></tr>
<tr><td>0.136645</td><td>0.908916</td><td>0.905609</td><td>0.909241</td></tr>
<tr><td>0.153617</td><td>0.910228</td><td>0.905175</td><td>0.9101</td></tr>
<tr><td>0.172698</td><td>0.910912</td><td>0.904966</td><td>0.910497</td></tr>
<tr><td>0.194149</td><td>0.909621</td><td>0.904295</td><td>0.910521</td></tr>
<tr><td>0.2</td><td>0.908971</td><td>0.904959</td><td>0.910521</td></tr>
<tr><td>0.218264</td><td>0.908533</td><td>0.905189</td><td>0.909432</td></tr>
<tr><td>0.245375</td><td>0.909831</td><td>0.904973</td><td>0.909</td></tr>
<tr><td>0.275853</td><td>0.910482</td><td>0.90454</td><td>0.909893</td></tr>
<tr><td>0.310117</td><td>0.911131</td><td>0.905197</td><td>0.910319</td></tr>
<tr><td>0.32</td><td>0.911131</td><td>0.906293</td><td>0.910542</td></tr>
<tr><td>0.348637</td><td>0.910699</td><td>0.906726</td><td>0.910758</td></tr>
<tr><td>0.391941</td><td>0.909373</td><td>0.907164</td><td>0.910108</td></tr>
<tr><td>0.440624</td><td>0.909798</td><td>0.907164</td><td>0.91163</td></tr>
<tr><td>0.495354</td><td>0.908707</td><td>0.908053</td><td>0.911614</td></tr>
<tr><td>0.5</td><td>0.908924</td><td>0.908053</td><td>0.911614</td></tr>
<tr><td>0.556881</td><td>0.909589</td><td>0.906948</td><td>0.911832</td></tr>
<tr><td>0.626052</td><td>0.909806</td><td>0.908054</td><td>0.910301</td></tr>
<tr><td>0.703814</td><td>0.909597</td><td>0.909361</td><td>0.908792</td></tr>
<tr><td>0.791234</td><td>0.909597</td><td>0.909377</td><td>0.90924</td></tr>
<tr><td>0.889513</td><td>0.910463</td><td>0.909133</td><td>0.907717</td></tr>
<tr><td>1</td><td>0.910463</td><td>0.908709</td><td>0.90794</td></tr>
</tbody>
</table>

<!-- linear_rows:end -->

**表 8 解读。** 固定 C=0.001 时，保留原量纲的验证 AUC 约为 0.8353，低于全列标准化的 0.9079；同一惩罚参数在两种输入尺度下产生了不同的排序表现。

</details>

<!-- matched_linear:start -->

<table>
<thead>
<tr><th>mode</th><th>C</th><th>train_auc</th><th>auc</th><th>accuracy</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>robust</td><td>0.020991</td><td>0.928239</td><td>0.922337</td><td>0.864699</td><td rowspan="1">robust linear C=1 AUC 0.9079</td><td rowspan="1">robust linear AUC 0.9223</td></tr>
<tr><td>course</td><td>0.0045816</td><td>0.915958</td><td>0.913169</td><td>0.851366</td><td rowspan="1">course linear C=1 AUC 0.9105</td><td rowspan="1">course linear AUC 0.9132</td></tr>
<tr><td>raw</td><td>0.791234</td><td>0.921585</td><td>0.909377</td><td>0.834809</td><td rowspan="1">raw linear C=1 AUC 0.9087</td><td rowspan="1">raw linear AUC 0.9094</td></tr>
</tbody>
</table>

<!-- matched_linear:end -->

**表 9 解读。** 三种表示共用 70 档 C。课程标准化最优 C≈0.00458，不标准化为 0.79123，自选表示为 0.02099。保留原始单位后，最优参数明显向大值移动。C 控制间隔违例的惩罚，在对偶问题中也是单个样本权重的上界。增大 C 会给难分样本更大的影响力；较小的 C 允许保留一些越界样本，以换取较宽的间隔。

![课程全列标准化下的 linear 扫描，70 个配置](figures/scan_linear_course.png)

**图 5 解读。** 两条线分别表示训练和五折验证 AUC。C≈0.00458 时二者为 0.9160 和 0.9132；把 C 增至 1，训练 AUC 升至 0.9238，验证 AUC 却回落到 0.9105。更重地惩罚训练违例没有改善验证排序。

![原量纲只补全下的 linear 扫描，70 个配置](figures/scan_linear_raw.png)

**图 6 解读。** 原量纲下，验证 AUC 在 C≈0.791 时达到 0.9094；C=1 时仍有 0.9087。峰值比全列标准化时的 C≈0.00458 向右移动，说明更换输入尺度后需要重新选择 C。

![稳健缩放与独热编码下的 linear 扫描，70 个配置](figures/scan_linear_robust.png)

**图 7 解读。** 自选表示的验证曲线在 C≈0.021 时达到 0.9223，与训练 AUC 0.9282 接近。到 C=1，训练 AUC 升到 0.9343，验证 AUC 降至 0.9079，两条曲线拉开的距离显示了较强惩罚的泛化代价。

**线性核与 RBF 核对 C 的敏感性比较。** 在课程标准化的小 C 区间，固定 RBF 的 γ=0.01，比较相同的五档 C。

<!-- matched_sensitivity:start -->

<table>
<thead>
<tr><th>kernel</th><th>C</th><th>train_auc</th><th>auc</th><th>gap</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>linear</td><td>0.001</td><td>0.911462</td><td>0.907902</td><td>0.00355964</td><td rowspan="5">course linear C=1 AUC 0.9105</td><td rowspan="5">course linear AUC 0.9132</td></tr>
<tr><td>linear</td><td>0.01</td><td>0.916945</td><td>0.91116</td><td>0.00578467</td></tr>
<tr><td>linear</td><td>0.1</td><td>0.921292</td><td>0.907406</td><td>0.0138859</td></tr>
<tr><td>linear</td><td>0.5</td><td>0.923326</td><td>0.908924</td><td>0.0144021</td></tr>
<tr><td>linear</td><td>1</td><td>0.923765</td><td>0.910463</td><td>0.0133023</td></tr>
<tr><td>rbf</td><td>0.001</td><td>0.912736</td><td>0.908771</td><td>0.00396485</td><td rowspan="5">course rbf C=1 AUC 0.8975</td><td rowspan="5">course rbf AUC 0.9116</td></tr>
<tr><td>rbf</td><td>0.01</td><td>0.912901</td><td>0.908098</td><td>0.00480277</td></tr>
<tr><td>rbf</td><td>0.1</td><td>0.913024</td><td>0.908332</td><td>0.00469268</td></tr>
<tr><td>rbf</td><td>0.5</td><td>0.918877</td><td>0.908577</td><td>0.0102997</td></tr>
<tr><td>rbf</td><td>1</td><td>0.922924</td><td>0.908592</td><td>0.0143323</td></tr>
</tbody>
</table>

<!-- matched_sensitivity:end -->

**表 10 解读。** 从 0.001 到 1，表列线性核验证 AUC 极差约 0.0038，RBF 约 0.0007，RBF 在这一段更平坦。为检查增大惩罚后的情形，前期只标准化五个连续特征的宽范围对照另取了两核共有的 5 档 C。

<!-- c_sensitivity:start -->

<table>
<thead>
<tr><th>C</th><th>线性训练 AUC</th><th>线性验证 AUC</th><th>线性差距</th><th>RBF 训练 AUC</th><th>RBF 验证 AUC</th><th>RBF 差距</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>0.1</td><td>0.9173</td><td>0.9058</td><td>0.0116</td><td>0.8914</td><td>0.8861</td><td>0.0053</td><td rowspan="5">线性 C=1 AUC 0.9091；RBF C=1 AUC 0.8943</td><td rowspan="5">线性 表列最佳 AUC 0.9100；RBF 表列最佳 AUC 0.9028</td></tr>
<tr><td>1</td><td>0.9228</td><td>0.9091</td><td>0.0136</td><td>0.9119</td><td>0.8943</td><td>0.0176</td></tr>
<tr><td>2</td><td>0.9229</td><td>0.91</td><td>0.0128</td><td>0.9204</td><td>0.9028</td><td>0.0175</td></tr>
<tr><td>10</td><td>0.9232</td><td>0.9081</td><td>0.0151</td><td>0.9363</td><td>0.9008</td><td>0.0355</td></tr>
<tr><td>100</td><td>0.9231</td><td>0.9083</td><td>0.0149</td><td>0.9686</td><td>0.8794</td><td>0.0892</td></tr>
</tbody>
</table>

<!-- c_sensitivity:end -->

**表 11 解读。** 在后一项对照里，RBF 的 C 从 2 增至 100，训练与验证差距从 0.0175 扩大至 0.0892；线性核在表列各点的差距保持在约 0.012–0.015。敏感性随范围、表示和 γ 改变；平坦的验证曲线意味着在该区间加大惩罚带来的泛化收益有限。

### 4.4 分类总表

两组列均使用课程全列标准化，Precision、Recall 和 F1 以阳性为目标；多数类参考线把所有人判为阴性。

<!-- matched_main:start -->

<table>
<thead>
<tr><th rowspan="2">模型</th><th colspan="5">基线（固定超参）</th><th colspan="5">我的最优（扫描后）</th><th rowspan="2">ΔAUC</th></tr>
<tr><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th></tr>
</thead>
<tbody>
<tr><td>linear</td><td>0.8349</td><td>0.8367</td><td>0.7984</td><td>0.8153</td><td>0.9105</td><td>0.8514</td><td>0.8866</td><td>0.7770</td><td>0.8259</td><td>0.9132</td><td>0.00270588</td></tr>
<tr><td>rbf</td><td>0.8381</td><td>0.8526</td><td>0.7839</td><td>0.8153</td><td>0.8975</td><td>0.8415</td><td>0.8495</td><td>0.7984</td><td>0.8211</td><td>0.9116</td><td>0.0140475</td></tr>
<tr><td>多数类</td><td>0.5413</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.5000</td><td>0.5413</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.5000</td><td>0</td></tr>
</tbody>
</table>

<!-- matched_main:end -->

**表 12 解读。** 线性核相对固定基线提高约 0.0027 AUC，RBF 提高约 0.0140。两个选定模型都明显超过多数类的 0.5 AUC 和 54.13% 准确率。

### 4.5 分类指标的计算与漏诊、误报分析

准确率为 (TP+TN)/N，精确率为 TP/(TP+FP)，召回率为 TP/(TP+FN)，F1 是精确率与召回率的调和平均。敏感性等于阳性召回率，特异性等于阴性召回率 TN/(TN+FP)。AUC 衡量连续分数把阳性排在阴性之前的能力，使用 SVM 的 decision_function。下表按类分别计算；将负类作为目标时同时反转标签和分数，因此 AUC 相同。指标先逐折计算再平均。

<!-- course_classes:start -->

<table>
<thead>
<tr><th>kernel</th><th>label</th><th>accuracy</th><th>precision</th><th>recall</th><th>f1</th><th>auc</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>linear</td><td>0</td><td>0.851366</td><td>0.831616</td><td>0.914962</td><td>0.870134</td><td>0.913169</td><td rowspan="2">course linear C=1 AUC 0.9105</td><td rowspan="2">course linear AUC 0.9132</td></tr>
<tr><td>linear</td><td>1</td><td>0.851366</td><td>0.886642</td><td>0.776984</td><td>0.825871</td><td>0.913169</td></tr>
<tr><td>rbf</td><td>0</td><td>0.841475</td><td>0.839763</td><td>0.878409</td><td>0.857392</td><td>0.911555</td><td rowspan="2">course rbf C=1 AUC 0.8975</td><td rowspan="2">course rbf AUC 0.9116</td></tr>
<tr><td>rbf</td><td>1</td><td>0.841475</td><td>0.849461</td><td>0.798413</td><td>0.82111</td><td>0.911555</td></tr>
</tbody>
</table>

<!-- course_classes:end -->

**表 13 解读。** RBF 的阳性召回率约 0.7984，两成左右的阳性被漏判；逐类值比单看准确率更能说明筛查代价。

<!-- course_matrix:start -->

<table>
<thead>
<tr><th>实际</th><th>预测阴性</th><th>预测阳性</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>阴性</td><td>150</td><td>14</td><td rowspan="2">course linear C=1 AUC 0.9105</td><td rowspan="2">course linear AUC 0.9132</td></tr>
<tr><td>阳性</td><td>31</td><td>108</td></tr>
</tbody>
</table>

<!-- course_matrix:end -->

**表 14 解读。** 按 AUC 选出的标准化线性核在 303 次折外预测中漏判 31 名阳性、误报 14 名阴性。矩阵是人数之和，表中指标是折均值。

<!-- auc_check:start -->

<table>
<thead>
<tr><th>kernel</th><th>continuous_auc</th><th>hard_label_auc</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>Linear</td><td>0.910463</td><td>0.83235</td><td rowspan="1">course linear C=1 AUC 0.9105</td><td rowspan="1">course linear AUC 0.9132</td></tr>
<tr><td>RBF</td><td>0.897508</td><td>0.834166</td><td rowspan="1">course rbf C=1 AUC 0.8975</td><td rowspan="1">course rbf AUC 0.9116</td></tr>
</tbody>
</table>

<!-- auc_check:end -->

**表 15 解读。** 同一固定基线下，硬标签会让双核的 AUC 排序翻转。一个判别阈值丢失了同侧患者的分数次序。

## 5. Test B 回归实验

本节所有待比较模型都用训练折中位数填补 13 列，保留原始编码和单位，直接预测 num，不截断输出。R² 衡量相对测试折均值解释的变异，MAE 表示平均偏离多少级，RMSE 对少数大误差更敏感。主指标选 R²，以提高对跨多个等级误判的重视。R²、MAE 按折平均，RMSE 对各折 MSE 取平均后开方。

### 5.1 预剪枝树的深度、叶内样本数与泛化误差

<!-- all_depth:start -->

<table>
<thead>
<tr><th>parameter</th><th>r2</th><th>mae</th><th>rmse</th><th>depth</th><th>leaves</th><th>median_leaf_samples</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>1</td><td>0.147202</td><td>0.870262</td><td>1.12375</td><td>1</td><td>2</td><td>121.5</td><td rowspan="14">课程深度 3 R² 0.2921</td><td rowspan="14">深度扫描 R² 0.2921</td></tr>
<tr><td>2</td><td>0.215153</td><td>0.764508</td><td>1.07087</td><td>2</td><td>4</td><td>59</td></tr>
<tr><td>3</td><td>0.29215</td><td>0.712077</td><td>1.0139</td><td>3</td><td>8</td><td>22.5</td></tr>
<tr><td>4</td><td>0.284241</td><td>0.69395</td><td>1.02311</td><td>4</td><td>15.8</td><td>8</td></tr>
<tr><td>5</td><td>0.17689</td><td>0.717008</td><td>1.09116</td><td>5</td><td>27.6</td><td>3</td></tr>
<tr><td>6</td><td>0.130593</td><td>0.719228</td><td>1.12872</td><td>6</td><td>40.8</td><td>3</td></tr>
<tr><td>7</td><td>0.080483</td><td>0.723437</td><td>1.16485</td><td>7</td><td>54.6</td><td>2</td></tr>
<tr><td>8</td><td>0.0794653</td><td>0.723192</td><td>1.17044</td><td>8</td><td>67.4</td><td>2</td></tr>
<tr><td>9</td><td>0.0835972</td><td>0.720991</td><td>1.16418</td><td>9</td><td>75.8</td><td>2</td></tr>
<tr><td>10</td><td>-0.00782008</td><td>0.757135</td><td>1.21538</td><td>10</td><td>80.4</td><td>2</td></tr>
<tr><td>11</td><td>0.00752853</td><td>0.74847</td><td>1.20635</td><td>10.8</td><td>82.2</td><td>2</td></tr>
<tr><td>12</td><td>0.00802853</td><td>0.747486</td><td>1.20601</td><td>11.2</td><td>82.8</td><td>2</td></tr>
<tr><td>13</td><td>0.00337167</td><td>0.749126</td><td>1.20923</td><td>11.4</td><td>82.8</td><td>2</td></tr>
<tr><td>None</td><td>0.00337167</td><td>0.749126</td><td>1.20923</td><td>11.4</td><td>82.8</td><td>2</td></tr>
</tbody>
</table>

<!-- all_depth:end -->

**表 16 解读。** 深度 3 的 R² 最高，为 0.2921；深度 4 的 MAE 最低，为 0.6939。不限深度时平均有 82.8 个叶节点，叶内人数中位数从深度 3 时的 22.5 降到 2。用一两例估计该区域的平均严重度，遇到一名分级不同的新患者就可能产生很大误差；因此完整树 R² 降至 0.0034，远低于线性模型。

![14 档深度和 5 档叶内最少样本数，共 70 组](figures/scan_tree_depth.png)

**图 8 解读。** 把叶内最少样本数也作为调节项，联合扫描以深度 4、每叶至少 16 例取得最高 R² 0.3061。前表回答单独改变深度的效果，图中其余曲线衡量同时限制叶内人数后的变化。

### 5.2 后剪枝的候选 α 与剪枝前后对比

每折先用训练样本长出完整树，再用 cost_complexity_pruning_path 生成该折的候选 ccp_alpha。五折路径长度不同，统一比较 21 个相对位置；位置 0.925 的平均 R² 最高，对应的五折 α 分别为 0.03580、0.04257、0.04530、0.04198、0.06729。[各折候选剪枝点和实际 α](Regression_Model/Regression_Tree/Results/fold_metrics.csv)

<!-- tree:start -->

<table>
<thead>
<tr><th>parameter</th><th>r2</th><th>mae</th><th>rmse</th><th>depth</th><th>leaves</th><th>median_leaf_samples</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>3</td><td>0.29215</td><td>0.712077</td><td>1.0139</td><td>3</td><td>8</td><td>22.5</td><td rowspan="4">课程深度 3 R² 0.2921</td><td rowspan="4">后剪枝路径扫描 R² 0.2698</td></tr>
<tr><td>4</td><td>0.284241</td><td>0.69395</td><td>1.02311</td><td>4</td><td>15.8</td><td>8</td></tr>
<tr><td>None</td><td>0.00337167</td><td>0.749126</td><td>1.20923</td><td>11.4</td><td>82.8</td><td>2</td></tr>
<tr><td>0.925</td><td>0.269778</td><td>0.7317</td><td>1.02988</td><td>3.8</td><td>6.4</td><td>28</td></tr>
</tbody>
</table>

<!-- tree:end -->

**表 17 解读。** 完整树到最佳后剪枝树，平均深度从 11.4 降到 3.8，叶节点从 82.8 降到 6.4，R² 从 0.0034 升到 0.2698。

![21 个路径位置和 5 档叶内最少样本数，共 105 组](figures/scan_tree_path.png)

**图 9 解读。** 联合扫描中，每叶至少 16 例、路径位置 0.4 的 R² 最高，为 0.3304。对应的五折 α 为 0.02708、0.03766、0.01753、0.01729、0.03910。与同样允许调节叶内人数的预剪枝（0.3061）相比，后剪枝占优。下节结构图解释课程单因素对照选出的树。[逐折结构及剪枝点](tables/tree_joint_folds.csv)

### 5.3 树的临床解释与两种剪枝方法的比较

![用于解释前两层规则的后剪枝树](figures/pruned_tree.png)

**图 10 解读。** 结构图用全数据重拟合，仅用于说明规则。根节点 thal≤4.5 将灌注正常与缺损编码分开；正常侧随后按 ca≤0.5 区分是否有主要血管显影；缺损侧按 oldpeak≤0.7 区分运动诱发的 ST 段压低。分裂顺序反映训练样本中降低平方误差的机会，阈值的临床适用性仍要独立验证。

预剪枝在生长时限制视野，可能错过经过后续分裂才显现的收益；后剪枝先看完整子树，再权衡拟合误差与复杂度。固定最小叶样本数为 1 时，深度 3 的树在 R²（0.2921 对 0.2698）和 MAE（0.7121 对 0.7317）上都优于最佳后剪枝树。按 R² 没有观察到“剪早”的性能损失；若看预剪枝内部的 MAE，则继续长到深度 4 有收益。

### 5.4 岭回归的正则化强度扫描

<details>
<summary>展开岭回归 80 档 α 的 R²、MAE 和 RMSE</summary>

<!-- raw_Ridge:start -->

<table>
<thead>
<tr><th>alpha</th><th>r2</th><th>mae</th><th>rmse</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>0</td><td>0.522537</td><td>0.634911</td><td>0.842442</td><td rowspan="80">课程 Ridge R² 0.5228</td><td rowspan="80">只补全 Ridge R² 0.5257</td></tr>
<tr><td>0.001</td><td>0.522538</td><td>0.634911</td><td>0.842441</td></tr>
<tr><td>0.0012876</td><td>0.522538</td><td>0.634911</td><td>0.842441</td></tr>
<tr><td>0.00165792</td><td>0.522538</td><td>0.634911</td><td>0.842441</td></tr>
<tr><td>0.00213474</td><td>0.522538</td><td>0.634911</td><td>0.842441</td></tr>
<tr><td>0.0027487</td><td>0.522539</td><td>0.634911</td><td>0.84244</td></tr>
<tr><td>0.00353923</td><td>0.522539</td><td>0.63491</td><td>0.84244</td></tr>
<tr><td>0.00455712</td><td>0.522539</td><td>0.63491</td><td>0.84244</td></tr>
<tr><td>0.00586776</td><td>0.52254</td><td>0.63491</td><td>0.842439</td></tr>
<tr><td>0.00755534</td><td>0.522541</td><td>0.63491</td><td>0.842438</td></tr>
<tr><td>0.00972827</td><td>0.522542</td><td>0.634909</td><td>0.842437</td></tr>
<tr><td>0.01</td><td>0.522542</td><td>0.634909</td><td>0.842437</td></tr>
<tr><td>0.0125261</td><td>0.522543</td><td>0.634908</td><td>0.842436</td></tr>
<tr><td>0.0161287</td><td>0.522545</td><td>0.634908</td><td>0.842435</td></tr>
<tr><td>0.0207673</td><td>0.522547</td><td>0.634907</td><td>0.842433</td></tr>
<tr><td>0.0267401</td><td>0.52255</td><td>0.634905</td><td>0.84243</td></tr>
<tr><td>0.03</td><td>0.522552</td><td>0.634905</td><td>0.842429</td></tr>
<tr><td>0.0344306</td><td>0.522554</td><td>0.634904</td><td>0.842427</td></tr>
<tr><td>0.0443329</td><td>0.522558</td><td>0.634902</td><td>0.842423</td></tr>
<tr><td>0.0570831</td><td>0.522564</td><td>0.634899</td><td>0.842418</td></tr>
<tr><td>0.0735003</td><td>0.522572</td><td>0.634895</td><td>0.842411</td></tr>
<tr><td>0.0946392</td><td>0.522582</td><td>0.634891</td><td>0.842402</td></tr>
<tr><td>0.1</td><td>0.522585</td><td>0.63489</td><td>0.8424</td></tr>
<tr><td>0.121858</td><td>0.522595</td><td>0.634885</td><td>0.84239</td></tr>
<tr><td>0.156904</td><td>0.522611</td><td>0.634877</td><td>0.842376</td></tr>
<tr><td>0.20203</td><td>0.522632</td><td>0.634868</td><td>0.842357</td></tr>
<tr><td>0.260134</td><td>0.522659</td><td>0.634855</td><td>0.842333</td></tr>
<tr><td>0.3</td><td>0.522677</td><td>0.634847</td><td>0.842317</td></tr>
<tr><td>0.33495</td><td>0.522693</td><td>0.634839</td><td>0.842303</td></tr>
<tr><td>0.431282</td><td>0.522737</td><td>0.634819</td><td>0.842264</td></tr>
<tr><td>0.555319</td><td>0.522793</td><td>0.634793</td><td>0.842214</td></tr>
<tr><td>0.715031</td><td>0.522863</td><td>0.63476</td><td>0.842151</td></tr>
<tr><td>0.920675</td><td>0.522952</td><td>0.634717</td><td>0.842072</td></tr>
<tr><td>1</td><td>0.522986</td><td>0.634701</td><td>0.842042</td></tr>
<tr><td>1.18546</td><td>0.523063</td><td>0.634663</td><td>0.841973</td></tr>
<tr><td>1.5264</td><td>0.523202</td><td>0.634595</td><td>0.841849</td></tr>
<tr><td>1.9654</td><td>0.523372</td><td>0.634509</td><td>0.841696</td></tr>
<tr><td>2</td><td>0.523385</td><td>0.634502</td><td>0.841684</td></tr>
<tr><td>2.53066</td><td>0.523579</td><td>0.634401</td><td>0.841509</td></tr>
<tr><td>3</td><td>0.52374</td><td>0.634318</td><td>0.841363</td></tr>
<tr><td>3.25848</td><td>0.523825</td><td>0.634296</td><td>0.841286</td></tr>
<tr><td>4.19562</td><td>0.524112</td><td>0.634234</td><td>0.841025</td></tr>
<tr><td>5</td><td>0.524333</td><td>0.634184</td><td>0.840822</td></tr>
<tr><td>5.4023</td><td>0.524436</td><td>0.63416</td><td>0.840727</td></tr>
<tr><td>6.95601</td><td>0.524784</td><td>0.634073</td><td>0.840402</td></tr>
<tr><td>7</td><td>0.524793</td><td>0.634071</td><td>0.840394</td></tr>
<tr><td>8.95657</td><td>0.525134</td><td>0.634037</td><td>0.840069</td></tr>
<tr><td>10</td><td>0.525278</td><td>0.634033</td><td>0.839928</td></tr>
<tr><td>11.5325</td><td>0.525446</td><td>0.634028</td><td>0.839758</td></tr>
<tr><td>14.8493</td><td>0.52566</td><td>0.634079</td><td>0.839519</td></tr>
<tr><td>15</td><td>0.525665</td><td>0.634081</td><td>0.839511</td></tr>
<tr><td>19.12</td><td>0.52569</td><td>0.634185</td><td>0.839423</td></tr>
<tr><td>20</td><td>0.525668</td><td>0.634221</td><td>0.839428</td></tr>
<tr><td>24.6189</td><td>0.525421</td><td>0.634416</td><td>0.839566</td></tr>
<tr><td>30</td><td>0.524908</td><td>0.634722</td><td>0.839924</td></tr>
<tr><td>31.6994</td><td>0.524705</td><td>0.634817</td><td>0.840073</td></tr>
<tr><td>40.8162</td><td>0.523359</td><td>0.635304</td><td>0.841097</td></tr>
<tr><td>50</td><td>0.521674</td><td>0.635803</td><td>0.842419</td></tr>
<tr><td>52.555</td><td>0.521162</td><td>0.635948</td><td>0.842825</td></tr>
<tr><td>67.6699</td><td>0.517858</td><td>0.63714</td><td>0.845475</td></tr>
<tr><td>70</td><td>0.517317</td><td>0.637337</td><td>0.845913</td></tr>
<tr><td>87.1319</td><td>0.51316</td><td>0.638833</td><td>0.849288</td></tr>
<tr><td>100</td><td>0.509905</td><td>0.640016</td><td>0.851945</td></tr>
<tr><td>112.191</td><td>0.506765</td><td>0.641584</td><td>0.854516</td></tr>
<tr><td>144.458</td><td>0.498379</td><td>0.645996</td><td>0.861394</td></tr>
<tr><td>186.004</td><td>0.487751</td><td>0.651737</td><td>0.870113</td></tr>
<tr><td>200</td><td>0.48426</td><td>0.653985</td><td>0.872972</td></tr>
<tr><td>239.499</td><td>0.474709</td><td>0.660029</td><td>0.88078</td></tr>
<tr><td>308.38</td><td>0.45918</td><td>0.670729</td><td>0.893402</td></tr>
<tr><td>397.07</td><td>0.441213</td><td>0.68448</td><td>0.907872</td></tr>
<tr><td>500</td><td>0.42285</td><td>0.698504</td><td>0.92249</td></tr>
<tr><td>511.269</td><td>0.420982</td><td>0.699896</td><td>0.923967</td></tr>
<tr><td>658.311</td><td>0.3988</td><td>0.715794</td><td>0.941359</td></tr>
<tr><td>847.642</td><td>0.375122</td><td>0.73228</td><td>0.959619</td></tr>
<tr><td>1000</td><td>0.35911</td><td>0.743917</td><td>0.97179</td></tr>
<tr><td>1091.43</td><td>0.350544</td><td>0.75016</td><td>0.978243</td></tr>
<tr><td>1405.32</td><td>0.325772</td><td>0.767947</td><td>0.996681</td></tr>
<tr><td>1809.5</td><td>0.301556</td><td>0.784602</td><td>1.0144</td></tr>
<tr><td>2329.91</td><td>0.278606</td><td>0.799557</td><td>1.03092</td></tr>
<tr><td>3000</td><td>0.257509</td><td>0.813332</td><td>1.04591</td></tr>
</tbody>
</table>

<!-- raw_Ridge:end -->

**表 18 解读。** 以 α=0 的最小二乘解为起点，五折 R² 为 0.5225；α≈19.120 时达到 0.5257，增加约 0.0032。

</details>

由于输入保留原始单位，相同大小的系数代表的实际变化不同，这个 α 的含义依赖当前尺度。

![只补全岭回归，80 档正则化强度](figures/scan_ridge.png)

**图 11 解读。** 横轴为正则化强度 α，纵轴为五折 R²。从无惩罚到 α≈19.12，R² 仅由 0.5225 升至 0.5257；到 α=3000 则降到 0.2575。适度收缩系数略有收益，过强惩罚会削弱有效特征的贡献。

### 5.5 Lasso 的系数稀疏性与常数预测

<details>
<summary>展开 Lasso 83 档 α 的 R²、MAE 和 RMSE</summary>

<!-- raw_Lasso:start -->

<table>
<thead>
<tr><th>alpha</th><th>r2</th><th>mae</th><th>rmse</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>0</td><td>0.522537</td><td>0.634911</td><td>0.842442</td><td rowspan="83">课程 Lasso R² 0.5255</td><td rowspan="83">只补全 Lasso R² 0.5251</td></tr>
<tr><td>0.0001</td><td>0.522591</td><td>0.634866</td><td>0.842396</td></tr>
<tr><td>0.000126385</td><td>0.522605</td><td>0.634854</td><td>0.842384</td></tr>
<tr><td>0.000159731</td><td>0.522622</td><td>0.634839</td><td>0.842369</td></tr>
<tr><td>0.000201876</td><td>0.522645</td><td>0.634821</td><td>0.84235</td></tr>
<tr><td>0.000255141</td><td>0.522673</td><td>0.634797</td><td>0.842326</td></tr>
<tr><td>0.0003</td><td>0.522696</td><td>0.634776</td><td>0.842306</td></tr>
<tr><td>0.000322459</td><td>0.522708</td><td>0.634766</td><td>0.842296</td></tr>
<tr><td>0.000407539</td><td>0.522752</td><td>0.634728</td><td>0.842258</td></tr>
<tr><td>0.000515068</td><td>0.522808</td><td>0.63468</td><td>0.84221</td></tr>
<tr><td>0.000650968</td><td>0.522878</td><td>0.634619</td><td>0.84215</td></tr>
<tr><td>0.000822724</td><td>0.522965</td><td>0.634542</td><td>0.842075</td></tr>
<tr><td>0.001</td><td>0.523054</td><td>0.634462</td><td>0.841999</td></tr>
<tr><td>0.0010398</td><td>0.523074</td><td>0.634444</td><td>0.841982</td></tr>
<tr><td>0.00131415</td><td>0.523208</td><td>0.634321</td><td>0.841866</td></tr>
<tr><td>0.00166088</td><td>0.523375</td><td>0.634165</td><td>0.841723</td></tr>
<tr><td>0.002</td><td>0.523533</td><td>0.634013</td><td>0.841587</td></tr>
<tr><td>0.0020991</td><td>0.523578</td><td>0.633969</td><td>0.841548</td></tr>
<tr><td>0.00265295</td><td>0.523825</td><td>0.633787</td><td>0.841334</td></tr>
<tr><td>0.003</td><td>0.523974</td><td>0.633679</td><td>0.841205</td></tr>
<tr><td>0.00335292</td><td>0.524113</td><td>0.63358</td><td>0.841084</td></tr>
<tr><td>0.00423759</td><td>0.524354</td><td>0.633464</td><td>0.84086</td></tr>
<tr><td>0.005</td><td>0.524541</td><td>0.633385</td><td>0.840684</td></tr>
<tr><td>0.00535567</td><td>0.524621</td><td>0.633349</td><td>0.840608</td></tr>
<tr><td>0.00676875</td><td>0.524899</td><td>0.633203</td><td>0.840339</td></tr>
<tr><td>0.007</td><td>0.524938</td><td>0.633179</td><td>0.8403</td></tr>
<tr><td>0.00855467</td><td>0.525123</td><td>0.633053</td><td>0.84011</td></tr>
<tr><td>0.01</td><td>0.525065</td><td>0.63301</td><td>0.840148</td></tr>
<tr><td>0.0108118</td><td>0.525007</td><td>0.633005</td><td>0.840192</td></tr>
<tr><td>0.0136645</td><td>0.5246</td><td>0.633229</td><td>0.84053</td></tr>
<tr><td>0.015</td><td>0.524332</td><td>0.63337</td><td>0.840756</td></tr>
<tr><td>0.0172698</td><td>0.523757</td><td>0.63364</td><td>0.841245</td></tr>
<tr><td>0.02</td><td>0.52268</td><td>0.634244</td><td>0.842192</td></tr>
<tr><td>0.0218264</td><td>0.521887</td><td>0.634648</td><td>0.842881</td></tr>
<tr><td>0.0275853</td><td>0.519491</td><td>0.635387</td><td>0.844869</td></tr>
<tr><td>0.03</td><td>0.518423</td><td>0.635644</td><td>0.845723</td></tr>
<tr><td>0.0348637</td><td>0.516866</td><td>0.635817</td><td>0.847031</td></tr>
<tr><td>0.0440624</td><td>0.514025</td><td>0.635567</td><td>0.849499</td></tr>
<tr><td>0.05</td><td>0.512134</td><td>0.635375</td><td>0.851045</td></tr>
<tr><td>0.0556881</td><td>0.510654</td><td>0.634849</td><td>0.852178</td></tr>
<tr><td>0.07</td><td>0.505851</td><td>0.635035</td><td>0.855931</td></tr>
<tr><td>0.0703814</td><td>0.505707</td><td>0.635058</td><td>0.856045</td></tr>
<tr><td>0.0889513</td><td>0.497338</td><td>0.637353</td><td>0.86277</td></tr>
<tr><td>0.1</td><td>0.491422</td><td>0.639688</td><td>0.867513</td></tr>
<tr><td>0.112421</td><td>0.48504</td><td>0.643015</td><td>0.872745</td></tr>
<tr><td>0.142083</td><td>0.469072</td><td>0.653668</td><td>0.885535</td></tr>
<tr><td>0.15</td><td>0.464332</td><td>0.657372</td><td>0.889303</td></tr>
<tr><td>0.179571</td><td>0.44457</td><td>0.672309</td><td>0.904894</td></tr>
<tr><td>0.2</td><td>0.429736</td><td>0.68338</td><td>0.916372</td></tr>
<tr><td>0.226951</td><td>0.410532</td><td>0.698498</td><td>0.931</td></tr>
<tr><td>0.286832</td><td>0.367573</td><td>0.730881</td><td>0.963904</td></tr>
<tr><td>0.3</td><td>0.357195</td><td>0.738154</td><td>0.971641</td></tr>
<tr><td>0.362512</td><td>0.302627</td><td>0.773883</td><td>1.01137</td></tr>
<tr><td>0.45816</td><td>0.260518</td><td>0.804749</td><td>1.04214</td></tr>
<tr><td>0.5</td><td>0.252757</td><td>0.811583</td><td>1.04815</td></tr>
<tr><td>0.579044</td><td>0.237195</td><td>0.823756</td><td>1.05989</td></tr>
<tr><td>0.7</td><td>0.208425</td><td>0.844924</td><td>1.08087</td></tr>
<tr><td>0.731824</td><td>0.199859</td><td>0.851288</td><td>1.08697</td></tr>
<tr><td>0.924915</td><td>0.150722</td><td>0.884208</td><td>1.11998</td></tr>
<tr><td>1</td><td>0.145894</td><td>0.88786</td><td>1.12275</td></tr>
<tr><td>1.16895</td><td>0.144088</td><td>0.890602</td><td>1.12412</td></tr>
<tr><td>1.47738</td><td>0.142744</td><td>0.894219</td><td>1.12556</td></tr>
<tr><td>1.86718</td><td>0.139976</td><td>0.899344</td><td>1.12802</td></tr>
<tr><td>2</td><td>0.13876</td><td>0.901262</td><td>1.12902</td></tr>
<tr><td>2.35983</td><td>0.134771</td><td>0.906996</td><td>1.13216</td></tr>
<tr><td>2.98247</td><td>0.127681</td><td>0.916572</td><td>1.13746</td></tr>
<tr><td>3.76939</td><td>0.122187</td><td>0.925648</td><td>1.1419</td></tr>
<tr><td>4.76394</td><td>0.114715</td><td>0.936479</td><td>1.14784</td></tr>
<tr><td>6.02089</td><td>0.100965</td><td>0.950336</td><td>1.1579</td></tr>
<tr><td>7.6095</td><td>0.0762068</td><td>0.968043</td><td>1.17492</td></tr>
<tr><td>9.61725</td><td>0.0328126</td><td>0.991787</td><td>1.20324</td></tr>
<tr><td>10</td><td>0.0243053</td><td>0.995856</td><td>1.20853</td></tr>
<tr><td>12.1547</td><td>-0.00700416</td><td>1.01172</td><td>1.22629</td></tr>
<tr><td>15.3617</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>19.4149</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>24.5375</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>30</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>31.0117</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>39.1941</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>49.5354</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>62.6052</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>79.1234</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
<tr><td>100</td><td>-0.0116529</td><td>1.01484</td><td>1.22877</td></tr>
</tbody>
</table>

<!-- raw_Lasso:end -->

**表 19 解读。** Lasso 在 α≈0.00855 时达到最高 R² 0.5251，较无惩罚提高约 0.0026。

</details>

α=2 时仍有非零系数；到 α=30，五折的全部 13 个系数都归零，仅保留截距，模型预测各自训练折的均值，R² 降到 −0.0117。

![只补全 Lasso，83 档正则化强度](figures/scan_lasso.png)

**图 12 解读。** 验证 R² 在 α≈0.00855 时最高（0.5251），随后随惩罚增强而下降。到 α=30，五折的特征系数全部归零，R² 为 −0.0117；曲线右端的平台对应每折都只预测训练均值。

### 5.6 13 个特征的相关性与回归系数

<!-- raw_coef:start -->

<table>
<thead>
<tr><th>feature</th><th>无惩罚</th><th>岭 α=19.12</th><th>Lasso α=0.0085547</th><th>Lasso 最优时归零折数</th><th>Lasso α=30</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>age</td><td>-0.00806111</td><td>-0.00751539</td><td>-0.00805855</td><td>0</td><td>0</td><td rowspan="13">课程 Ridge R² 0.5228；课程 Lasso R² 0.5255</td><td rowspan="13">只补全 Ridge R² 0.5257；只补全 Lasso R² 0.5251</td></tr>
<tr><td>ca</td><td>0.429482</td><td>0.386734</td><td>0.417178</td><td>0</td><td>0</td></tr>
<tr><td>chol</td><td>0.00017961</td><td>0.000191555</td><td>0.000158367</td><td>0</td><td>0</td></tr>
<tr><td>cp</td><td>0.203739</td><td>0.196781</td><td>0.198255</td><td>0</td><td>0</td></tr>
<tr><td>exang</td><td>0.248245</td><td>0.179761</td><td>0.210746</td><td>0</td><td>0</td></tr>
<tr><td>fbs</td><td>-0.0511722</td><td>-0.0202732</td><td>-0.0210328</td><td>2</td><td>0</td></tr>
<tr><td>oldpeak</td><td>0.18786</td><td>0.195113</td><td>0.193756</td><td>0</td><td>0</td></tr>
<tr><td>restecg</td><td>0.0916229</td><td>0.0916098</td><td>0.0863396</td><td>0</td><td>0</td></tr>
<tr><td>sex</td><td>0.192148</td><td>0.138671</td><td>0.147572</td><td>0</td><td>0</td></tr>
<tr><td>slope</td><td>0.167631</td><td>0.128455</td><td>0.135808</td><td>0</td><td>0</td></tr>
<tr><td>thal</td><td>0.132718</td><td>0.144137</td><td>0.138986</td><td>0</td><td>0</td></tr>
<tr><td>thalach</td><td>-0.00535161</td><td>-0.00643016</td><td>-0.00598536</td><td>0</td><td>0</td></tr>
<tr><td>trestbps</td><td>0.00434769</td><td>0.00424633</td><td>0.00424956</td><td>0</td><td>0</td></tr>
</tbody>
</table>

<!-- raw_coef:end -->

**表 20 解读。** 表中为五折平均系数，归零折数按各折原始系数统计。只补全时，系数表示输入增加一个原始单位对预测级别的影响；编码列还受编码顺序影响，不能直接按绝对值给医学重要性排名。在扫描范围内岭回归没有产生精确的零系数；Lasso 最优参数使 fbs 在五折中两次归零。oldpeak 与 slope 的原始编码 Pearson 相关系数约为 0.578，两者反映部分重叠的运动心电信息，却在最优 Lasso 的各折均保留。数据支持 Lasso 能产生稀疏且随折变化的解，但不足以断定它在这对相关变量间随机择一。岭回归保留并收缩各项信号，适合希望共同使用相关信息的场景；两种惩罚对本次 R² 的改善都较小。

### 5.7 朴素参考线与回归总表

两组列分别列出 R²、MAE 和 RMSE。按讲义约定报告相对 R²=0 的提升，同时列出相对实测训练均值的差值。测试折的均值与训练折略有不同，因此以训练均值预测时，实测折均 R² 为 −0.0117。后剪枝行的课程对照为同一棵固定深度 3 的基线树。

<!-- raw_main:start -->

<table>
<thead>
<tr><th rowspan="2">模型</th><th colspan="3">基线（固定超参）</th><th colspan="3">我的最优（扫描后）</th><th rowspan="2">ΔR² 对固定基线</th><th rowspan="2">ΔR² 对实测均值</th><th rowspan="2">ΔR² 对零线</th></tr>
<tr><th>R²</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAE</th><th>RMSE</th></tr>
</thead>
<tbody>
<tr><td>预剪枝树</td><td>0.2922</td><td>0.7121</td><td>1.0139</td><td>0.2921</td><td>0.7121</td><td>1.0139</td><td>-1.58493e-07</td><td>0.303803</td><td>0.29215</td></tr>
<tr><td>后剪枝树</td><td>0.2922</td><td>0.7121</td><td>1.0139</td><td>0.2698</td><td>0.7317</td><td>1.0299</td><td>-0.0223716</td><td>0.281431</td><td>0.269778</td></tr>
<tr><td>岭回归</td><td>0.5228</td><td>0.6348</td><td>0.8423</td><td>0.5257</td><td>0.6342</td><td>0.8394</td><td>0.00292984</td><td>0.537343</td><td>0.52569</td></tr>
<tr><td>Lasso</td><td>0.5255</td><td>0.6330</td><td>0.8402</td><td>0.5251</td><td>0.6331</td><td>0.8401</td><td>-0.000337789</td><td>0.536776</td><td>0.525123</td></tr>
<tr><td>预剪枝树（联合）</td><td>0.2922</td><td>0.7121</td><td>1.0139</td><td>0.3061</td><td>0.7208</td><td>1.0105</td><td>0.0139069</td><td>0.31771</td><td>0.306057</td></tr>
<tr><td>后剪枝树（联合）</td><td>0.2922</td><td>0.7121</td><td>1.0139</td><td>0.3304</td><td>0.7181</td><td>0.9923</td><td>0.0382398</td><td>0.342043</td><td>0.33039</td></tr>
<tr><td>训练均值</td><td>-0.0117</td><td>1.0148</td><td>1.2288</td><td>-0.0117</td><td>1.0148</td><td>1.2288</td><td>0</td><td>0</td><td>-0.0116529</td></tr>
</tbody>
</table>

<!-- raw_main:end -->

**表 21 解读。** 前四种单因素配置相对零线的 R² 提升依次为 0.2921、0.2698、0.5257、0.5251。课程岭回归和 Lasso 基线使用全列标准化，扫描组使用只补全，因此两列之差同时含尺度和调参影响。单独看正则化的效果应与 5.4、5.5 中同预处理的 α=0 对照比较。

**R² 与 MAE 下的模型排序。** 按 R² 从高到低为岭回归、Lasso、联合后剪枝、联合预剪枝、单因素预剪枝、单因素后剪枝；按 MAE 从低到高为 Lasso、岭回归、单因素预剪枝、联合后剪枝、联合预剪枝、单因素后剪枝。只比较预剪枝树时也出现逆序。

<!-- errors:start -->

<table>
<thead>
<tr><th>max_depth</th><th>errors_over_one</th><th>large_absolute_error_share</th><th>large_squared_error_share</th><th>largest_absolute_error</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>3</td><td>73</td><td>0.611617</td><td>0.839762</td><td>3.79508</td><td rowspan="2">课程深度 3 R² 0.2921</td><td rowspan="2">深度扫描 R² 0.2921</td></tr>
<tr><td>4</td><td>67</td><td>0.600265</td><td>0.825217</td><td>3.72727</td></tr>
</tbody>
</table>

<!-- errors:end -->

**表 22 解读。** 深度从 3 到 4，MAE 从 0.7121 降至 0.6939，R² 却从 0.2921 降至 0.2842。超过一级的误差仅占约 22%–24%，却贡献超过 82% 的平方误差。按 R² 选模型侧重控制大误差；若主要关心平均偏离的级数，本节最优会从岭回归变为 Lasso。

## 6. 四项消融与对照实验

### 6.1 两种预处理下移除 ca 和 thal 的性能变化

分类分别使用课程标准化和自选稳健表示。每行固定该表示在全特征上选出的模型参数，删除两列后重新拟合；表内差值为删列减完整特征的 AUC。

<!-- matched_drop:start -->

<table>
<thead>
<tr><th>mode</th><th>kernel</th><th>C</th><th>gamma</th><th>full</th><th>reduced</th><th>delta</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>robust</td><td>rbf</td><td>100</td><td>0.0001</td><td>0.922995</td><td>0.878408</td><td>-0.0445862</td><td rowspan="1">robust rbf C=1 AUC 0.9029</td><td rowspan="1">robust rbf AUC 0.9230</td></tr>
<tr><td>robust</td><td>linear</td><td>0.020991</td><td>scale</td><td>0.922337</td><td>0.878847</td><td>-0.0434905</td><td rowspan="1">robust linear C=1 AUC 0.9079</td><td rowspan="1">robust linear AUC 0.9223</td></tr>
<tr><td>course</td><td>linear</td><td>0.0045816</td><td>scale</td><td>0.913169</td><td>0.862826</td><td>-0.0503432</td><td rowspan="1">course linear C=1 AUC 0.9105</td><td rowspan="1">course linear AUC 0.9132</td></tr>
<tr><td>course</td><td>rbf</td><td>20</td><td>0.003</td><td>0.911555</td><td>0.860941</td><td>-0.0506138</td><td rowspan="1">course rbf C=1 AUC 0.8975</td><td rowspan="1">course rbf AUC 0.9116</td></tr>
</tbody>
</table>

<!-- matched_drop:end -->

**表 23 解读。** 两种表示下双核 AUC 都下降，幅度约 0.043–0.051。结果支持这两列携带排序信息，且这一现象在两种预处理下均可观察到。

<!-- raw_drop:start -->

<table>
<thead>
<tr><th>model</th><th>alpha</th><th>full</th><th>reduced</th><th>delta</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>Lasso</td><td>0.00855467</td><td>0.525123</td><td>0.385853</td><td>-0.13927</td><td rowspan="1">课程 Lasso R² 0.5255</td><td rowspan="1">只补全 Lasso R² 0.5251</td></tr>
<tr><td>Ridge</td><td>19.12</td><td>0.52569</td><td>0.388435</td><td>-0.137255</td><td rowspan="1">课程 Ridge R² 0.5228</td><td rowspan="1">只补全 Ridge R² 0.5257</td></tr>
</tbody>
</table>

<!-- raw_drop:end -->

**表 24 解读。** 只补全回归时，岭回归和 Lasso 的 R² 分别下降 0.1373 和 0.1393。深度 3 树在相同删列对照下，R² 从 0.2921 升至 0.3376，RMSE 从 1.0139 降到 0.9820，MAE 却从 0.7121 升至 0.7150。删除候选分裂变量会改变浅树的分区，因而模型变化方向可能不同。ca 来自荧光透视，thal 来自额外灌注检查；若要在这些检查之前做初筛，应采用只含当时可获得特征的结果。

### 6.2 特征缩放对 SVM 最优 C 和树分裂的影响

第 4.2–4.3 节比较完整预处理方案。为单独考察尺度，这里再固定独热编码、分类权重、特征块倍率及 RBF 的 γ，各扫 11 档 C，只改变连续列的缩放方式。

<!-- scaling:start -->

<table>
<thead>
<tr><th>kernel</th><th>scale</th><th>C</th><th>auc</th><th>accuracy</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>rbf</td><td>robust</td><td>0.2</td><td>0.924964</td><td>0.867978</td><td rowspan="1">课程 rbf AUC 0.8975</td><td rowspan="1">该缩放最佳 C AUC 0.9250</td></tr>
<tr><td>linear</td><td>robust</td><td>0.008</td><td>0.921892</td><td>0.871257</td><td rowspan="1">课程 linear AUC 0.9105</td><td rowspan="1">该缩放最佳 C AUC 0.9219</td></tr>
<tr><td>rbf</td><td>standard</td><td>0.3</td><td>0.919482</td><td>0.871202</td><td rowspan="1">课程 rbf AUC 0.8975</td><td rowspan="1">该缩放最佳 C AUC 0.9195</td></tr>
<tr><td>linear</td><td>standard</td><td>0.01</td><td>0.916391</td><td>0.864645</td><td rowspan="1">课程 linear AUC 0.9105</td><td rowspan="1">该缩放最佳 C AUC 0.9164</td></tr>
<tr><td>linear</td><td>none</td><td>0.03</td><td>0.914198</td><td>0.854754</td><td rowspan="1">课程 linear AUC 0.9105</td><td rowspan="1">该缩放最佳 C AUC 0.9142</td></tr>
<tr><td>rbf</td><td>none</td><td>0.1</td><td>0.619949</td><td>0.541257</td><td rowspan="1">课程 rbf AUC 0.8975</td><td rowspan="1">该缩放最佳 C AUC 0.6199</td></tr>
</tbody>
</table>

<!-- scaling:end -->

**表 25 解读。** RBF 在不缩放、Z-score、稳健缩放下的最优 C 分别为 0.1、0.3、0.2；线性核由不缩放的 0.03 移至 Z-score 的 0.01、稳健缩放的 0.008。尺度改变了 RBF 的样本间距离和线性 SVM 的系数惩罚代价。树在单列上按大小顺序寻找阈值，单调缩放保留顺序，所以通常不需标准化。

![固定编码只改变尺度的 C 扫描](figures/scan_scaling.png)

**图 13 解读。** 左右两幅分别比较线性核和 RBF 核；同一幅内只改变连续特征的缩放方式。RBF 的最佳验证 AUC 从原量纲下的 0.6199 升至稳健缩放后的 0.9250，最佳 C 也从 0.1 移至 0.2。仅在原量纲下调 C，未能弥补距离受大数值列支配的影响。

### 6.3 单次 80/20 划分的波动与固定五折结果

<!-- split:start -->

<table>
<thead>
<tr><th>min_r2</th><th>max_r2</th><th>std_r2</th><th>fixed_r2</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>-0.200833</td><td>0.315068</td><td>0.1319</td><td>0.29215</td><td rowspan="1">课程深度 3 R² 0.2921</td><td rowspan="1">深度扫描 R² 0.2921</td></tr>
</tbody>
</table>

<!-- split:end -->

**表 26 解读。** 同一棵深度 3 的树，种子 0–9 的十次划分得到 R² 最小 −0.2008、最大 0.3151、标准差 0.1319；固定五折为 0.2921。仅换一次测试集就可能把结论从“优于均值参考”变成“弱于均值参考”。

![十次单次划分与固定五折](figures/ablation_random_splits.png)

**图 14 解读。** 每个点代表一个随机种子的 80/20 划分，虚线是相同深度回归树的固定五折 R²（0.2921）。单次结果从 −0.2008 到 0.3151；只挑一个种子，甚至会改变模型是否优于均值参考的判断。

### 6.4 二次多项式特征对岭回归性能的影响

为检验容量，用第 8 节的独热稳健岭回归作配对起点，保留相同样本、折和目标。加入平方项与交互项，对展开后的列在折内标准化，再扫描更强的正则化。

<!-- dense_capacity:start -->

<table>
<thead>
<tr><th>mode</th><th>alpha</th><th>r2</th><th>mae</th><th>rmse</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>linear</td><td>13.7306</td><td>0.541334</td><td>0.593549</td><td>0.827253</td><td rowspan="1">课程岭回归 R² 0.5228</td><td rowspan="1">该表示最佳 α R² 0.5413</td></tr>
<tr><td>quadratic</td><td>978.028</td><td>0.484024</td><td>0.646282</td><td>0.875753</td><td rowspan="1">课程岭回归 R² 0.5228</td><td rowspan="1">该表示最佳 α R² 0.4840</td></tr>
</tbody>
</table>

<!-- dense_capacity:end -->

**表 27 解读。** 展开使输入从 22 维增至 275 维，验证 R² 从 0.5413 降至 0.4840。更强的表达能力在当前样本量下没有改善验证表现，与树加深后小叶节点易受波动影响的现象一致；两种模型增加复杂度的具体方式不同。

![线性表示与二次表示的岭回归](figures/scan_capacity.png)

**图 15 解读。** 两条曲线使用相同的 71 档 α。线性表示在 α≈13.73 时达到 R² 0.5413，二次表示需要更强的惩罚（α≈978.03），最佳 R² 仍只有 0.4840。在给两种表示同等调参机会后，增加平方项和交互项仍未带来验证收益。

## 7. 讨论题

### 四项消融实验的主要结论

**A. 两种预处理下删 ca 和 thal。** 标准化与稳健表示下，删列都使双核 AUC 下降。若服务于检查前初筛，应报告届时能取得的输入；含专项检查的成绩描述了不同的使用场景。

**B. 三种预处理的 C 扫描。** 课程标准化、原量纲、自选表示的线性核分别选出 C≈0.00458、0.79123、0.02099。第 6.2 节进一步固定编码，单独改变尺度后仍观察到最优 C 漂移。

**C. 单次划分与固定五折。** 十次划分的 R² 跨过零点，报告最好的一次会掩盖抽到不同患者时的波动。固定五折使所有患者都接受一次验证，各模型也可以配对比较。

**D. 增加模型容量。** 每种表示都扫描 71 档 α，二次岭回归的最佳 R² 仍比线性表示低约 0.0573。与完整树的小叶节点相似，增加可拟合的模式没有在这批患者中带来稳定的验证收益。

### 课程综合讨论

以下三题另存于 [analysis.md](analysis.md)，每题使用本次固定五折所得数字。

### 7.1 非线性核的收益与局限

在全列标准化、默认参数下，线性核的 AUC 为 0.9105，高于 RBF 的 0.8975。分别以五折 AUC 选参后，线性核达到 0.9132，RBF 为 0.9116，两者相差约 0.0016。若以调参后配置的准确率比较，线性核为 85.14%，RBF 为 84.15%，两项指标都支持选线性核。固定 C=10，把 gamma 从 0.01 提到 10，RBF 的训练 AUC 从 0.9411 升到 1.0000，验证 AUC 却从 0.9049 降到 0.7142。核函数 exp(−γ‖x−x′‖²) 随距离衰减，高 γ 让训练点只影响很小的邻域，训练排序很好也难以泛化。从默认线性核出发，仅换默认 RBF 会损失 0.0130 AUC，而给 RBF 调参可收回约 0.0140。本次按 AUC 选择线性核；两个核的微小差距支持线性边界已经抓住大部分可用信号。

### 7.2 分类与回归结果对数据特征的共同解释

分类实验中，调参后的两种核 AUC 都在 0.911 左右，弯曲边界带来的排序收益很小。回归实验中，只补全的岭回归 R² 为 0.5257，高于深度 3 树的 0.2921。把树放开到不限深度，叶节点内的样本数中位数降至 2，R² 随之降到 0.0034。两条实验线共同支持一个解释：在这 303 例上，若干特征的加权组合已经包含稳定信息，进一步细分样本容易受到小样本波动影响。删除 ca、thal 后，标准化线性 SVM 的 AUC 下降 0.0503，只补全的岭回归 R² 下降 0.1373，也说明两个任务使用了部分相同的信息。这个判断来自各任务内部的比较，证据限于当前数据和候选模型。

### 7.3 回归预测用于分类时的排序能力与阈值效应

把只补全岭回归（α≈19.120）的折外严重度预测直接当分数，AUC 为 0.9092，与课程标准化线性 SVM 的 0.9132 和 RBF 的 0.9116 接近。取阈值 0.3 时，岭回归的召回率达 0.9569，但准确率只有 0.7227，F1 为 0.7603。阈值升至 1.0 后，准确率升到 0.8513，F1 升到 0.8250，均超过 RBF，接近线性 SVM 的准确率 0.8514 和 F1 0.8259，召回率则降到 0.7698。因此按排序看，岭回归与 SVM 接近；若要求给出阳性或阴性，阈值选择足以改变模型排序。回归训练使用的 0–4 级与二分类共用同一标签来源，预测较高严重度也常把阳性排在阴性前面。它同时要拟合阳性内部的等级差异，输出没有概率含义，实际筛查阈值还需按漏诊和误报的代价验证。

<!-- raw_threshold:start -->

<table>
<thead>
<tr><th>threshold</th><th>accuracy</th><th>precision</th><th>recall</th><th>f1</th><th>auc</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>0.3</td><td>0.722678</td><td>0.632222</td><td>0.956878</td><td>0.760323</td><td>0.909211</td><td rowspan="4">课程线性 SVM 准确率 0.8349</td><td rowspan="4">岭回归表列阈值最高 准确率 0.8513</td></tr>
<tr><td>0.5</td><td>0.769016</td><td>0.690677</td><td>0.914021</td><td>0.784723</td><td>0.909211</td></tr>
<tr><td>0.7</td><td>0.824863</td><td>0.781815</td><td>0.870635</td><td>0.821098</td><td>0.909211</td></tr>
<tr><td>1</td><td>0.851311</td><td>0.894695</td><td>0.769841</td><td>0.825037</td><td>0.909211</td></tr>
</tbody>
</table>

<!-- raw_threshold:end -->

**表 28 解读。** 四个阈值共享同一组折外连续预测，因此 AUC 相同；变化来自判为阳性的界线。

## 8. 自选最优模型与完整 pipeline

第 4 节按 AUC 比较模型的排序能力。本节回到“尽量提高默认阈值准确率”的探索目标，在独热与稳健缩放之外，调整正类权重、类别特征及 ca 的倍率。回归扩展则比较特征表示、预测截断和严重度的表示方式。

<!-- classification:start -->

<table>
<thead>
<tr><th rowspan="2">模型</th><th colspan="5">基线（固定超参）</th><th colspan="5">我的最优（扫描后）</th></tr>
<tr><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th></tr>
</thead>
<tbody>
<tr><td>SVM rbf</td><td>0.8381</td><td>0.8526</td><td>0.7839</td><td>0.8153</td><td>0.8975</td><td>0.8779</td><td>0.9177</td><td>0.8061</td><td>0.8568</td><td>0.9210</td></tr>
<tr><td>SVM linear</td><td>0.8349</td><td>0.8367</td><td>0.7984</td><td>0.8153</td><td>0.9105</td><td>0.8713</td><td>0.8969</td><td>0.8130</td><td>0.8517</td><td>0.9219</td></tr>
<tr><td>训练折多数类参考线</td><td>0.5413</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.5000</td><td>0.5413</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.5000</td></tr>
</tbody>
</table>

<!-- classification:end -->

**表 29 解读。** 按默认阈值准确率选择时，RBF 使用 C=0.32、γ=0.01，独热列与 ca 乘 1.5，得 87.79%；线性核使用 C=0.008、正类权重 1.15，得 87.13%。两者的 AUC 很接近，线性核略高。若连阈值一起选择，RBF 在 C=0.32、γ=0.025、正类权重 1.07、阈值 0.1 时达到固定五折搜索峰值 88.12%。

<!-- nested:start -->

<table>
<thead>
<tr><th>mode</th><th>accuracy</th><th>auc</th><th>recall</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>onehot_robust</td><td>0.861366</td><td>0.916204</td><td>0.791005</td><td rowspan="4">课程固定 RBF 准确率 0.8381</td><td rowspan="4">内层选参 外层准确率 0.8614</td></tr>
<tr><td>onehot_standard</td><td>0.854754</td><td>0.917536</td><td>0.783862</td></tr>
<tr><td>standard_all</td><td>0.851311</td><td>0.911383</td><td>0.776984</td></tr>
<tr><td>standard_continuous</td><td>0.838087</td><td>0.906465</td><td>0.77672</td></tr>
</tbody>
</table>

<!-- nested:end -->

**表 30 解读。** 在同一内层候选空间按准确率选参时，自选表示的外层准确率为 86.14%，全列标准化为 85.13%，差约 1.01 个百分点。此处比较的是预处理方案；专门对特征加权流程做的小网格嵌套复核得到 83.81%。88.12% 来自反复用于选择的五折，不能作为独立测试准确率。[加权搜索与嵌套复核明细](Classification_SVM/Weighted_Preprocessing/summary.md)

<!-- regression:start -->

<table>
<thead>
<tr><th rowspan="2">模型</th><th colspan="3">基线（固定超参）</th><th colspan="3">我的最优（扫描后）</th><th rowspan="2">相对训练均值的 R² 提升</th><th rowspan="2">相对 R²=0 的提升</th></tr>
<tr><th>R²</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAE</th><th>RMSE</th></tr>
</thead>
<tbody>
<tr><td>预剪枝回归树</td><td>0.2922</td><td>0.7121</td><td>1.0139</td><td>0.2921</td><td>0.7121</td><td>1.0139</td><td>+0.3038</td><td>+0.2921</td></tr>
<tr><td>岭回归</td><td>0.5228</td><td>0.6348</td><td>0.8423</td><td>0.5413</td><td>0.5938</td><td>0.8273</td><td>+0.5530</td><td>+0.5413</td></tr>
<tr><td>Lasso</td><td>0.5255</td><td>0.6330</td><td>0.8402</td><td>0.5378</td><td>0.5946</td><td>0.8303</td><td>+0.5494</td><td>+0.5378</td></tr>
<tr><td>累积分级岭回归</td><td>—</td><td>—</td><td>—</td><td>0.5442</td><td>0.6011</td><td>0.8252</td><td>+0.5559</td><td>+0.5442</td></tr>
<tr><td>训练折均值参考线</td><td>-0.0117</td><td>1.0148</td><td>1.2288</td><td>-0.0117</td><td>1.0148</td><td>1.2288</td><td>—</td><td>—</td></tr>
</tbody>
</table>

<!-- regression:end -->

**表 31 解读。** 扩展岭回归对类别做独热编码、连续量做稳健缩放，选 α≈15.107，将预测截断到 0–4。相对第 5 节只补全岭回归，R² 从 0.5257 升至 0.5413，MAE 从 0.6342 降至 0.5938。累积分级方案分别预测 num≥1 至 num≥4，将各项截断到 0–1 再求和；固定五折 R² 为 0.5442，MAE 为 0.6011。嵌套外层上累积分级和直接岭回归 R² 分别为 0.5420、0.5403，MAE 为 0.6034、0.5942。若重视平均误差，直接岭回归更合适。

### 8.1 最终分类配置的参数扫描与逐项消融

原加权搜索包含 8,070 组配置。下图取稳健缩放、独热列与 ca 均乘 1.5 的加权 RBF，左右两侧各含 9 个 C × 9 个 γ。左图使用正类权重 1、阈值 0；右图使用正类权重 1.07，每格从同一组候选阈值中选准确率最高者。方框标出各图的一个最高点。两侧同时改变了权重和阈值规则，组件贡献要看下表的配对结果。

![最终加权 RBF 在两种决策设置下的固定五折准确率，共 162 个配置](figures/scan_final_weighted_rbf.png)

**图 16 解读。** 左图在默认阈值下最高为 87.79%，右图联合选择阈值后最高为 88.12%。两图还使用了不同的正类权重，不能把两处峰值的差额全部归给阈值；下表固定同一个模型，再测阈值的单独作用。

以下每行以 88.12% 的峰值配置为起点，固定 C=0.32、γ=0.025 和五折划分，一次改变一项设置；删除两列时在剩余特征上重新拟合。指标为五折平均值。[逐折消融明细](tables/final_rbf_ablation.csv)

<!-- peak_components:start -->

<table>
<thead>
<tr><th>配置</th><th>accuracy</th><th>precision</th><th>recall</th><th>f1</th><th>auc</th><th>准确率变化（百分点）</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>完整峰值配置</td><td>0.881202</td><td>0.932052</td><td>0.798677</td><td>0.859184</td><td>0.91976</td><td>0</td><td rowspan="6">课程 RBF 准确率 0.8381</td><td rowspan="6">完整峰值配置 准确率 0.8812</td></tr>
<tr><td>阈值恢复为 0</td><td>0.858033</td><td>0.869839</td><td>0.813228</td><td>0.839146</td><td>0.91976</td><td>-2.31694</td></tr>
<tr><td>正类权重恢复为 1</td><td>0.867978</td><td>0.930215</td><td>0.769841</td><td>0.841448</td><td>0.918619</td><td>-1.3224</td></tr>
<tr><td>独热列倍率恢复为 1</td><td>0.851475</td><td>0.905701</td><td>0.755291</td><td>0.822103</td><td>0.922344</td><td>-2.97268</td></tr>
<tr><td>ca 倍率恢复为 1</td><td>0.854809</td><td>0.88629</td><td>0.784127</td><td>0.830757</td><td>0.915522</td><td>-2.63934</td></tr>
<tr><td>删除 ca 和 thal</td><td>0.78235</td><td>0.823341</td><td>0.676455</td><td>0.741113</td><td>0.873597</td><td>-9.88525</td></tr>
</tbody>
</table>

<!-- peak_components:end -->

**表 32 解读。** 只把阈值从 0 提到 0.1，准确率由 85.80% 升到 88.12%（+2.32 个百分点），精确率由 86.98% 升至 93.21%，召回率由 81.32% 降至 79.87%。判阳性更严格，误报减少，同时漏掉了一部分阳性；患者排序相同，AUC 保持 0.9198。因此，若目标是筛查时尽量少漏诊，不能仅凭 88.12% 的准确率选阈值。

去掉独热列的额外倍率后，准确率降到 85.15%，AUC 却升到 0.9223：在固定阈值下选对更多患者，与在所有阈值上得到更好的总体排序，是两个不同目标。删除 ca 和 thal 使准确率从 88.12% 降至 78.23%，召回率降至 67.65%，说明这个峰值依赖两项专项检查。各项变化都相对于同一个完整配置计算，它们可能相互影响，不能把降幅相加。这些数值描述同一批选参折上的差异。

### 8.2 冻结模型的删列对照

<!-- final_drop:start -->

<table>
<thead>
<tr><th>冻结模型</th><th>指标</th><th>全部特征</th><th>移除 ca、thal</th><th>差值</th><th>基线（固定超参）</th><th>我的最优（扫描后）</th></tr>
</thead>
<tbody>
<tr><td>默认阈值 RBF</td><td>accuracy</td><td>0.877869</td><td>0.77235</td><td>-0.105519</td><td rowspan="1">课程 rbf 准确率 0.8381</td><td rowspan="1">冻结配置 accuracy 0.8779</td></tr>
<tr><td>线性 SVM</td><td>accuracy</td><td>0.871257</td><td>0.785519</td><td>-0.0857377</td><td rowspan="1">课程 linear 准确率 0.8349</td><td rowspan="1">冻结配置 accuracy 0.8713</td></tr>
<tr><td>直接岭回归</td><td>r2</td><td>0.541303</td><td>0.417697</td><td>-0.123606</td><td rowspan="1">课程 ridge R² 0.5228</td><td rowspan="1">冻结配置 r2 0.5413</td></tr>
<tr><td>Lasso</td><td>r2</td><td>0.537759</td><td>0.416378</td><td>-0.121381</td><td rowspan="1">课程 lasso R² 0.5255</td><td rowspan="1">冻结配置 r2 0.5378</td></tr>
<tr><td>累积分级岭回归</td><td>r2</td><td>0.544246</td><td>0.41884</td><td>-0.125407</td><td rowspan="1">课程无此模型的固定基线</td><td rowspan="1">冻结配置 r2 0.5442</td></tr>
</tbody>
</table>

<!-- final_drop:end -->

**表 33 解读。** 默认阈值 RBF 删除两列后，准确率从 87.79% 降到 77.23%；累积分级岭回归的 R² 从 0.5442 降到 0.4188。两种任务都利用了这些检查的信息。表中直接岭回归和累积分级岭回归的降幅接近，仅改变回归目标的表示，难以弥补检查信息的缺失。

### 8.3 累积分级岭回归的正则化扫描

在同一套独热编码、稳健缩放和固定五折下，直接岭回归与累积分级岭回归分别扫描 67 档 α（0.3–80）。前者拟合 num 并把输出限制到 0–4；后者拟合四个等级阈值，每项限制到 0–1 后求和。图中虚线标记此前冻结的 α=7。[两种目标的逐参数结果](tables/final_target_grid.csv)

![直接回归与累积分级岭回归的 R² 和 MAE，各 67 档 α](figures/scan_final_ordinal.png)

**图 17 解读。** 固定 α=7 时，改用累积分级目标使 R² 从 0.5408 升到 0.5442，MAE 从 0.5930 升到 0.6011。累积分级在平方误差口径下略好，直接回归在平均偏离级数上更好。加密后累积分级的最高 R² 出现在 α≈8.56（0.54432），与冻结值 α=7（0.54425）仅差约 0.00007；原先选定的 α 已处在接近最优的平台。第 8 章总表与删列实验沿用冻结值，使各项比较对应同一个模型。

## 9. 实验日志

| 与预期不符的发现 | 可检验的原因假设 | 验证及结果 |
|---|---|---|
| 同一基线，硬标签 AUC 让 RBF（0.8342）领先线性核（0.8324） | 阈值化制造并列分数，丢失排序信息 | 固定折、模型和患者，改用连续分数重算，线性核 0.9105、RBF 0.8975，排序翻转 |
| 树从深度 3 长到 4，MAE 降了 0.0182，R² 却降了 0.0079 | 少量大残差对平方误差贡献过高 | 按绝对残差是否超过一级分组，约 22%–24% 的样本贡献了超过 82% 的平方误差 |
| 删去两项检查，岭回归 R² 降 0.1373，浅树却升 0.0455 | 浅树的变化可能集中于较大的误差 | 固定深度与样本重算，树的 RMSE 降至 0.9820，MAE 却升至 0.7150。两个指标支持误差分布发生变化，具体哪些分支导致变化仍待逐样本核查 |

**表 34 解读。** 这些对照的共同点是保留原来的折和受试者，只改变要检查的一步，再看结论是否还能成立。

## 10. 讨论与反思

### 10.1 评估中容易混淆的指标与比较条件

本次最容易混淆的是评估口径。同一 SVM 可以同时给出类别和连续分数，用错输出仍然能算出一个看似合理的 AUC；第 4.5 节用同一批折外预测检出了排序翻转。另一个问题是把课程基线、只补全回归和自选扩展写在同一列里。这里给每个结果注明预处理、选参指标和比较对象，再核对同一折上的变化。即使流程正确，频繁用这 303 人选择参数仍可能高估性能，外部患者上的表现尚待验证。

### 10.2 资料与代码来源

- 课程 Assignment 4 讲义 §§2–8 及第 11、12 章课件，提供任务定义、固定折、指标口径、SVM 与剪枝及正则化的讨论题。
- 课程配套 assignment4-data/README.md、heart_cleveland.csv、splits.json 与 baselines.py，分别用于字段解释、实验数据、折划分与固定基线核验。原始数据为 UCI Cleveland Heart Disease。[UCI 数据集](https://archive.ics.uci.edu/dataset/45/heart+disease)
- 实现采用 scikit-learn 的 SVC、决策树、岭回归、Lasso 和预处理接口，具体依赖版本见 requirements.txt。[scikit-learn 文档](https://scikit-learn.org/stable/)
- OpenAI Codex，本作业对话，2026 年 11 月。用于脚本整合、实验核对、图表及报告草拟。

### 10.3 AI 使用声明

本作业使用 OpenAI Codex 协助编写和整合代码。
一次具体纠正发生在核对 Task A（3）时：Codex 此前的说明覆盖了线性核扫 C，却没有完整回答两种核对 C 的敏感性是否相同；作者对照题目指出遗漏，随后补入共同 C 取值下两种核的训练 AUC、验证 AUC 及差距。代码与数值另用三次基线复现、固定折行号检查、连续分数与硬标签对照以及逐折残差统计核验。