# Assignment 2

提交本目录 `assignment2/`，作业报告为 [report.md](report.md)。

## 环境与运行

建议 Python 3.10 或更新版本；本地验证为 Python 3.11.1、NumPy 1.26.4、Matplotlib 3.10.0。从项目根目录执行：

~~~powershell
python -m pip install -r assignment2/requirements.txt
python -B assignment2/main.py
~~~

默认数据位于本目录同级 `assignment2-data/mnist/`，包含课程四个 `*-ubyte.gz` 文件；数据不在提交目录内。也可指定路径：

~~~powershell
python -B assignment2/main.py --data-dir "你的MNIST目录"
~~~

程序重新训练、评估完整测试集，生成 `figures/` 和 `results/`。入口不依赖开发历史、预训练模型或已有结果，也不重写人工核对后的报告。

## 协议默认与优化配置

两个类的默认 `alpha=1.0` 都对应 Laplace：

- `NaiveBayesClassifier()`：84.33%。
- `BayesNetClassifier()`：固定最终 DAG、默认 Laplace，92.59%。

`main.py` 对主实验网络明确启用 ESS50，得到 92.66%：

~~~python
from bayes_net import BayesNetClassifier

model = BayesNetClassifier(alpha=1.0)
model.smoothing = "ess_uniform"
model.equivalent_sample_size = 50.0
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
~~~

入口同时评估默认网络，避免把 92.66% 写成无需设置选项的默认结果。

## 文件

~~~text
assignment2/
├── naive_bayes.py
├── bayes_net.py
├── main.py
├── requirements.txt
├── report.md
├── README.md
├── figures/
│   ├── bayesian_network.png
│   ├── preprocessing.png
│   ├── naive_bayes_confusion.png
│   ├── bayes_net_confusion.png
│   ├── bayes_net_protocol_default_confusion.png
│   ├── misclassified.png
│   └── examples/
└── results/
    ├── metrics.json
    ├── predictions.csv
    ├── predictions.npz
    ├── naive_bayes_confusion.csv
    ├── bayes_net_confusion.csv
    ├── bayes_net_protocol_default_confusion.csv
    ├── misclassified_examples.json
    ├── network_validation.csv
    ├── model_selection.json
    └── verification.json
~~~

`network_validation.csv` 和 `model_selection.json` 是冻结的选型与控制记录；`main.py` 不重新搜索模型，不覆盖它们。`results/verification.json` 保存最终本地核对结果。

按讲义将本目录放进课程 GitHub 仓库。不要提交 MNIST 原始数据或 `__pycache__/`。本次仅本地整理，没有创建压缩包或推送仓库。
