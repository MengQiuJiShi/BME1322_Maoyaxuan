# Assignment 2

提交本目录 `assignment2/`，作业报告为 [report.md](report.md)。

## 环境与运行

建议 Python 3.10 或更新版本；本地验证为 Python 3.11.1、NumPy 1.26.4、Matplotlib 3.10.0。

## 教师评测接口

助教按讲义直接加载 `naive_bayes.py` 与 `bayes_net.py`，将评测环境准备的原始像素数组传给模型：

~~~python
from naive_bayes import NaiveBayesClassifier
from bayes_net import BayesNetClassifier, extract_features

nb = NaiveBayesClassifier(alpha=1.0).fit(X_train, y_train)
nb_predictions = nb.predict(X_test)
bn = BayesNetClassifier(alpha=1.0).fit(X_train, y_train)
bn_predictions = bn.predict(X_test)
features = extract_features(X_test)
~~~

`X_train`、`X_test` 为 `(n_samples, 784)`、像素范围 0–255 的数组，`y_train` 为一维 0–9 标签。`fit` 返回模型自身，`predict` 返回一维整数标签。模型仅依赖 NumPy，不读取任何数据文件、保存结果、模型检查点或本机路径；直接加载模型不依赖 `main.py`。这两个文件可单独放入评测目录导入。

## 本地训练入口（数据由运行者另外提供）

只提交 `assignment2/`。以下是运行者机器上的本地目录布局示意，**数据目录不属于提交内容，也不得上传到课程仓库**。数据可以放在课程仓库之外，通过 `--data-dir` 指定。为了方便本地运行，也支持以下并排布局：

~~~text
本地运行目录（布局示意）/
├── assignment2/
│   ├── main.py
│   ├── naive_bayes.py
│   ├── bayes_net.py
│   └── ...
└── assignment2-data/          # 运行者本地数据，不提交
    └── mnist/
        ├── train-images-idx3-ubyte.gz
        ├── train-labels-idx1-ubyte.gz
        ├── t10k-images-idx3-ubyte.gz
        └── t10k-labels-idx1-ubyte.gz
~~~

在上述本地运行目录中执行：

~~~powershell
python -m pip install -r assignment2/requirements.txt
python -B assignment2/main.py
~~~

也可以进入 `assignment2/` 后运行：

~~~powershell
python -m pip install -r requirements.txt
python -B main.py
~~~

默认数据路径以 `main.py` 所在目录为基准解析，不依赖命令行当前目录，也没有本机用户名或桌面路径。先检查同级 `../assignment2-data/mnist/`，再检查作业目录内的 `assignment2-data/mnist/`。提交目录不包含原始数据；教师使用课程提供的数据即可。

数据放在其他位置时，可以指定相对路径（相对于运行命令时的当前目录）：

~~~powershell
python -B assignment2/main.py --data-dir ./其他数据目录/mnist
~~~

如果四个数据文件缺失，程序会说明已检查的位置和解决方式，不会下载数据。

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
    ├── verification.json
    └── interface_verification.json
~~~

`network_validation.csv` 和 `model_selection.json` 是冻结的选型与控制记录；`main.py` 不重新搜索模型，不覆盖它们。`results/verification.json` 保留此前完整核对记录；`results/interface_verification.json` 保存本次按讲义直接加载两个模型文件的 72 项接口检查与完整训练/测试结果。检查使用仅含两个模型文件的隔离目录，数据由外部检查程序传入，不加入提交目录。

按讲义将本目录放进课程 GitHub 仓库。不要提交 MNIST 原始数据或 `__pycache__/`。本次仅本地整理，没有创建压缩包或推送仓库。
