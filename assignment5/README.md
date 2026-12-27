# Assignment 5 · DermaMNIST 七分类

按 BME1322 Assignment 5 讲义实现 MLP、CNN 和 ViT，包含推理、温度缩放、选择性预测、Grad-CAM、attention rollout 与消融。仅供课程使用，请使用教师指定的私有仓库。

## 当前版本

按 2026-12-27《Assignment 5 勘误与复现说明》核对。每个模型逐种子要求 |Δmacro-F1| ≤ 0.030 且 |Δaccuracy| ≤ 0.015。MLP、CNN、ViT 的种子 0 均通过。种子 1、2 和正式消融尚未完成，报告与讨论待写。

随附预测和图来自已有的种子 0 检查点（CUDA 训练 40 轮，CPU 重新推理，测试集 2005 张）。原目录代码跨轮保留数据加载进程，当前代码按参考实现每轮重新创建进程。未重训。正式训练固定 4 个数据加载进程。CUDA 训练启用 AMP，CPU 训练使用 FP32，数值结果可能不同。

`preds/summary_metrics.json` 中，`checked_passed` 表示已核对种子是否均通过。三种子未齐时 `all_passed` 为 null，缺少的种子见 `missing_seeds`。单种子的标准差不能用于估计跨种子波动。

课程原始 `baseline_scores.json` 的 `per_class_recall_mean` 实为逐类 F1。本项目从预测分别计算逐类召回率与逐类 F1，并在汇总时逐种子检查。七类召回率的均值应等于 balanced accuracy，七类 F1 的均值应等于 macro-F1。类别顺序见 `classes`。

## 准备

将课程原始 `assignment5-data/` 放在与 `assignment5/` 同级的位置，保留其中的 `dermamnist_28.npz` 和 `baseline_scores.json`。仅提交 `assignment5/`，请勿上传数据目录。也可用 `--data` 指定 NPZ 路径，核对时读取它旁边的参考 JSON。

在独立 Python 环境中，从仓库根目录执行以下命令。本机验证环境为 Python 3.14.10，依赖版本见 requirements.txt。

```bash
cd assignment5
python -m pip install -r requirements.txt
```

## 运行

首次检查可用以下命令。它在官方划分上只训练一轮，输出隔离到 runs/quick/，不会覆盖随附结果。

```bash
python main.py --stage all --seeds 0 --epochs 1 --num_workers 4 --skip_ablations --runs_dir runs/quick --preds_dir runs/quick/preds --fig_dir runs/quick/figures
```

完整实验使用种子 0、1、2，训练 40 轮，4 个数据加载进程。自动选择 CUDA 或 CPU。全量运行会更新默认输出目录。

```bash
python main.py --stage all
```

已有完整检查点时，执行第一条命令重新推理。只有种子 0 时，改用第二条。第三条命令演示单个模型的独立推理。

```bash
python main.py --stage infer
python main.py --stage infer --seeds 0
python infer.py --ckpt runs/cnn_s0/best.pt --split test --out preds/cnn_s0.csv
```

- `runs/<模型>_s<种子>/` 保存 best.pt、log.csv 和训练摘要，按讲义要求不上传。CPU 内存记录主进程启动以来的峰值，不含数据加载子进程。
- `preds/` 保存逐样本预测、指标和复现核对。全量运行另生成 ablations_summary.json。
- `figures/attribution/` 保存 12 张三联图和同图对比。热图逐图 min-max 归一化，叠加透明度为 0.4。自检原始数值见 explain_summary.json。

训练协议与参考值取自课程讲义及配套 baselines.py、baseline_scores.json。数据来源及许可见课程包 README.md。注意力累乘方法依据 Abnar 与 Zuidema（2020）。代码检查和整理使用了 OpenAI Codex。
