# 广义五子棋：冻结 CPU 提交版

Python 3.11 或以上，仅使用标准库，无需 CUDA、PyTorch、C++ 编译器或哈希库。
GUI 使用 Tkinter，Windows 官方 Python 安装器包含它；Linux 可安装 python3-tk。

在仓库根目录运行：

```sh
python assignment1/main.py
python assignment1/main.py --cli --mode hvh --board 9 --win 4
python assignment1/main.py --cli --mode hva --human 2 --board 15 --win 5
python assignment1/main.py --cli --mode ava --board 9 --win 4 --time 5 --games 2 --white assignment1/random_ai.py
```

Windows 也可双击 `assignment1/play.pyw`。GUI 提供人人、人机、机机模式，
棋盘大小、连珠数、AI 时限、双方 AI 文件选择、新局与棋谱导出。
坐标从 0 开始；棋盘合法范围 5≤N≤15、3≤K≤N，长连同样获胜。

课程裁判直接加载独立文件，不需要同目录辅助模块：

```sh
python teacher_code/arena.py assignment1/gomoku_ai.py teacher_code/random_ai.py --board 15 --win 5 --time 5 --games 2 --quiet
python tests/run_tests.py
python tests/gui_smoke.py
python tools/validate_submission.py
python assignment1/run_experiments.py --time 5 --output validation/experiments_5s.json
```

AI 使用迭代加深 Negamax（Minimax 的等价形式）与 Alpha-Beta 剪枝。
根节点先完整枚举双方 L1/L2；优先级为己方 L1、敌方 L1、己方 L2、敌方 L2。
L3 在有限时间内验证。普通局面使用线评分及 Lm 评分进行搜索，
再对接近的根候选执行均匀随机蒙特卡洛模拟。

冻结参数：线评分 g=0.5；Lm 层内权重 0.8**m，层级 4..ceil(K/2)+1；
Lm 最终占比 0.15，归一化尺度 4，取最佳三点按 1、0.25、0.125 聚合；
蒙特卡洛最大权重 0.15，按 samples/(samples+32) 缩减。
搜索使用时限的 85%，模拟截至 95%；模拟最多每候选 10000 次，预算不足时提前结束，
仅统计完成的模拟。评价分数是启发值，不解释为真实胜率。

`gomoku_ai.py` 不读文件、不访问网络、不使用预计算应答库。
测试过的时限及耗时以 `validation/` 中实际记录为准，实验 GPU 版不等同于本 CPU 版。

已保存的 `validation/cpu_experiments_100.json` 使用每步 0.1 秒，包含两组参数下
各 40 局随机基线、4 局自我对战和 6 局深度对比；不能将它称为 5 秒实验。
补充的每步 5 秒 100 局实验见 `validation/cpu_experiments_5s_100.json`，
组成同上；两批棋谱的独立回放及汇总见 `validation/report_statistics.json`。
另有默认 5 秒的完整裁判对战和压力局面记录，见 `validation/cpu_acceptance.json`。

运行日志生成于仓库根目录 `logs/`，不应提交运行产物。
课程工具 `teacher_code/` 保持原始内容，仅用于验收；它们来源于课程材料。
实验报告见 [report.md](report.md)，说明算法、实测结果、负面结果与适用边界。
