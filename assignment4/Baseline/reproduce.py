"""Reproduce the course reference using the exported Practice fold CSVs."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from baselines import CLASSIFIERS, REGRESSORS

if os.environ.get("PRACTICE_XLSX_LIBS"):
    sys.path.append(os.environ["PRACTICE_XLSX_LIBS"])
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "assignment4-data"
CLS = ("accuracy", "precision", "recall", "f1", "auc")
REG = ("r2", "mae", "rmse")
RUNS = 3
TOLERANCE = 0.01


def read_folds(task):
    task_dir = ROOT / "Dataset" / task
    base = pd.read_csv(task_dir / f"{task}.csv")
    raw = pd.read_csv(DATA / "heart_cleveland.csv")
    if task == "Test_A":
        raw["num"] = (raw["num"] > 0).astype(int)
    pd.testing.assert_frame_equal(base, raw)
    spec = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))["cleveland"]
    ids = set(range(spec["n"]))
    assert len(base) == len(ids)
    assert sorted(i for fold in spec["folds"] for i in fold) == sorted(ids)
    output = []
    for number, test in enumerate(spec["folds"], start=1):
        data = []
        for split, expected in (("train", ids - set(test)), ("test", set(test))):
            path = task_dir / f"Fold_{number}" / f"{split}.csv"
            frame = pd.read_csv(path).set_index("row_id")
            assert frame.index.tolist() == sorted(expected), path
            pd.testing.assert_frame_equal(frame.reset_index(drop=True),
                                          base.iloc[sorted(expected)].reset_index(drop=True))
            data.extend((frame.drop(columns="num"), frame["num"]))
        output.append(data)
    return output


def assess(folds, estimator, scale, classification, pruning_position=None):
    results = []
    for fold_number, (X_train, y_train, X_test, y_test) in enumerate(folds, 1):
        model = clone(estimator)
        row = {"fold": fold_number}
        if pruning_position is not None:
            imputed = SimpleImputer(strategy="median").fit_transform(X_train)
            path = model.cost_complexity_pruning_path(imputed, y_train).ccp_alphas
            alpha = float(path[round(pruning_position * (len(path) - 1))])
            model.set_params(ccp_alpha=alpha)
            row["ccp_alpha"] = alpha
        pipe = make_pipeline(SimpleImputer(strategy="median"),
                             StandardScaler() if scale else "passthrough", model)
        pipe.fit(X_train, y_train)
        prediction = pipe.predict(X_test)
        if classification:
            if hasattr(pipe, "decision_function"):
                test_score = pipe.decision_function(X_test)
                train_score = pipe.decision_function(X_train)
            else:
                test_score = pipe.predict_proba(X_test)[:, 1]
                train_score = pipe.predict_proba(X_train)[:, 1]
            row.update(accuracy=accuracy_score(y_test, prediction),
                       precision=precision_score(y_test, prediction, zero_division=0),
                       recall=recall_score(y_test, prediction, zero_division=0),
                       f1=f1_score(y_test, prediction, zero_division=0),
                       auc=roc_auc_score(y_test, test_score),
                       train_auc=roc_auc_score(y_train, train_score))
        else:
            row.update(r2=r2_score(y_test, prediction),
                       mae=mean_absolute_error(y_test, prediction),
                       rmse=np.sqrt(mean_squared_error(y_test, prediction)))
            if isinstance(model, DecisionTreeRegressor):
                row.update(depth=model.get_depth(), leaves=model.get_n_leaves())
        results.append(row)
    summary = {key: float(np.mean([row[key] for row in results]))
               for key in results[0] if key != "fold"}
    if not classification:
        summary["rmse"] = float(np.sqrt(np.mean([row["rmse"]**2 for row in results])))
    return summary, results


def official():
    output = subprocess.check_output(
        [sys.executable, str(HERE / "baselines.py"), "--json"], cwd=DATA,
        env={**os.environ, "PYTHONIOENCODING": "utf-8",
             "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, encoding="utf-8",
    )
    return json.loads(output[output.index("\n{") + 1:])


def scan(folds, classification):
    if classification:
        for c in (0.1, 1, 10, 100):
            yield "SVM (linear)", "C", c, None, assess(folds, SVC(kernel="linear", C=c), True, True)
            for gamma in ("scale", 0.01, 0.1, 1, 10):
                label = f"C={c}, gamma={gamma}"
                yield "SVM (RBF)", label, c, gamma, assess(folds, SVC(C=c, gamma=gamma), True, True)
    else:
        model = DecisionTreeRegressor(random_state=42)
        full = assess(folds, model, False, False)
        max_depth = max(row["depth"] for row in full[1])
        for depth in range(1, max_depth + 1):
            yield "Regression Tree (d=3)", "max_depth", depth, None, assess(
                folds, clone(model).set_params(max_depth=depth), False, False)
        yield "Regression Tree (d=3)", "max_depth", "None", None, full
        for position in (0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1):
            yield "Regression Tree (d=3)", "pruning_path_position", position, None, assess(
                folds, model, False, False, pruning_position=position)
        for alpha in (0, 0.01, 0.1, 1, 10, 100, 1000):
            yield "Ridge (alpha=1)", "alpha", alpha, None, assess(folds, Ridge(alpha=alpha), True, False)


def sheet(book, title, headers, rows):
    page = book.create_sheet(title)
    page.append(headers)
    for row in rows:
        page.append(list(row))
    for cell in page[1]:
        cell.fill = PatternFill("solid", fgColor="19465B")
        cell.font = Font(color="FFFFFF", bold=True)
    page.freeze_panes = "B2"
    page.auto_filter.ref = page.dimensions
    for column in page.columns:
        width = max(len(str(cell.value or "")) for cell in column)
        page.column_dimensions[column[0].column_letter].width = min(62, max(13, width + 3))
        for cell in column[1:]:
            if isinstance(cell.value, float):
                cell.number_format = "0.000000"


def export(task, references):
    classification = task == "Test_A"
    models, keys, prefix = (CLASSIFIERS, CLS, "cls") if classification else (REGRESSORS, REG, "reg")
    folds = read_folds(task)
    reference = references[0]
    history = []
    fold_rows = []
    for run in range(1, RUNS + 1):
        results = {}
        for name, model, scale in models:
            summary, detail = assess(folds, model, scale, classification)
            results[name] = summary
            fold_rows.extend([run, name, row["fold"], *(row[k] for k in keys)] for row in detail)
        history.append(results)
        print(f"{task}: completed fixed baseline run {run}/{RUNS}", flush=True)
    repeat_delta = max(abs(run[name][k] - history[0][name][k])
                       for run in history for name, _, _ in models for k in keys)
    audit = []
    for name, _, _ in models:
        ref = reference[f"cleveland/{prefix}/{name}"]
        for k in keys:
            values = [run[name][k] for run in history]
            difference = max(abs(value - ref[k]) for value in values)
            audit.append([name, k, ref[k], *values, difference,
                          "通过" if difference <= TOLERANCE else "超差"])
    max_delta = max(row[-2] for row in audit)
    assert repeat_delta <= 1e-12 and max_delta <= TOLERANCE

    selection = "auc" if classification else "r2"
    extra = ("train_auc",) if classification else ("depth", "leaves", "ccp_alpha")
    sweeps, scan_folds, best = [], [], {}
    for model, config, value, gamma, (summary, detail) in scan(folds, classification):
        tag = [model, config, value, gamma]
        fixed = history[0][model][selection]
        row = [*tag, *(summary.get(k) for k in (*keys, *extra)), fixed, summary[selection] - fixed]
        sweeps.append(row)
        scan_folds.extend([*tag, result["fold"], *(result.get(k) for k in (*keys, *extra))]
                          for result in detail)
        if model not in best or summary[selection] > best[model][0]:
            best[model] = (summary[selection], [*tag, fixed, summary[selection], summary[selection] - fixed])

    directory = HERE / "Result" / task
    book = Workbook()
    book.remove(book.active)
    sheet(book, "Best_vs_Baseline", ["模型", "参数", "值或 C", "gamma",
                                    f"基线 {selection}", f"最佳 {selection}", "差值"],
          (entry[1] for entry in best.values()))
    sheet(book, "Sweep", ["模型", "参数", "值或 C", "gamma", *keys, *extra,
                         f"基线 {selection}", f"Δ {selection}"], sweeps)
    sheet(book, "Sweep_Folds", ["模型", "参数", "值或 C", "gamma", "折", *keys, *extra], scan_folds)
    sheet(book, "Baseline_Check", ["模型", "指标", "课程基线", "第 1 次", "第 2 次", "第 3 次",
                                   "最大绝对差", "结论"], audit)
    sheet(book, "Baseline_Folds", ["运行", "模型", "折", *keys], fold_rows)
    sheet(book, "Method", ["设置", "说明"], [
        ["参数选择", f"同一固定五折的平均 {selection}"],
        ["预处理", "每折在训练数据上拟合中位数填补，按课程模型设置决定是否标准化"],
        ["row_id", "仅用于对齐样本，和 num 一起从输入特征排除"],
        ["AUC", "使用 decision_function 或正类概率"],
        ["RMSE", "汇总 RMSE 为五折 MSE 均值的平方根"],
        ["后剪枝", "每折用训练数据计算剪枝路径，按相对位置选择，实际 ccp_alpha 见 Sweep_Folds"],
        ["解释", "扫描和选参使用相同五折，最佳值是探索性结果"],
    ])
    workbook = directory / "Hyperparameter_Sweep.xlsx"
    book.save(workbook)
    checked = load_workbook(workbook, read_only=True)
    try:
        assert checked["Sweep"].max_row == len(sweeps) + 1
        assert checked["Baseline_Check"].max_row == len(audit) + 1
    finally:
        checked.close()

    lines = [
        f"# {task} 基线复现检查", "",
        "- [x] 用课程固定五折核对每份导出的 CSV、原始样本行号、输入特征及目标标签。",
        "- [x] 每折仅用训练记录拟合填补、标准化与模型。训练输入排除 row_id 和 num。",
        "- [x] 课程参考脚本以独立进程运行三次，三次 JSON 指标一致。",
        f"- [x] 练习目录的独立评估流程逐折完整重跑三次，汇总指标最大重复差为 {repeat_delta:.3g}。",
        f"- [x] 全部 {len(audit)} 项指标均在 0.01 容差内，最大绝对差为 {max_delta:.8f}。",
        f"- [x] 参数扫描共 {len(sweeps)} 组，使用固定五折的 {selection} 选参。折级指标已保存。",
        "", f"运行环境为 Python {sys.version.split()[0]} 与 scikit-learn {sklearn_version}。",
        "", "| 模型 | 指标 | 课程值 | 第 1 次 | 第 2 次 | 第 3 次 | 最大绝对差 | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, metric, official_value, first, second, third, delta, status in audit:
        lines.append(f"| {name} | {metric} | {official_value:.6f} | {first:.6f} | "
                     f"{second:.6f} | {third:.6f} | {delta:.8f} | {status} |")
    lines.extend(["", "逐折基线、完整扫描及基线对照见 [Hyperparameter_Sweep.xlsx](Hyperparameter_Sweep.xlsx)。",
                  "", "三次重复使用相同数据和参数，用于检查确定性。扫描最优值来自同一组验证折。"])
    (directory / "Reproducibility_Checklist.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{task}: {len(audit)} checks, max delta={max_delta:.8f}, {len(sweeps)} scan rows", flush=True)
    for _, row in best.values():
        print(row, flush=True)


@threadpool_limits.wrap(limits=1)
def main():
    references = [official() for _ in range(RUNS)]
    assert all(reference == references[0] for reference in references)
    for task in ("Test_A", "Test_B"):
        export(task, references)


if __name__ == "__main__":
    main()
