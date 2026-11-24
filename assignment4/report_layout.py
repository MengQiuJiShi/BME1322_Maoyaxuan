"""Lay out course comparisons and preserve the meaning of each table's controls."""
from html import escape
from itertools import groupby

import pandas as pd

BASE = "基线（固定超参）"
BEST = "我的最优（扫描后）"
SUMMARIES = {"matched_main", "raw_main", "classification", "regression"}


def cell(value):
    if pd.isna(value):
        return "—"
    return escape(f"{value:.6g}" if isinstance(value, float) else str(value))


def tr(tag, values):
    return "<tr>" + "".join(f"<{tag}>{cell(v)}</{tag}>" for v in values) + "</tr>"


def summary(key, frame):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"] if key in {"matched_main", "classification"} else ["R²", "MAE", "RMSE"]
    n = len(metrics)
    extras = list(frame.columns[3:])
    top = '<tr><th rowspan="2">模型</th>' + "".join(
        f'<th colspan="{n}">{label}</th>' for label in [BASE,BEST])
    top += "".join(f'<th rowspan="2">{cell(k)}</th>' for k in extras) + "</tr>"
    rows = []
    for model, fixed, best, *other in frame.itertuples(index=False, name=None):
        def unpack(s):
            return ["—"] * n if s == "—" else s.split(" / ")
        if "参考线" in model:
            fixed = best
        values = [*unpack(fixed), *unpack(best)]
        assert len(values) == 2*n
        rows.append(tr("td", [model, *values, *other]))
    return "\n".join(["<table>", "<thead>", top, tr("th", metrics*2), "</thead>", "<tbody>", *rows, "</tbody>", "</table>"])


def display_tables(sections, tables, markdown):
    defaults = sections["matched_fixed"].set_index("kernel")
    best = {k:sections["matched_"+k].set_index("mode") for k in ("linear","rbf")}
    raw_reg = pd.read_csv(tables/"regression_main.csv").set_index("model")
    imputed = pd.read_csv(tables/"imputed_regression.csv")
    scan = pd.read_csv(tables/"matched_svm.csv")
    same_scale = scan[(scan.C==1)&(scan.gamma=="scale")].set_index(["mode","kernel"])
    audit = sections["audit"]
    fixed_scores = audit.set_index(["模型","指标"]).iloc[:,0]
    tree_base = sections["all_depth"].set_index("parameter").loc["3","r2"]
    def score(value, metric, label):
        return f"{label} {metric} {value:.4f}"
    def svm(kernel, mode="course"):
        a = same_scale.loc[(mode,kernel),"auc"]
        b = best[kernel].loc[mode,"auc"]
        return score(a,"AUC",f"{mode} {kernel} C=1"),score(b,"AUC",mode+" "+kernel)
    def reg(name):
        fixed = raw_reg.loc[name.lower(),"course_r2"]
        optimum = imputed.loc[imputed.model==name,"r2"].max()
        return score(fixed,"R²","课程 "+name),score(optimum,"R²","只补全 "+name)
    def tree(opt, label):
        return score(tree_base,"R²","课程深度 3"),score(opt,"R²",label)
    def both(pairs):
        return tuple("；".join(items) for items in zip(*pairs))

    def references(key,r):
        if key=="audit":
            name,metric=r["模型"],r["指标"]
            base=f"{fixed_scores.loc[(name,metric)]:.6f}"
            if name in ("SVM (linear)","SVM (RBF)"):
                kernel="linear" if "linear" in name else "rbf"
                point=best[kernel].loc["course"]
                winner=scan[(scan["mode"]=="course")&(scan.kernel==kernel)&(scan.C==point.C)]
                if kernel=="rbf":
                    winner=winner[winner.gamma==str(point.gamma)]
                return base,f"{winner.iloc[0][metric]:.6f}"
            for label,model in [("Ridge","Ridge"),("Lasso","Lasso")]:
                if name.startswith(label):
                    g=imputed[imputed.model==model]
                    return base,f"只补全 {g.loc[g.r2.idxmax(),metric]:.6f}"
            if name.startswith("Regression Tree"):
                return base,f"深度扫描 {sections['all_depth'].set_index('parameter').loc['3',metric]:.6f}"
            return base,"仅作复现对照"
        if key in {"matched_fixed","course_classes","matched_sensitivity","auc_check"}:
            return svm(r["kernel"].lower())
        if key=="course_matrix":
            return svm(max(best,key=lambda k:best[k].loc["course","auc"]))
        if key in {"matched_linear","matched_rbf","matched_drop"}:
            kernel=r.get("kernel",key.split("_")[-1])
            return svm(kernel,r["mode"])
        if key=="gamma_rows":
            return svm("rbf")
        if key=="linear_rows":
            return both([svm("linear",m) for m in ["course","raw","robust"]])
        if key=="c_sensitivity":
            g=sections[key]
            fixed=g[g.C==1].iloc[0]
            return both([(score(fixed[c],"AUC",k+" C=1"),score(g[c].max(),"AUC",k+" 表列最佳"))
                         for k,c in [("线性","线性验证 AUC"),("RBF","RBF 验证 AUC")]])
        if key in {"all_depth","errors","split"}:
            return tree(sections["all_depth"].r2.max(),"深度扫描")
        if key=="tree":
            return tree(sections["tree"].iloc[-1].r2,"后剪枝路径扫描")
        if key.startswith("raw_") and key in {"raw_Ridge","raw_Lasso","raw_drop","raw_coef"}:
            if key=="raw_coef":
                return both([reg("Ridge"),reg("Lasso")])
            return reg(r["model"] if key=="raw_drop" else key.split("_")[1])
        if key=="scaling":
            k=r["kernel"]
            return score(defaults.loc[k,"auc"],"AUC","课程 "+k),score(r["auc"],"AUC","该缩放最佳 C")
        if key=="dense_capacity":
            return score(raw_reg.loc["ridge","course_r2"],"R²","课程岭回归"),score(r["r2"],"R²","该表示最佳 α")
        if key=="raw_threshold":
            return score(defaults.loc["linear","accuracy"],"准确率","课程线性 SVM"),score(sections[key].accuracy.max(),"准确率","岭回归表列阈值最高")
        if key=="peak_components":
            return score(defaults.loc["rbf","accuracy"],"准确率","课程 RBF"),score(sections[key].iloc[0].accuracy,"准确率","完整峰值配置")
        if key=="nested":
            return score(defaults.loc["rbf","accuracy"],"准确率","课程固定 RBF"),score(sections[key].accuracy.max(),"外层准确率","内层选参")
        if key=="final_drop":
            name=r["冻结模型"]
            if name=="累积分级岭回归":
                base="课程无此模型的固定基线"
            elif name in ("默认阈值 RBF","线性 SVM"):
                k="rbf" if "RBF" in name else "linear"
                base=score(defaults.loc[k,"accuracy"],"准确率","课程 "+k)
            else:
                k="ridge" if "岭" in name else "lasso"
                base=score(raw_reg.loc[k,"course_r2"],"R²","课程 "+k)
            return base,score(r["全部特征"],r["指标"],"冻结配置")
        raise KeyError(key)

    def render(key,frame):
        if key in SUMMARIES:
            return summary(key,frame)
        if key=="distribution":
            return markdown(frame)
        records=frame.to_dict("records")
        controls=[references(key,r) for r in records]
        body=[]
        for pair,group in groupby(zip(records,controls),key=lambda item:item[1]):
            chunk=list(group)
            for i,(row,_) in enumerate(chunk):
                values="".join(f"<td>{cell(v)}</td>" for v in row.values())
                if i==0:
                    values+="".join(f'<td rowspan="{len(chunk)}">{cell(v)}</td>' for v in pair)
                body.append("<tr>"+values+"</tr>")
        return "\n".join(["<table>","<thead>",tr("th",[*frame.columns,BASE,BEST]),"</thead>","<tbody>",*body,"</tbody>","</table>"])
    return render

