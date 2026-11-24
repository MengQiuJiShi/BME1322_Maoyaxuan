"""Tables for the matched experiments in the report."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from report_experiments import scores


def sections(root, tables):
    def read(key):
        return pd.read_csv(tables / (key + ".csv"))
    scan=read("matched_svm")
    best=scan.sort_values(["auc","accuracy"],ascending=False,kind="stable").groupby(["mode","kernel"]).head(1)
    course=best.query("mode=='course'")
    base=scan.query("mode=='course' and C==1 and gamma=='scale'")
    cols=["accuracy","precision","recall","f1","auc"]
    def pack(row, metrics):
        return " / ".join(f"{row[c]:.4f}" for c in metrics)
    summary=[]
    for row in course.to_dict("records"):
        b=base[base.kernel==row["kernel"]].iloc[0]
        summary.append([row["kernel"],pack(b,cols),pack(row,cols),row["auc"]-b.auc])
    dummy=read("classification_main").iloc[-1]
    summary.append(["多数类",pack(dummy,cols),pack(dummy,cols),0])
    result={"matched_main":pd.DataFrame(summary,columns=["核","基线（固定超参）","我的最优（扫描后）","ΔAUC"])}
    for k in ["rbf","linear"]:
        result["matched_"+k]=best[best.kernel==k][["mode","C",*(["gamma"] if k=="rbf" else []),"train_auc","auc","accuracy"]]
    result["linear_rows"]=scan.query("kernel=='linear'").pivot(index="C",columns="mode",values="auc").reset_index()
    result["gamma_rows"]=scan.query("kernel=='rbf' and C==10 and mode=='course'")[["gamma","train_auc","auc"]]
    sensitivity=scan[(scan["mode"]=="course") & ((scan.kernel=="linear") | (scan.gamma=="0.01")) & scan.C.isin([.001,.01,.1,.5,1])].copy()
    sensitivity["gap"]=sensitivity.train_auc-sensitivity.auc
    result["matched_sensitivity"]=sensitivity[["kernel","C","train_auc","auc","gap"]]
    pred=read("matched_predictions").query("mode=='course'")
    per=[]
    for (kernel,fold),d in pred.groupby(["kernel","fold"]):
        for label in [0,1]:
            y=(d.y.to_numpy()==label).astype(int)
            per.append(dict(kernel=kernel,label=label,**scores(y,d.score.to_numpy()*(1 if label else -1),d.pred.to_numpy()==label)))
    result["course_classes"]=pd.DataFrame(per).groupby(["kernel","label"],as_index=False).mean()
    winner=course.sort_values(["auc","accuracy"],ascending=False).iloc[0].kernel
    rbf=pred[pred.kernel==winner]
    cm=confusion_matrix(rbf.y,rbf.pred)
    result["course_matrix"]=pd.DataFrame(cm,columns=["预测阴性","预测阳性"]).assign(实际=["阴性","阳性"])[["实际","预测阴性","预测阳性"]]
    tree=pd.read_csv(root/"Regression_Model/Regression_Tree/Results/sweep.csv",keep_default_na=False)
    result["all_depth"]=tree.query("method=='max_depth'").drop(columns=["method","singleton_leaf_fraction"])
    result["matched_drop"]=read("matched_drop")
    result["raw_drop"]=read("imputed_drop")
    reg=read("imputed_regression")
    for m in ["Ridge","Lasso"]:
        result["raw_"+m]=reg[reg.model==m].drop(columns="model")
    coef=read("imputed_coefficients")
    cf=pd.DataFrame()
    best_ridge=reg.query("model=='Ridge'").nlargest(1,"r2").alpha.iloc[0]
    best_lasso=reg.query("model=='Lasso'").nlargest(1,"r2").alpha.iloc[0]
    for title,m,a in [("无惩罚","Ridge",0),(f"岭 α={best_ridge:.5g}","Ridge",best_ridge),(f"Lasso α={best_lasso:.5g}","Lasso",best_lasso),("Lasso α=30","Lasso",30)]:
        group=coef[(coef.model==m)&(coef.alpha==a)].groupby("feature")
        cf[title]=group.coef.mean()
        if m=="Lasso" and a==best_lasso:
            cf["Lasso 最优时归零折数"]=group.coef.apply(lambda z:(z==0).sum())
    result["raw_coef"]=cf.reset_index()
    baseline=read("regression_main").set_index("model")
    ref=baseline.loc["Training mean"]
    mets=["r2","mae","rmse"]
    regrows=[]
    for name,b,r in [("预剪枝树","tree",tree.query("method=='max_depth' and parameter=='3'").iloc[0]),
                      ("后剪枝树","tree",tree.query("parameter=='0.925'").iloc[0]),
                      ("岭回归","ridge",reg.query("model=='Ridge'").nlargest(1,"r2").iloc[0]),
                      ("Lasso","lasso",reg.query("model=='Lasso'").nlargest(1,"r2").iloc[0])]:
        regrows.append([name,pack(baseline.loc[b],["course_"+c for c in mets]),pack(r,mets),r.r2-baseline.loc[b,"course_r2"],r.r2-ref.r2,r.r2])
    joint=pd.read_csv(tables/"tree_joint_folds.csv",keep_default_na=False)
    joint=joint.groupby(["axis","value","leaf"],as_index=False)[["r2","mae","mse"]].mean()
    for axis,label in [("depth","预剪枝树（联合）"),("path","后剪枝树（联合）")]:
        g=joint.loc[joint.axis==axis]
        row=g.loc[g.r2.idxmax()].copy()
        row["rmse"]=np.sqrt(row.mse)
        base_tree=baseline.loc["tree"]
        regrows.append([label,pack(base_tree,["course_"+c for c in mets]),pack(row,mets),
                        row.r2-base_tree.course_r2,row.r2-ref.r2,row.r2])
    regrows.append(["训练均值",pack(ref,mets),pack(ref,mets),0,0,ref.r2])
    result["raw_main"]=pd.DataFrame(regrows,columns=["模型","基线（固定超参）","我的最优（扫描后）","ΔR² 对固定基线","ΔR² 对实测均值","ΔR² 对零线"])
    result["raw_threshold"]=read("imputed_thresholds")
    result["matched_fixed"]=base[["kernel",*cols]]
    capacity=read("capacity_dense")
    result["dense_capacity"]=capacity.loc[capacity.groupby("mode").r2.idxmax()]
    peak = read("final_rbf_ablation").groupby("variant",sort=False)[["accuracy","precision","recall","f1","auc"]].mean()
    peak["准确率变化（百分点）"] = 100*(peak.accuracy - peak.loc["完整峰值配置","accuracy"])
    result["peak_components"] = peak.rename_axis("配置").reset_index()
    ablation = read("feature_ablation")
    labels = {"rbf":"默认阈值 RBF","linear":"线性 SVM","ridge":"直接岭回归","lasso":"Lasso","ordinal":"累积分级岭回归"}
    rows = []
    for model,label in labels.items():
        metric = "accuracy" if model in ("rbf","linear") else "r2"
        pair = ablation[ablation.model==model].set_index("features")[metric]
        rows.append([label,metric,pair["all"],pair["drop_ca_thal"],pair["drop_ca_thal"]-pair["all"]])
    result["final_drop"] = pd.DataFrame(rows,columns=["冻结模型","指标","全部特征","移除 ca、thal","差值"])
    return result

