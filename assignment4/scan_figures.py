"""Reproduce supplemental tree/capacity scans and audit each plotted grid."""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from report_experiments import C_GRID, G_GRID, MODES


@threadpool_limits.wrap(limits=1)
def extra(root, out):
    spec = importlib.util.spec_from_file_location("study", root/"Ablation_Study/ablations.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    from final_model_checks import compute
    compute(root, out/"tables", study)
    src = root/"assignment4-data"
    raw = pd.read_csv(src/"heart_cleveland.csv")
    x,y = raw.drop(columns="num"),raw.num.to_numpy()
    splits = [(np.setdiff1d(np.arange(len(y)),f),np.array(f)) for f in
              json.loads((src/"splits.json").read_text())["cleveland"]["folds"]]
    tree_rows=[]
    paths=[0,.1,.2,.3,.4,.5,.55,.6,.65,.7,.75,.8,.825,.85,.875,.9,.925,.95,.975,.99,1]
    for fold,(tr,te) in enumerate(splits,1):
        pre=SimpleImputer(strategy="median").fit(x.iloc[tr])
        a,b=pre.transform(x.iloc[tr]),pre.transform(x.iloc[te])
        for leaf in [1,2,4,8,16]:
            tree=DecisionTreeRegressor(min_samples_leaf=leaf,random_state=42)
            alphas=tree.cost_complexity_pruning_path(a,y[tr]).ccp_alphas
            for axis,values in [("depth",list(range(1,14))+["None"]),("path",paths)]:
                for v in values:
                    depth=None if axis=="path" or v=="None" else v
                    alpha=alphas[round(v*(len(alphas)-1))] if axis=="path" else 0.
                    tree.set_params(max_depth=depth,ccp_alpha=alpha).fit(a,y[tr])
                    e=y[te]-tree.predict(b)
                    tree_rows.append(dict(axis=axis,value=v,leaf=leaf,fold=fold,alpha=alpha,
                                          depth=tree.get_depth(),leaves=tree.get_n_leaves(),
                                          r2=tree.score(b,y[te]),mae=np.mean(abs(e)),mse=np.mean(e**2)))
    pd.DataFrame(tree_rows).to_csv(out/"tables/tree_joint_folds.csv",index=False)
    rows=[]
    old=pd.read_csv(root/"tables/ridge_capacity.csv")
    alphas=sorted(set(old.alpha).union(np.geomspace(.1,1600,60)))
    for mode in ["linear","quadratic"]:
        folds=study.folds_with(x,y,splits,lambda:study.representation(
            x,"robust",quadratic=mode=="quadratic",count_imputation="median"))
        for alpha in alphas:
            def predict(a,b,c):
                return np.clip(Ridge(alpha=alpha).fit(a,b).predict(c),0,4)
            metrics,_=study.regress(folds,predict)
            rows.append(dict(mode=mode,alpha=alpha,**metrics))
    pd.DataFrame(rows).to_csv(out/"tables/capacity_dense.csv",index=False)


def draw(root):
    tables,figures=root/"tables",root/"figures"
    manifest=[]
    def save(fig, name, source, configs):
        if configs.duplicated().any() or len(configs)<50:
            raise ValueError(f"Insufficient distinct configurations: {name}")
        fig.savefig(figures/(name+".png"),dpi=155,bbox_inches="tight")
        plt.close(fig)
        manifest.append(dict(figure=name+".png",source=source,configurations=len(configs),
                             folds=5,fits=len(configs)*5))
    scan=pd.read_csv(tables/"matched_svm.csv")
    for m in MODES:
        group=scan[(scan["mode"]==m)&(scan.kernel=="rbf")]
        mat=group.pivot(index="C",columns="gamma",values="auc").loc[C_GRID,[str(g) for g in G_GRID]]
        fig,ax=plt.subplots(figsize=(6.6,4.3),layout="constrained")
        im=ax.imshow(mat,origin="lower",vmin=.45,vmax=.95,aspect="auto")
        ax.set(xticks=range(0,20,2),xticklabels=mat.columns[::2],yticks=range(0,20,2),
               yticklabels=mat.index[::2],xlabel="gamma",ylabel="C",title="RBF SVM | "+m)
        ax.tick_params(axis="x",labelrotation=50)
        best=group.sort_values(["auc","accuracy"],ascending=False).iloc[0]
        ax.plot(mat.columns.get_loc(best.gamma),mat.index.get_loc(best.C),"s",mfc="none",mec="white",ms=9)
        fig.colorbar(im,ax=ax,label="Mean validation AUC")
        save(fig,"scan_rbf_"+m,"matched_svm.csv",group[["C","gamma"]])
        group=scan[(scan["mode"]==m)&(scan.kernel=="linear")].sort_values("C")
        fig,ax=plt.subplots(figsize=(6,3.4),layout="constrained")
        for key,label in [("train_auc","Training"),("auc","Validation")]:
            ax.semilogx(group.C,group[key],label=label,marker=".",ms=3)
        ax.set(title="Linear SVM | "+m,xlabel="C",ylabel="Mean AUC"); ax.legend()
        save(fig,"scan_linear_"+m,"matched_svm.csv",group[["C"]])
    reg=pd.read_csv(tables/"imputed_regression.csv")
    for name,g in reg.groupby("model"):
        fig,ax=plt.subplots(figsize=(6,3.3),layout="constrained")
        ax.plot(g.alpha,g.r2,".-",ms=3)
        ax.set_xscale("symlog",linthresh=.0001)
        ax.set(title=name+" | median imputation",xlabel="alpha",ylabel="Mean validation R²")
        save(fig,"scan_"+name.lower(),"imputed_regression.csv",g[["alpha"]])
    tree=pd.read_csv(tables/"tree_joint_folds.csv",keep_default_na=False)
    for axis,g in tree.groupby("axis"):
        g=g.groupby(["value","leaf"],as_index=False).r2.mean()
        fig,ax=plt.subplots(figsize=(6.6,3.5),layout="constrained")
        for leaf,sl in g.groupby("leaf"):
            xx=[14 if i=="None" else float(i) for i in sl.value]
            order=np.argsort(xx)
            ax.plot(np.array(xx)[order],sl.r2.to_numpy()[order],".-",ms=3,label=f"leaf ≥ {leaf}")
        if axis=="depth":
            ax.set_xticks([1,3,5,7,9,11,13,14],["1","3","5","7","9","11","13","None"])
        ax.set(xlabel=axis,ylabel="Mean validation R²"); ax.legend(fontsize=8,ncol=2)
        save(fig,"scan_tree_"+axis,"tree_joint_folds.csv",g[["value","leaf"]])
    g=pd.read_csv(tables/"capacity_dense.csv")
    fig,ax=plt.subplots(figsize=(6.2,3.4),layout="constrained")
    for mode,sl in g.groupby("mode"):
        ax.semilogx(sl.alpha,sl.r2,".-",ms=3,label=mode)
    ax.set(xlabel="Ridge alpha",ylabel="Mean validation R²"); ax.legend()
    save(fig,"scan_capacity","capacity_dense.csv",g[["mode","alpha"]])
    g=pd.read_csv(tables/"svm_scaling.csv")
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.5),layout="constrained")
    for (kernel,block),ax in zip(g.groupby("kernel"),axes):
        for scale,sl in block.groupby("scale"):
            ax.semilogx(sl.C,sl.auc,".-",label=scale)
        ax.set(xlabel="C",ylabel="Mean validation AUC",title=kernel); ax.legend(fontsize=8)
    save(fig,"scan_scaling","svm_scaling.csv",g[["kernel","scale","C"]])
    from final_model_checks import plots
    manifest.extend(plots(tables, figures))
    pd.DataFrame(manifest).to_csv(tables/"scan_figure_index.csv",index=False)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    extra(root,root)
    draw(root)

