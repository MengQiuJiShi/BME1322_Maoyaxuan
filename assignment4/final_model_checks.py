"""Matched ablations and scan plots for the frozen models in chapter 8."""
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


@threadpool_limits.wrap(limits=1)
def compute(root, tables, study):
    from report_experiments import scores
    from preprocessing_search import transform
    from structured_targets import ALPHAS, predict
    from weighted_preprocessing import CS_RBF, GAMMAS

    raw = pd.read_csv(root / "assignment4-data/heart_cleveland.csv")
    x, binary, splits = study.load()
    model_dir = root / "Classification_SVM/Weighted_Preprocessing"
    winner = pd.read_csv(model_dir / "winners.csv", index_col=0).loc["tuned"]
    variants = [
        ("完整峰值配置", x, 1.5, 1.5, 1.07, 0.1),
        ("阈值恢复为 0", x, 1.5, 1.5, 1.07, 0),
        ("正类权重恢复为 1", x, 1.5, 1.5, 1, 0.1),
        ("独热列倍率恢复为 1", x, 1, 1.5, 1.07, 0.1),
        ("ca 倍率恢复为 1", x, 1.5, 1, 1.07, 0.1),
        ("删除 ca 和 thal", x.drop(columns=["ca", "thal"]), 1.5, 1.5, 1.07, 0.1),
    ]
    results = []
    for label, frame, category, count, weight, threshold in variants:
        folds = study.folds_with(frame, binary, splits, lambda: study.representation(
            frame, "robust", category, count))
        for fold, (a,b,c,d,_) in enumerate(folds,1):
            model = SVC(C=winner.C, gamma=float(winner.gamma), class_weight={0:1,1:weight})
            score = model.fit(a,b).decision_function(c)
            results.append(dict(variant=label,fold=fold,**scores(d,score,score>threshold)))
    detail = pd.DataFrame(results)
    for label,tag in [("完整峰值配置","tuned"),("阈值恢复为 0","default")]:
        group = detail[detail.variant==label]
        for metric in ["accuracy","auc","recall","f1"]:
            np.testing.assert_allclose(group[metric].mean(),winner[tag+"_"+metric],atol=1e-9)
    detail.to_csv(tables/"final_rbf_ablation.csv",index=False)

    space = pd.read_csv(model_dir/"sweep.csv")
    grid = space[(space.scale=="robust") & (space.kernel=="rbf") &
                 (space.categorical_weight==1.5) & (space.ca_weight==1.5) &
                 space.positive_weight.isin([1,1.07]) & space.C.isin(CS_RBF)].copy()
    grid["gamma"] = grid.gamma.astype(float)
    grid = grid[grid.gamma.isin(GAMMAS)]
    assert len(grid)==162 and not grid.duplicated(["positive_weight","C","gamma"]).any()
    grid.to_csv(tables/"final_rbf_grid.csv",index=False)

    y = raw.num.to_numpy()
    folds = transform(x,y,splits,"onehot_robust")
    results=[]
    for alpha,kind in product(np.unique(np.r_[np.geomspace(.3,80,61), ALPHAS]), ["direct","ordinal"]):
        values=[study.metrics(d,predict(kind,alpha,alpha,a,b,c)) for a,b,c,d,_ in folds]
        results.append(dict(kind=kind,alpha=alpha,**study.summarize(values)))
    pd.DataFrame(results).to_csv(tables/"final_target_grid.csv",index=False)


def plots(tables,figures):
    grid=pd.read_csv(tables/"final_rbf_grid.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained",sharey=True)
    for ax,weight,tag in zip(axes,[1,1.07],["default","tuned"]):
        frame=grid[grid.positive_weight==weight].pivot(index="C",columns="gamma",values=tag+"_accuracy")
        im=ax.imshow(100*frame,origin="lower",aspect="auto",vmin=78,vmax=89,cmap="viridis")
        i,j=np.unravel_index(np.argmax(frame.to_numpy()),frame.shape)
        ax.plot(j,i,"s",mfc="none",mec="white",ms=12)
        ax.set(xticks=range(len(frame.columns)),xticklabels=[f"{g:g}" for g in frame.columns],
               yticks=range(len(frame.index)),yticklabels=[f"{c:g}" for c in frame.index],
               xlabel="gamma",title=f"{tag.title()} threshold | positive weight {weight:g}")
        ax.tick_params(axis="x",rotation=50)
    axes[0].set_ylabel("C")
    fig.colorbar(im,ax=axes,label="Five-fold accuracy (%)")
    fig.savefig(figures/"scan_final_weighted_rbf.png",dpi=160); plt.close(fig)
    targets=pd.read_csv(tables/"final_target_grid.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout="constrained")
    for ax,metric in zip(axes,["r2","mae"]):
        for kind,group in targets.groupby("kind"):
            ax.semilogx(group.alpha,group[metric],label=kind)
        ax.axvline(7,color="gray",ls=":",label="Frozen ordinal alpha")
        ax.set(xlabel="Ridge alpha",ylabel="Five-fold "+("R²" if metric=="r2" else "MAE"))
        ax.legend(fontsize=8)
    fig.savefig(figures/"scan_final_ordinal.png",dpi=160); plt.close(fig)
    return [dict(figure=name,source=file,configurations=n,folds=5,fits=5*n)
            for name,file,n in [("scan_final_weighted_rbf.png","final_rbf_grid.csv",len(grid)),
                                ("scan_final_ordinal.png","final_target_grid.csv",len(targets))]]

