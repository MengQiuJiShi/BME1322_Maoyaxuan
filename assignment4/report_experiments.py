"""Matched classification grids and imputation-only regression for the course report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

MODES = ["course", "raw", "robust"]
C_GRID = [.001,.003,.008,.01,.025,.03,.05,.1,.2,.32,.5,1,2,3,5,10,20,40,70,100]
G_GRID = ["scale",1e-6,3e-6,1e-5,1e-4,.001,.002,.003,.005,.007,.01,.015,.02,.03,.05,.075,.1,.2,1,10]
# Large C on raw-unit linear inputs makes the unscaled dual ill-conditioned.
LINEAR_C = sorted(set(C_GRID[:12]).union(np.geomspace(.001, 1, 60)))


def encode(x, mode):
    median = SimpleImputer(strategy="median")
    if mode == "raw":
        return median
    if mode == "course":
        return make_pipeline(median, StandardScaler())
    cat = [c for c in ["cp","restecg","slope","thal"] if c in x]
    other = [c for c in ["sex","fbs","exang","ca"] if c in x]
    return ColumnTransformer([
        ("continuous", make_pipeline(median, RobustScaler()), ["age","trestbps","chol","thalach","oldpeak"]),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
        ("other", SimpleImputer(strategy="most_frequent"), other)])


def auc(y, score):
    n = y.sum()
    return (rankdata(score)[y == 1].sum() - n*(n+1)/2)/(n*(len(y)-n))


def scores(y, score, pred):
    tp, fp = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum()
    fn, tn = ((pred == 0) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
    return dict(accuracy=(tp+tn)/len(y), precision=tp/max(1,tp+fp), recall=tp/(tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn), auc=auc(y,score))


def scan_svm(x, y, splits, mode, settings):
    rows, predictions = [], []
    for i,(train,test) in enumerate(splits,1):
        prep = encode(x,mode).fit(x.iloc[train])
        a,b = prep.transform(x.iloc[train]),prep.transform(x.iloc[test])
        stacked = np.vstack([a,b])
        distance = euclidean_distances(stacked,a,squared=True)
        for kernel,gamma,cs in settings:
            if kernel == "linear":
                gram = stacked @ a.T
            else:
                g = 1/(a.shape[1]*a.var()) if gamma == "scale" else float(gamma)
                gram = np.exp(-g*distance)
            for c in cs:
                clf = SVC(C=c,kernel="precomputed").fit(gram[:len(a)],y[train])
                score = clf.decision_function(gram)
                pred = clf.predict(gram[len(a):])
                info = dict(mode=mode,kernel=kernel,C=c,gamma=str(gamma),fold=i)
                rows.append(dict(**info,train_auc=auc(y[train],score[:len(a)]),
                                 **scores(y[test],score[len(a):],pred)))
                if len(cs) == 1:
                    predictions.extend(dict(**info,row_id=j,score=s,pred=p,y=t)
                                       for j,s,p,t in zip(test,score[len(a):],pred,y[test]))
    keys = ["mode","kernel","C","gamma"]
    return pd.DataFrame(rows).drop(columns="fold").groupby(keys,as_index=False,sort=False).mean(), predictions


@threadpool_limits.wrap(limits=1)
def run(root, out):
    tables, figures = out/"tables", out/"figures"
    for d in [tables,figures]:
        d.mkdir(parents=True,exist_ok=True)
    source=root/"assignment4-data"
    df=pd.read_csv(source/"heart_cleveland.csv")
    x,y=df.drop(columns="num"),df.num.to_numpy()
    binary=(y>0).astype(int)
    splits=[(np.setdiff1d(np.arange(len(y)),fold),np.array(fold))
            for fold in json.loads((source/"splits.json").read_text())["cleveland"]["folds"]]
    grid=[("linear","scale",LINEAR_C)]+[("rbf",g,C_GRID) for g in G_GRID]
    scan=pd.concat([scan_svm(x,binary,splits,m,grid)[0] for m in MODES],ignore_index=True)
    scan.to_csv(tables/"matched_svm.csv",index=False)
    best=scan.sort_values(["auc","accuracy"],ascending=False,kind="stable").groupby(["mode","kernel"]).head(1)
    ablation=[]
    preds=[]
    for row in best.itertuples():
        setting=[(row.kernel,row.gamma,[row.C])]
        _,p=scan_svm(x,binary,splits,row.mode,setting)
        preds.extend(p)
        if row.mode in ("course","robust"):
            reduced,_=scan_svm(x.drop(columns=["ca","thal"]),binary,splits,row.mode,setting)
            ablation.append(dict(mode=row.mode,kernel=row.kernel,C=row.C,gamma=row.gamma,
                                 full=row.auc,reduced=reduced.auc.iloc[0],delta=reduced.auc.iloc[0]-row.auc))
    pd.DataFrame(ablation).to_csv(tables/"matched_drop.csv",index=False)
    pd.DataFrame(preds).to_csv(tables/"matched_predictions.csv",index=False)
    fig, axes=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    for ax,m in zip(axes,MODES):
        block=scan.query("mode==@m and kernel=='rbf'").pivot(index="C",columns="gamma",values="auc").loc[C_GRID,[str(g) for g in G_GRID]]
        im=ax.imshow(block,origin="lower",vmin=.45,vmax=.95,aspect="auto")
        ax.set(title=m,xlabel="gamma",ylabel="C")
        ax.set_xticks(range(0,20,2),block.columns[::2],rotation=60)
        ax.set_yticks(range(0,20,2),block.index[::2])
    fig.colorbar(im,ax=axes,label="Mean validation AUC")
    fig.savefig(figures/"matched_rbf.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(layout="constrained")
    for m,group in scan.query("kernel=='linear'").groupby("mode"):
        ax.semilogx(group.C,group.auc,"o-",label=m)
    ax.set(xlabel="C",ylabel="Mean validation AUC"); ax.legend()
    fig.savefig(figures/"matched_linear.png",dpi=160); plt.close(fig)
    regression_grid(root, tables, x, y, binary, splits)


def regression_grid(root, tables, x, y, binary, splits):
    rows,coefs,regpred=[],[],[]
    for name,folder in [("Ridge","Ridge_Regression"),("Lasso","Lasso_Regression")]:
        alphas=pd.read_csv(root/"Regression_Model"/folder/"Results/sweep.csv").alpha
        if name == "Lasso":
            alphas = [*alphas, 10, 30, 100]
        positive = [v for v in alphas if v > 0]
        alphas = sorted(set(alphas).union(np.geomspace(min(positive), max(positive), 60)))
        for a in alphas:
            for i,(train,test) in enumerate(splits,1):
                prep=encode(x,"raw").fit(x.iloc[train])
                est=LinearRegression() if a==0 else (Ridge(alpha=a) if name=="Ridge" else Lasso(alpha=a,max_iter=250000,tol=1e-7))
                est.fit(prep.transform(x.iloc[train]),y[train])
                p=est.predict(prep.transform(x.iloc[test]))
                e=p-y[test]
                rows.append(dict(model=name,alpha=a,fold=i,r2=1-np.mean(e**2)/y[test].var(),mae=np.abs(e).mean(),mse=np.mean(e**2)))
                coefs.extend(dict(model=name,alpha=a,fold=i,feature=c,coef=v) for c,v in zip(x,est.coef_))
                if name=="Ridge":
                    regpred.extend(dict(alpha=a,fold=i,row_id=j,y=t,score=s) for j,t,s in zip(test,binary[test],p))
    reg=pd.DataFrame(rows).groupby(["model","alpha"],as_index=False)[["r2","mae","mse"]].mean()
    reg["rmse"]=np.sqrt(reg.pop("mse"))
    reg.to_csv(tables/"imputed_regression.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for ax,(name,group) in zip(axes,reg.groupby("model")):
        ax.plot(group.alpha,group.r2,"o-",ms=3)
        ax.set_xscale("symlog",linthresh=.0001)
        ax.set(title=name,xlabel="alpha",ylabel="Five-fold R²")
    fig.savefig(tables.parent/"figures/imputed_regularization.png",dpi=160)
    plt.close(fig)
    pd.DataFrame(coefs).to_csv(tables/"imputed_coefficients.csv",index=False)
    drop_rows=[]
    for name,group in reg.groupby("model"):
        best=group.loc[group.r2.idxmax()]
        values=[]
        for train,test in splits:
            reduced=x.drop(columns=["ca","thal"])
            est=Ridge(alpha=best.alpha) if name=="Ridge" else Lasso(alpha=best.alpha,max_iter=250000,tol=1e-7)
            pipe=make_pipeline(encode(reduced,"raw"),est).fit(reduced.iloc[train],y[train])
            values.append(pipe.score(reduced.iloc[test],y[test]))
        drop_rows.append(dict(model=name,alpha=best.alpha,full=best.r2,reduced=np.mean(values),delta=np.mean(values)-best.r2))
    pd.DataFrame(drop_rows).to_csv(tables/"imputed_drop.csv",index=False)
    best_a=reg.query("model=='Ridge'").nlargest(1,"r2").alpha.iloc[0]
    p=pd.DataFrame(regpred).query("alpha==@best_a")
    thresholds=[]
    for t in [.3,.5,.7,1.]:
        thresholds.append(dict(threshold=t,**pd.DataFrame([scores(g.y.to_numpy(),g.score.to_numpy(),g.score.to_numpy()>=t)
                                              for _,g in p.groupby("fold")]).mean().to_dict()))
    pd.DataFrame(thresholds).to_csv(tables/"imputed_thresholds.csv",index=False)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    run(root,root)



