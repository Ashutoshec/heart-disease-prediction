"""Retrospective research benchmark; not a clinical risk calculator."""
import argparse, hashlib, io, json, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import StackingClassifier
import joblib
ROOT=Path(__file__).resolve().parent
URL='https://archive.ics.uci.edu/static/public/45/heart+disease.zip'
COLS='age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target'.split()
NUM='age trestbps chol thalach oldpeak'.split()
CAT='sex cp fbs restecg exang slope'.split()
FEATURES=NUM+CAT
CENTRES={'cleveland':303,'hungarian':294,'switzerland':123,'va':200}
FILES={'cleveland':'processed.cleveland.data','hungarian':'processed.hungarian.data','switzerland':'processed.switzerland.data','va':'processed.va.data'}
def load_uci(path):
    raw=Path(path).read_bytes() if path else urllib.request.urlopen(URL,timeout=60).read()
    frames=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for site,name in FILES.items():
            matches=[n for n in z.namelist() if n.split('/')[-1]==name]
            if len(matches)!=1: raise ValueError(f'Missing or ambiguous {name}')
            d=pd.read_csv(z.open(matches[0]),header=None,na_values='?')
            if d.shape!=(CENTRES[site],14): raise ValueError(f'Unexpected shape {site}: {d.shape}')
            d.columns=COLS; d['site']=site; frames.append(d)
    d=pd.concat(frames,ignore_index=True)
    if not d.target.isin(range(5)).all(): raise ValueError('Unexpected target codes')
    d.target=(d.target>0).astype(int)
    for c in ['chol','trestbps','thalach']: d.loc[d[c]<=0,c]=np.nan
    return d,hashlib.sha256(raw).hexdigest()
def pipeline(model):
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),NUM),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),CAT)])
    return make_pipeline(pre,model)
def candidates():
    return {'dummy':(DummyClassifier(strategy='prior'),{}),'logistic':(LogisticRegression(max_iter=2000),{'logisticregression__C':[.1,1,10]}),'forest':(RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=1),{'randomforestclassifier__max_depth':[4,8,None]}),'knn':(KNeighborsClassifier(),{'kneighborsclassifier__n_neighbors':[5,11,21]}),'tree':(DecisionTreeClassifier(random_state=42),{'decisiontreeclassifier__max_depth':[2,4,6]}),'svm':(SVC(probability=True,random_state=42),{'svc__C':[.1,1,10]}),'boosting':(GradientBoostingClassifier(random_state=42),{'gradientboostingclassifier__max_depth':[1,2,3]})}
def scores(y,p):
    q=np.asarray(p)>=.5
    return dict(accuracy=accuracy_score(y,q),precision=precision_score(y,q,zero_division=0),recall=recall_score(y,q,zero_division=0),f1=f1_score(y,q,zero_division=0),auc=roc_auc_score(y,p) if len(set(y))==2 else None,brier=brier_score_loss(y,p))
def auc_ci(y,p):
    rng=np.random.default_rng(42); y=np.asarray(y); p=np.asarray(p); vals=[]
    for _ in range(500):
        i=rng.integers(0,len(y),len(y))
        if len(set(y[i]))==2: vals.append(roc_auc_score(y[i],p[i]))
    return np.quantile(vals,[.025,.975]).tolist() if vals else None
def run(mode,archive=None):
    out=ROOT/'reports'/mode; out.mkdir(parents=True,exist_ok=True)
    if mode=='legacy':
        d=pd.read_csv(ROOT/'data/legacy.csv').drop_duplicates(); d['site']='legacy'; tr,te=train_test_split(d,test_size=.2,stratify=d.target,random_state=42); groups={'legacy_holdout':te}; digest=hashlib.sha256((ROOT/'data/legacy.csv').read_bytes()).hexdigest()
    else:
        d,digest=load_uci(archive); tr=d[d.site=='cleveland']; groups={s:d[d.site==s] for s in CENTRES if s!='cleveland'}
    # Remove exact predictor duplicates from development; exclude matching external predictors conservatively.
    tr=tr.drop_duplicates(subset=FEATURES); keys=set(pd.util.hash_pandas_object(tr[FEATURES],index=False)); groups={s:g.loc[~pd.util.hash_pandas_object(g[FEATURES],index=False).isin(keys)].drop_duplicates(subset=FEATURES) for s,g in groups.items()}
    X,y=tr[FEATURES],tr.target; cv=StratifiedKFold(5,shuffle=True,random_state=42); rows=[]; fitted={}
    models=candidates()
    models.update({"xgboost":(XGBClassifier(n_estimators=100,n_jobs=1,random_state=42),{"xgbclassifier__max_depth":[2,3]}),"lightgbm":(LGBMClassifier(n_estimators=100,n_jobs=1,verbosity=-1,random_state=42),{"lgbmclassifier__num_leaves":[7,15]}),"stacking":(StackingClassifier(estimators=[("lr",pipeline(LogisticRegression(max_iter=2000))), ("rf",pipeline(RandomForestClassifier(n_estimators=80,max_depth=4,random_state=42,n_jobs=1)))],final_estimator=LogisticRegression(),cv=5),{})})
    for name,(model,grid) in models.items():
        search=GridSearchCV(model if name=="stacking" else pipeline(model),grid,scoring='roc_auc',cv=cv,n_jobs=1); search.fit(X,y); rows.append({'model':name,'cv_auc':search.best_score_,'parameters':str(search.best_params_)}); fitted[name]=search.best_estimator_
    table=pd.DataFrame(rows).sort_values('cv_auc',ascending=False); table.to_csv(out/'comparison.csv',index=False); name=table.iloc[0].model; base=fitted[name]; cal=CalibratedClassifierCV(base,method='sigmoid',cv=cv).fit(X,y)
    joblib.dump(cal,out/'model.joblib')
    result={'mode':mode,'sha256':digest,'training_n':len(tr),'selected':name,'evaluation':{}}
    for site,g in groups.items():
        x,t=g[FEATURES],g.target; p=cal.predict_proba(x)[:,1]; u=base.predict_proba(x)[:,1]; r={'n':len(g),'calibrated':scores(t,p),'uncalibrated':scores(t,u),'auc_ci':auc_ci(t,p),'subgroups':{}}
        for sex,h in g.groupby('sex'):
            if len(h)>=10: r['subgroups'][str(sex)]={'n':len(h),**scores(h.target,cal.predict_proba(h[FEATURES])[:,1])}
        result['evaluation'][site]=r
        if t.nunique()==2:
            for label,display in [('roc',RocCurveDisplay),('pr',PrecisionRecallDisplay)]:
                display.from_predictions(t,p); plt.tight_layout(); plt.savefig(out/f'{site}_{label}.png'); plt.close()
        ConfusionMatrixDisplay.from_predictions(t,p>=.5); plt.tight_layout(); plt.savefig(out/f'{site}_confusion.png'); plt.close()
        for values,label in [(p,'Calibrated'),(u,'Uncalibrated')]:
            obs,pred=calibration_curve(t,values,n_bins=5,strategy='quantile'); plt.plot(pred,obs,'o-',label=label)
        plt.plot([0,1],[0,1],'--'); plt.legend(); plt.xlabel('Predicted label probability'); plt.ylabel('Observed label frequency'); plt.tight_layout(); plt.savefig(out/f'{site}_calibration.png'); plt.close()
        if t.nunique()==2:
            imp=permutation_importance(cal,x,t,scoring='roc_auc',n_repeats=10,random_state=42); pd.Series(imp.importances_mean,index=FEATURES).sort_values().plot.barh(); plt.xlabel('ROC-AUC decrease'); plt.tight_layout(); plt.savefig(out/f'{site}_importance.png'); plt.close()
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return result
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['legacy','uci'],default='uci'); p.add_argument('--archive',default=str(ROOT/'data/uci.zip')); a=p.parse_args(); run(a.mode,a.archive)
