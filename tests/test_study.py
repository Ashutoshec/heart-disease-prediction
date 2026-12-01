import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from study import *
import pytest

def test_scores():
    assert scores([0,1],[0,1])['brier']==0

def test_one_class():
    assert scores([1,1],[.8,.9])['auc'] is None

def test_pipeline():
    d=pd.DataFrame([{**{c:float(i+1) for c in FEATURES},'target':i%2} for i in range(20)]); m=pipeline(LogisticRegression()).fit(d[FEATURES],d.target); x=d[FEATURES].iloc[:2].copy(); x.loc[x.index[0],'chol']=np.nan; x.loc[x.index[1],'cp']=99; assert m.predict_proba(x).shape==(2,2)

def test_archive_invalid(tmp_path):
    p=tmp_path/'bad.zip'
    with zipfile.ZipFile(p,'w') as z: z.writestr('other','x')
    with pytest.raises(ValueError): load_uci(p)

def test_archive_parser(tmp_path):
    p=tmp_path/'fixture.zip'
    with zipfile.ZipFile(p,'w') as z:
        for site,name in FILES.items(): z.writestr(name,'63,1,1,145,0,1,0,150,0,2.3,1,?,3,2\n'*CENTRES[site])
    d,h=load_uci(p); assert len(d)==920 and d.target.eq(1).all() and d.chol.isna().all() and len(h)==64
