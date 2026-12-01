from study import *
import shap

def main():
    d,_=load_uci(ROOT/'data/uci.zip'); x=d[d.site=='cleveland'][FEATURES].copy(); x=x.fillna(x.median()); m=joblib.load(ROOT/'reports/uci/model.joblib')
    def predict(a): return m.predict_proba(pd.DataFrame(a,columns=FEATURES))[:,1]
    e=shap.Explainer(predict,x.sample(30,random_state=42),algorithm='permutation',seed=42)
    values=e(x.sample(40,random_state=43),max_evals=67,silent=True)
    shap.plots.bar(values,show=False); plt.tight_layout(); plt.savefig(ROOT/'reports/uci/shap.png',dpi=150); plt.close()
if __name__=='__main__': main()
