"""Rebuild the browser model bundle from synthetic or approved aggregate data."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,roc_auc_score,confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
cols=[f'{y}_{s}' for y in range(2019,2025) for s in ('Complaints','Losses')]
rng=np.random.default_rng(42)
if len(sys.argv)>1:
    df=pd.read_csv(sys.argv[1])[cols].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.values).all() or (df.values<0).any():raise ValueError('Use complete nonnegative numeric annual values')
    if df.duplicated().any(): raise ValueError('Review duplicate rows before training')
    if not (df.values[:,::2]%1==0).all():raise ValueError('Use whole complaint counts')
    source='Imported aggregates'
else:
    n=117
    size=rng.uniform(5,12,n)
    cost=rng.normal(7.8,.75,n)
    data=[]
    for y in range(6):
        count=np.exp(size+.09*y+rng.normal(0,.25,n)).round()
        loss=(count*np.exp(cost+.08*y+rng.normal(0,.45,n))).round()
        data.extend([count,loss])
    df=pd.DataFrame(np.array(data).T,columns=cols)
    source='Synthetic demonstration'
X=np.log1p(df.values[:,:10])
target=df.values[:,-1]
tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=42)
cuts=np.quantile(target[tr],[.25,.5,.75])
y=np.searchsorted(cuts,target,side='left')
if min(np.bincount(y[tr],minlength=4))<5 or len(set(y[te]))<4:raise ValueError('Need all classes represented in test and at least five each in training')
models={'Decision Tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=3,random_state=42),
'Random Forest':RandomForestClassifier(n_estimators=45,max_depth=6,min_samples_leaf=2,random_state=42),
'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)),
'Linear SVM':make_pipeline(StandardScaler(),LinearSVC(dual=False,random_state=42)),
'XGBoost':XGBClassifier(n_estimators=20,max_depth=3,learning_rate=.14,n_jobs=1,random_state=42)}
def tree(t):
    t=t.tree_
    return [[int(t.feature[i]),t.threshold[i],int(l),int(t.children_right[i])] if l!=-1 else [t.value[i,0].tolist()] for i,l in enumerate(t.children_left)]
out=dict(source=source,cuts=cuts.tolist(),n=len(df),test=len(te),models={},examples=df.values[te,:10].tolist(),labels=y[te].tolist())
for name,m in models.items():
    m.fit(X[tr],y[tr])
    pred=m.predict(X[te])
    p,r,f,_=precision_recall_fscore_support(y[te],pred,average='macro',zero_division=0)
    s=m.predict_proba(X[te]) if hasattr(m,'predict_proba') else m.decision_function(X[te])
    auc=np.mean([roc_auc_score(y[te]==i,s[:,i]) for i in range(4)])
    cv=cross_val_score(m,X[tr],y[tr],cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='accuracy')
    metrics=[accuracy_score(y[te],pred),p,r,f,auc,cv.mean()]
    row=dict(metrics=metrics,cm=confusion_matrix(y[te],pred).tolist(),pred=pred.tolist())
    if name=='XGBoost':row['boost']=[json.loads(t) for t in m.get_booster().get_dump(dump_format='json')]
    elif name=='Decision Tree':row['trees']=[tree(m)]
    elif name=='Random Forest':
        row['trees']=[tree(t) for t in m.estimators_]
        out['importance']=m.feature_importances_.tolist()
    else:row.update(mean=m[0].mean_.tolist(),sd=m[0].scale_.tolist(),coef=m[1].coef_.tolist(),bias=m[1].intercept_.tolist())
    out['models'][name]=row
    print(name,np.round(metrics,3),row['cm'])
Path('model.js').write_text('const DATA='+json.dumps(out,separators=(',',':'),allow_nan=False)+';')
