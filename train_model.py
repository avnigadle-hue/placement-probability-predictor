from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
ROOT = Path(__file__).resolve().parent

def main():
    for folder in ('data','models','reports'):
        (ROOT/folder).mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    n = 5000
    df = pd.DataFrame({'cgpa':rng.uniform(4,10,n).round(2),'attendance':rng.integers(40,101,n),'backlogs':rng.integers(0,6,n),'internships':rng.integers(0,4,n),'coding_score':rng.integers(0,101,n)})
    score = .8*(df.cgpa-7)+.03*(df.attendance-70)-.6*df.backlogs+.7*df.internships+.04*(df.coding_score-50)
    df['placed'] = rng.binomial(1,1/(1+np.exp(-score)))
    df.to_csv(ROOT/'data/students.csv',index=False)
    df = df.drop_duplicates().dropna()
    print(df.describe(), '\nMissing values:',df.isna().sum(), '\nClass counts:',df.placed.value_counts())
    df.describe().to_csv(ROOT/'reports/summary.csv')
    X,y = df.drop(columns='placed'),df.placed
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    candidates = {'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), 'Random Forest':RandomForestClassifier(n_estimators=100,min_samples_leaf=5,random_state=42,n_jobs=-1)}
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    scores = {name:cross_val_score(model,X_train,y_train,cv=cv,scoring='roc_auc').mean() for name,model in candidates.items()}
    best = max(scores,key=scores.get)
    rows=[]
    fig,ax=plt.subplots()
    for name,model in candidates.items():
        model.fit(X_train,y_train)
        pred=model.predict(X_test); prob=model.predict_proba(X_test)[:,1]
        rows.append(dict(model=name,cv_roc_auc=scores[name],accuracy=accuracy_score(y_test,pred),precision=precision_score(y_test,pred,zero_division=0),recall=recall_score(y_test,pred,zero_division=0),f1=f1_score(y_test,pred,zero_division=0),roc_auc=roc_auc_score(y_test,prob)))
        RocCurveDisplay.from_predictions(y_test,prob,name=name,ax=ax)
        disp=ConfusionMatrixDisplay.from_predictions(y_test,pred)
        disp.figure_.savefig(ROOT/'reports'/f'{name}_confusion.png',bbox_inches='tight'); plt.close(disp.figure_)
    fig.savefig(ROOT/'reports/roc.png',bbox_inches='tight'); plt.close(fig)
    metrics=pd.DataFrame(rows); metrics.to_csv(ROOT/'reports/metrics.csv',index=False); print(metrics.to_string(index=False))
    joblib.dump(candidates[best],ROOT/'models/placement.joblib'); print('Selected by training cross-validation:',best)
if __name__=='__main__': main()
