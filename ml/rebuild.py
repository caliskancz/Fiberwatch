"""Rebuild the documented fixed configuration; optional search selects via CV only."""
import argparse, json
from pathlib import Path
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from config.features import ML_FEATURES

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--search', action='store_true'); args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]; df=pd.read_csv(root/'data/gpon_dataset_v3.csv')
    x, xt, y, yt=train_test_split(df[ML_FEATURES],df.label,test_size=.2,stratify=df.label,random_state=42)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    model=RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_split=5,min_samples_leaf=2,random_state=42,n_jobs=2)
    if args.search:
        search=GridSearchCV(model,{'n_estimators':[100,200],'max_depth':[None,10,20],'min_samples_split':[2,5],'min_samples_leaf':[1,2]},cv=cv,scoring='f1_weighted',n_jobs=2)
        search.fit(x,y); model=search.best_estimator_; scores= [search.cv_results_[f'split{i}_test_score'][search.best_index_] for i in range(5)]
    else:
        scores=cross_val_score(model,x,y,cv=cv,scoring='f1_weighted'); model.fit(x,y)
    import numpy as np
    pred=model.predict(xt); meta={'name':'Random Forest (CV search)' if args.search else 'Random Forest (documented configuration)','version':'prototype-v2','accuracy':accuracy_score(yt,pred),'precision':precision_score(yt,pred,average='weighted',zero_division=0),'recall':recall_score(yt,pred,average='weighted',zero_division=0),'f1':f1_score(yt,pred,average='weighted'),'macro_f1':f1_score(yt,pred,average='macro'),'cv_f1':float(np.mean(scores)),'cv_std':float(np.std(scores)),'parameters':{k:model.get_params()[k] for k in ['n_estimators','max_depth','min_samples_split','min_samples_leaf','random_state']},'feature_importance':dict(zip(ML_FEATURES,map(float,model.feature_importances_))),'confusion_matrix':confusion_matrix(yt,pred).tolist()}
    for name in ['production_model','optimized_random_forest']:joblib.dump(model,root/'models'/f'{name}.joblib')
    (root/'models/metrics.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
