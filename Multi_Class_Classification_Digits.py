"""M.Tech Machine Learning Assignment 2: Multi-Class Classification.
Dataset: UCI Optical Recognition of Handwritten Digits, distributed with scikit-learn.
Instances: 1,797 | Features: 64 | Classes: 10
Author: Arnab Kumar Paul
"""
from pathlib import Path
import json, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, confusion_matrix,
                             classification_report, roc_curve, auc)

RANDOM_STATE=42
TEST_SIZE=0.20
OUT=Path('assignment_outputs')
MODELS=OUT/'model'
PLOTS=OUT/'plots'


def load_data():
    digits=load_digits(as_frame=True)
    X=digits.data.copy()
    X.columns=[f'pixel_{i}' for i in range(X.shape[1])]
    y=digits.target.astype(int).rename('class')
    return X,y,digits.images


def audit_and_plot(X,y,images):
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
    full=pd.concat([X,y],axis=1)
    duplicates=int(full.duplicated().sum())
    full=full.drop_duplicates().reset_index(drop=True)
    X=full.drop(columns='class'); y=full['class']
    audit={'instances_before':1797,'duplicates_removed':duplicates,'instances_after':len(full),
           'features':X.shape[1],'classes':int(y.nunique()),
           'missing_values':int(X.isna().sum().sum()),
           'imbalance_ratio':round(float(y.value_counts().max()/y.value_counts().min()),3)}
    Path(OUT/'data_audit.json').write_text(json.dumps(audit,indent=2))
    dist=y.value_counts().sort_index().rename_axis('class').reset_index(name='count')
    dist['percentage']=(dist['count']/len(y)*100).round(2)
    dist.to_csv(OUT/'class_distribution.csv',index=False)
    plt.figure(figsize=(9,5)); sns.barplot(data=dist,x='class',y='count',color='steelblue')
    plt.title('Handwritten Digit Class Distribution'); plt.tight_layout()
    plt.savefig(PLOTS/'class_distribution.png',dpi=300); plt.close()
    fig,axes=plt.subplots(2,5,figsize=(10,4))
    for d,ax in enumerate(axes.flat):
        idx=np.where(y.to_numpy()==d)[0][0]; ax.imshow(X.iloc[idx].to_numpy().reshape(8,8),cmap='gray')
        ax.set_title(f'Digit {d}'); ax.axis('off')
    plt.tight_layout(); plt.savefig(PLOTS/'sample_digits.png',dpi=300); plt.close()
    return X,y,audit,dist


def pipelines():
    scaled=[('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]
    unscaled=[('imputer',SimpleImputer(strategy='median'))]
    return {
      'Logistic Regression':Pipeline(scaled+[('model',LogisticRegression(max_iter=3000,class_weight='balanced',random_state=RANDOM_STATE))]),
      'Decision Tree':Pipeline(unscaled+[('model',DecisionTreeClassifier(min_samples_leaf=2,class_weight='balanced',random_state=RANDOM_STATE))]),
      'kNN':Pipeline(scaled+[('model',KNeighborsClassifier(n_neighbors=5,weights='distance'))]),
      'Gaussian Naive Bayes':Pipeline(unscaled+[('model',GaussianNB())]),
      'Random Forest (Ensemble)':Pipeline(unscaled+[('model',RandomForestClassifier(n_estimators=400,class_weight='balanced',n_jobs=-1,random_state=RANDOM_STATE))])}


def evaluate(models,Xtr,Xte,ytr,yte):
    rows=[]
    for name,pipe in models.items():
        print('Training',name)
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); proba=pipe.predict_proba(Xte)
        row={'ML Model Name':name,'Accuracy':accuracy_score(yte,pred),
             'AUC':roc_auc_score(yte,proba,multi_class='ovr',average='weighted'),
             'Precision':precision_score(yte,pred,average='weighted',zero_division=0),
             'Recall':recall_score(yte,pred,average='weighted',zero_division=0),
             'F1':f1_score(yte,pred,average='weighted',zero_division=0),
             'MCC':matthews_corrcoef(yte,pred)}
        rows.append(row)
        safe=name.lower().replace(' ','_').replace('(','').replace(')','')
        joblib.dump(pipe,MODELS/f'{safe}.joblib')
        pd.DataFrame(classification_report(yte,pred,output_dict=True,zero_division=0)).T.to_csv(OUT/f'classification_report_{safe}.csv')
        cm=confusion_matrix(yte,pred)
        plt.figure(figsize=(7,6)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues')
        plt.title(f'Confusion Matrix: {name}'); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.tight_layout()
        plt.savefig(PLOTS/f'confusion_matrix_{safe}.png',dpi=300); plt.close()
    r=pd.DataFrame(rows).round(4).sort_values(['F1','MCC','Accuracy'],ascending=False).reset_index(drop=True)
    r.to_csv(OUT/'model_comparison_metrics.csv',index=False)
    long=r.melt(id_vars='ML Model Name',var_name='Metric',value_name='Score')
    plt.figure(figsize=(15,7)); sns.barplot(data=long,x='ML Model Name',y='Score',hue='Metric')
    plt.ylim(0,1.05); plt.xticks(rotation=20,ha='right'); plt.title('Model Evaluation Metric Comparison')
    plt.tight_layout(); plt.savefig(PLOTS/'all_model_metrics_comparison.png',dpi=300); plt.close()
    return r


def main():
    X,y,images=load_data(); X,y,audit,dist=audit_and_plot(X,y,images)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=TEST_SIZE,stratify=y,random_state=RANDOM_STATE)
    test=Xte.copy(); test['class']=yte; test.to_csv(OUT/'test_data.csv',index=False)
    results=evaluate(pipelines(),Xtr,Xte,ytr,yte)
    print('\nDATA AUDIT\n',json.dumps(audit,indent=2)); print('\nCLASS DISTRIBUTION\n',dist.to_string(index=False))
    print('\nMODEL RESULTS\n',results.to_string(index=False)); print('\nWinner:',results.iloc[0]['ML Model Name'])
if __name__=='__main__': main()
