"""ML06 - shared modelling/evaluation helpers. Only H8 A/B/C 2021–2024."""
import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, f1_score
from lightgbm import LGBMClassifier
from spatial_features import build_spatial_grid, transform_spatial_history

SEED=42
SPATIAL=['spatial_history_count','spatial_ksi_rate','spatial_grid_missing']
RULES=['Luật A','Luật B','Luật B′']
BASE_W=np.array([3,1,2,2,1,1])
CANDIDATES={
 'Logistic Regression':[{'C':1.0,'solver':'lbfgs','max_iter':500}],
 'Random Forest':[{'n_estimators':200,'min_samples_leaf':10,'max_depth':d} for d in (12,20)],
 'HistGradientBoosting':[{'max_iter':150,'learning_rate':0.08,'max_leaf_nodes':d,'early_stopping':False} for d in (15,31)],
 'LightGBM':[{'n_estimators':200,'learning_rate':0.05,'num_leaves':d} for d in (15,31)],
}
def make_pipeline(spec, model_name, params, jobs=4):
    cat=spec['categorical_features']
    binary=spec['binary_features']
    numerical=[c for c in spec['numerical_features'] if c!='spatial_ksi_rate']
    assert len(set(cat+binary+spec['numerical_features']))==len(spec['feature_columns'])
    assert set(cat+binary+spec['numerical_features'])==set(spec['feature_columns'])
    # Explicit categories including -1, preserve not-applicable code; -99 for NaN only.
    transformers=[('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value=-99,keep_empty_features=True)),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32))]),cat)]
    if numerical:
        num=[('impute',SimpleImputer(strategy='median',keep_empty_features=True))]
        if model_name=='Logistic Regression': num.append(('scale',StandardScaler()))
        transformers.append(('num',Pipeline(num),numerical))
    if binary: transformers.append(('binary',SimpleImputer(strategy='most_frequent',keep_empty_features=True),binary))
    if 'spatial_ksi_rate' in spec['feature_columns']:
        transformers.append(('spatial_rate',SimpleImputer(strategy='constant',fill_value=-1,keep_empty_features=True),['spatial_ksi_rate']))
    pre=ColumnTransformer(transformers,remainder='drop',sparse_threshold=0,verbose_feature_names_out=True)
    models={'Logistic Regression':LogisticRegression,'Random Forest':RandomForestClassifier,'HistGradientBoosting':HistGradientBoostingClassifier,'LightGBM':LGBMClassifier}
    kwargs=dict(class_weight='balanced',random_state=SEED,**params)
    if model_name in ('Random Forest','LightGBM'): kwargs['n_jobs']=jobs
    if model_name=='LightGBM': kwargs.update(verbosity=-1,deterministic=True,force_col_wise=True)
    return Pipeline([('preprocess',pre),('model',models[model_name](**kwargs))])

def predict_score(pipe,X):
    classes=pipe.named_steps['model'].classes_
    return pipe.predict_proba(X)[:,int(np.flatnonzero(classes==1)[0])]

def top_recall(y,score,seed=SEED):
    y=np.asarray(y); s=np.asarray(score,dtype=float)
    if y.sum()==0:return np.nan
    order=np.lexsort((np.random.default_rng(seed).random(len(s)),-s))
    return float(y[order[:math.ceil(.2*len(y))]].sum()/y.sum())

def threshold_f1(y,score):
    p,r,t=precision_recall_curve(y,score)
    f=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros(len(t)),where=(p[:-1]+r[:-1])>0)
    # first (smallest) threshold among exact maximum F1
    return float(t[np.argmax(f)])

def point_metrics(y,score,threshold=None):
    y=np.asarray(y); score=np.asarray(score)
    if len(np.unique(y))<2:
        ap=roc=np.nan
    else:
        ap=average_precision_score(y,score); roc=roc_auc_score(y,score)
    out=dict(n=len(y),n_ksi=int(y.sum()),ksi_base=float(y.mean()),ap=ap,recall20=top_recall(y,score),roc_auc=roc)
    if threshold is not None:
        flag=score>=threshold
        out.update(threshold=float(threshold),f1=f1_score(y,flag,zero_division=0),flag_rate=float(flag.mean()))
    return out

def bootstrap_ci(y,score,n_boot=200,seed=SEED):
    y=np.asarray(y); score=np.asarray(score)
    rng=np.random.default_rng(seed); ap=[]; rec=[]
    for _ in range(n_boot):
        idx=rng.integers(0,len(y),size=len(y))
        yy=y[idx]; ss=score[idx]
        if len(np.unique(yy))<2: continue
        ap.append(average_precision_score(yy,ss)); rec.append(top_recall(yy,ss))
    lo,hi=np.quantile(ap,[.025,.975]); rlo,rhi=np.quantile(rec,[.025,.975])
    return dict(ap_lo=lo,ap_hi=hi,recall20_lo=rlo,recall20_hi=rhi,bootstrap_valid=len(ap))

def rule_matrix(d):
    return np.column_stack([d.has_motorcycle.eq(1),d.has_cycle.eq(1),d.speed_limit.isin([50,60]),d.light_conditions.isin([5,6]),d.urban_or_rural_area.eq(2),d.hour.between(0,5)]).astype(np.int16)
def rule_a(d):
    return (d.has_motorcycle.eq(1) | (d.speed_limit.ge(50)&d.light_conditions.isin([4,5,6,7]))).astype(int).to_numpy()
def tune_rule(d):
    mat=rule_matrix(d); y=d.is_ksi.to_numpy(); w=BASE_W.copy()
    best=average_precision_score(y,mat@w)
    for _ in range(2):
        for j in range(len(w)):
            for v in range(6):
                candidate=w.copy();candidate[j]=v
                a=average_precision_score(y,mat@candidate)
                if a>best+1e-9: w=candidate;best=a
    return w

def predict_one(situation,package):
    """Raw cleaned H8-style codes + datetime (ISO), optional age/GPS values. mph.
    Historical statistics are frozen to 2021–2023; for 2024 or later only."""
    spec=package['spec']; cols=spec['feature_columns']
    generated={'sin_hour','cos_hour','season','is_night_weekend',*SPATIAL}
    required=[c for c in cols if c not in generated]+['datetime','speed_unit']
    if 'spatial_ksi_rate' in cols:required+=['latitude','longitude']
    missing=[c for c in required if c not in situation]
    if missing: raise ValueError('Thiếu cột bắt buộc: '+', '.join(missing))
    if str(situation['speed_unit']).lower()!='mph':raise ValueError('speed_unit phải là mph')
    ts=pd.Timestamp(situation['datetime'])
    if pd.isna(ts) or ts.year<2024:raise ValueError('datetime phải hợp lệ và thuộc năm 2024 trở đi')
    if not np.isfinite(float(situation['speed_limit'])) or float(situation['speed_limit'])<0:raise ValueError('speed_limit mph không hợp lệ')
    row={c:situation[c] for c in cols if c not in generated}
    # NaN is explicit unknown; never silently default an omitted required field.
    for c in ('min_driver_age','max_driver_age'):
        if c in row and (pd.isna(row[c]) or float(row[c])<=0):row[c]=np.nan
    for c in spec['binary_features']:
        if c not in generated and row[c] not in (0,1):raise ValueError(c+' phải là 0 hoặc 1')
    h=ts.hour+ts.minute/60
    row.update(sin_hour=np.sin(2*np.pi*h/24),cos_hour=np.cos(2*np.pi*h/24),season={3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3,12:4,1:4,2:4}[ts.month],is_night_weekend=int(ts.dayofweek in (5,6) and (ts.hour>=22 or ts.hour<6)))
    if 'spatial_ksi_rate' in cols:
        geo=pd.DataFrame([{'latitude':situation['latitude'],'longitude':situation['longitude']}])
        geo['spatial_grid_id']=build_spatial_grid(geo)
        row.update(transform_spatial_history(geo,package['history_stats'],package['prior']).iloc[0].to_dict())
    X=pd.DataFrame([row])[cols].astype(float)
    score=float(predict_score(package['pipeline'],X)[0])
    return {'model_version':package['version'],'estimated_ksi_probability':score,'priority':'Cao' if score>=package['threshold'] else 'Thông thường','threshold':package['threshold'],'note':'Thử nghiệm học tập: điểm chưa hiệu chỉnh; ngưỡng F1 Train không phải top 20%.'}
