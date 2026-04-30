import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from lightgbm import early_stopping

os.environ['OMP_NUM_THREADS'] = '4'
warnings.filterwarnings('ignore')

def load_data():
    train = pd.read_csv('C:/Users/Lenovo/Desktop/train.csv')
    test = pd.read_csv('C:/Users/Lenovo/Desktop/test.csv')
    sub = pd.read_csv('C:/Users/Lenovo/Desktop/submission.csv')
    return train, test, sub

def feature_engineer(df):
    # 完全保留当前稳定版特征，不做任何新增
    df['duration_per_camp'] = df['duration'] / (df['campaign'] + 1)
    df['age_duration'] = df['age'] * df['duration']
    df['age_campaign'] = df['age'] / (df['campaign'] + 1)
    df['eco_score'] = df['emp_var_rate'] + df['cons_price_index'] + df['cons_conf_index']
    df['rate_emp'] = df['lending_rate3m'] * df['nr_employed'] / 1000
    df['prev_success'] = (df['poutcome'] == 'success').astype(int)
    df['pdays_prev'] = df['pdays'] * (df['previous'] + 1)
    df['has_prev'] = (df['previous'] > 0).astype(int)
    df['loan_pressure'] = df['housing'].astype(str) + '_' + df['loan'].astype(str)
    df['job_edu'] = df['job'].astype(str) + '_' + df['education'].astype(str)
    df['pdays_log'] = np.log1p(df['pdays'])
    df['duration_log'] = np.log1p(df['duration'])
    df['duration_eco'] = df['duration'] * df['eco_score']
    return df

def preprocess(train, test):
    train = feature_engineer(train)
    test = feature_engineer(test)
    y = train['subscribe'].map({'yes':1, 'no':0})
    X = train.drop(['id','subscribe'], axis=1)
    X_test = test.drop(['id'], axis=1)
    ids = test['id']
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    for c in cat_cols:
        le = LabelEncoder()
        all_vals = pd.concat([X[c], X_test[c]]).unique()
        le.fit(all_vals)
        X[c] = le.transform(X[c])
        X_test[c] = le.transform(X_test[c])
    scaler = StandardScaler()
    num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    X = scaler.fit_transform(X)
    X_test = scaler.transform(X_test)
    return X, y, X_test, ids

def kfold_train(X, y, X_test):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=66)
    test_preds = np.zeros(len(X_test))
    lgb_params = {'learning_rate':0.02,
                  'n_estimators':2000,
                  'max_depth':7,
                  'num_leaves':50,
                  'subsample':0.85,
                  'colsample_bytree':0.85,
                  'reg_alpha':0.1,
                  'reg_lambda':0.1,
                  'random_state':66,
                  'verbosity':-1}
    xgb_params = {'learning_rate':0.02,
                  'n_estimators':300,
                  'max_depth':6,
                  'subsample':0.85,
                  'colsample_bytree':0.85,
                  'reg_alpha':0.1,
                  'reg_lambda':0.1,
                  'random_state':66,
                  'verbosity':0}
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        Xt, Xv = X[train_idx], X[val_idx]
        yt, yv = y[train_idx], y[val_idx]
        lgbm = lgb.LGBMClassifier(**lgb_params)
        lgbm.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[early_stopping(50)])
        xgbr = xgb.XGBClassifier(**xgb_params)
        xgbr.fit(Xt, yt)
        # 🔧 最终微调权重
        val_p = 0.54*lgbm.predict_proba(Xv)[:,1] + 0.46*xgbr.predict_proba(Xv)[:,1]
        test_p = 0.54*lgbm.predict_proba(X_test)[:,1] + 0.46*xgbr.predict_proba(X_test)[:,1]
        test_preds += test_p / 5
        print(f"Fold {fold+1} AUC: {roc_auc_score(yv, val_p):.4f}")
    return test_preds

def make_sub(ids, test_preds):
    # 🔧 阈值微调为0.441
    sub = pd.DataFrame({'id': ids, 'subscribe': np.where(test_preds >= 0.441, 'yes', 'no')})
    sub.to_csv('final_submission_last.csv', index=False)
    print("✅ 最终版提交文件已生成，目标追平/超越0.965")
    return sub

if __name__ == "__main__":
    train, test, sub = load_data()
    X, y, X_test, ids = preprocess(train, test)
    test_preds = kfold_train(X, y, X_test)
    make_sub(ids, test_preds)