import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# helper class to clean features and fill missing values
# we compute medians on train set so we dont leak stats into validation set
class CarFeatureCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        df = X.copy()
        df.columns = df.columns.str.strip()
        
        # save medians for numeric columns
        self.global_medians_ = {}
        for col in ['Distance', 'engine_power', 'engine_displacement', 'door_count', 'seat_count', 'manufacture_year', 'Age of car', 'Vroom Audit Rating']:
            if col in df.columns:
                val = df[col].median()
                self.global_medians_[col] = 0 if pd.isna(val) else val
                
        # save average power per brand
        if 'engine_power' in df.columns and 'Maker' in df.columns:
            self.power_by_maker_ = df.groupby('Maker')['engine_power'].median().to_dict()
        else:
            self.power_by_maker_ = {}
            
        # save average km driven by car age
        if 'Distance' in df.columns and 'Age of car' in df.columns:
            self.dist_by_age_ = df.groupby('Age of car')['Distance'].median().to_dict()
        else:
            self.dist_by_age_ = {}

        # save most frequent value for categorical columns
        self.cat_modes_ = {}
        for col in ['body_type', 'Location', 'transmission', 'fuel_type', 'Owner Type', 'Maker', 'model']:
            if col in df.columns:
                modes = df[col].mode()
                self.cat_modes_[col] = modes[0] if len(modes) > 0 else 'Unknown'
                
        return self

    def transform(self, X):
        df = X.copy()
        df.columns = df.columns.str.strip()
        
        # fix wrong manufacture years like 1900 or nans
        if 'manufacture_year' in df.columns and 'Age of car' in df.columns:
            bad_year = df['manufacture_year'].isna() | (df['manufacture_year'] <= 1900)
            df.loc[bad_year, 'manufacture_year'] = 2025 - df.loc[bad_year, 'Age of car']
            
        # fill missing km distance
        if 'Distance' in df.columns:
            bad_dist = df['Distance'].isna() | (df['Distance'] < 0)
            if 'Age of car' in df.columns:
                age_dist = df['Age of car'].map(self.dist_by_age_).fillna(self.global_medians_.get('Distance', 50000))
                df.loc[bad_dist, 'Distance'] = age_dist[bad_dist]
            else:
                df.loc[bad_dist, 'Distance'] = self.global_medians_.get('Distance', 50000)
            df['Distance'] = df['Distance'].clip(lower=0, upper=1000000)

        # fill missing horsepower
        if 'engine_power' in df.columns:
            bad_power = df['engine_power'].isna() | (df['engine_power'] <= 0)
            if 'Maker' in df.columns:
                maker_power = df['Maker'].map(self.power_by_maker_).fillna(self.global_medians_.get('engine_power', 110))
                df.loc[bad_power, 'engine_power'] = maker_power[bad_power]
            else:
                df.loc[bad_power, 'engine_power'] = self.global_medians_.get('engine_power', 110)
                
        # default 4 doors and 5 seats if missing
        for col in ['door_count', 'seat_count']:
            if col in df.columns:
                bad_val = df[col].isna() | (df[col] <= 0)
                df.loc[bad_val, col] = self.global_medians_.get(col, 4.0 if col == 'door_count' else 5.0)

        # fill text columns with mode
        for col in ['body_type', 'Location', 'transmission', 'fuel_type', 'Owner Type', 'Maker', 'model']:
            if col in df.columns:
                df[col] = df[col].fillna(self.cat_modes_.get(col, 'Unknown')).astype(str)
                
        num_cols = df.select_dtypes(include=['int64', 'float64']).columns
        df[num_cols] = df[num_cols].fillna(0)
        return df


def build_preprocessor(cat_cols, num_cols):
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ],
        remainder='drop'
    )


def calc_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {'RMSE': float(rmse), 'MAE': float(mae), 'R2': float(r2)}


def main():
    print("loading datasets...")
    df_train = pd.read_csv('Cap_Training_Data_2025.csv')
    df_test = pd.read_csv('Cap_Test_Data_2025.csv')
    
    df_train.columns = df_train.columns.str.strip()
    df_test.columns = df_test.columns.str.strip()
    
    # filter out weird price typos (less than 10k or more than 50M)
    df_train = df_train[(df_train['Price'] >= 10000) & (df_train['Price'] <= 50000000)].copy()
    print("train rows:", len(df_train), "| test rows:", len(df_test))
    
    ignore_cols = ['ID', 'Price']
    feature_cols = [c for c in df_train.columns if c not in ignore_cols]
    
    cat_cols = ['Maker', 'model', 'Location', 'Owner Type', 'body_type', 'transmission', 'fuel_type']
    num_cols = [c for c in feature_cols if c not in cat_cols]
    
    X = df_train[feature_cols]
    y_inr = df_train['Price'].values
    # log1p transform because prices are skewed
    y_log = np.log1p(y_inr)
    
    # 80 20 train val split
    X_train, X_val, y_train_log, y_val_log, y_train_inr, y_val_inr = train_test_split(
        X, y_log, y_inr, test_size=0.20, random_state=42
    )
    
    print("training models...")
    models = {
        'Linear Regression (Ridge)': Ridge(alpha=10.0),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        'LightGBM Regressor': lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1),
        'XGBoost Regressor': xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1)
    }
    
    results = {}
    
    for name, model in models.items():
        t0 = time.time()
        pipe = Pipeline([
            ('cleaner', CarFeatureCleaner()),
            ('preprocessor', build_preprocessor(cat_cols, num_cols)),
            ('regressor', model)
        ])
        
        pipe.fit(X_train, y_train_log)
        preds_inr = np.clip(np.expm1(pipe.predict(X_val)), a_min=10000, a_max=None)
        
        metrics = calc_metrics(y_val_inr, preds_inr)
        metrics['Time_s'] = round(time.time() - t0, 2)
        results[name] = metrics
        
        print(f" -> {name}: R2 = {metrics['R2']:.4f}, RMSE = {metrics['RMSE']:,.0f}")
        
    print("tuning xgboost with randomized search...")
    xgb_base = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    tune_pipe = Pipeline([
        ('cleaner', CarFeatureCleaner()),
        ('preprocessor', build_preprocessor(cat_cols, num_cols)),
        ('regressor', xgb_base)
    ])
    
    params = {
        'regressor__n_estimators': [250, 350, 450],
        'regressor__max_depth': [6, 8, 10],
        'regressor__learning_rate': [0.03, 0.05, 0.08],
        'regressor__subsample': [0.8, 0.9, 1.0],
        'regressor__colsample_bytree': [0.7, 0.8, 0.9]
    }
    
    search = RandomizedSearchCV(
        tune_pipe, param_distributions=params, n_iter=6,
        scoring='neg_mean_squared_error', cv=3, random_state=42, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train_log)
    best_pipe = search.best_estimator_
    
    tuned_preds_inr = np.clip(np.expm1(best_pipe.predict(X_val)), a_min=10000, a_max=None)
    tuned_metrics = calc_metrics(y_val_inr, tuned_preds_inr)
    results['Tuned XGBoost (Final Candidate)'] = tuned_metrics
    print(f" -> Tuned XGBoost: R2 = {tuned_metrics['R2']:.4f}, RMSE = {tuned_metrics['RMSE']:,.0f}")
    
    # compute feature importance
    best_reg = best_pipe.named_steps['regressor']
    cat_enc = best_pipe.named_steps['preprocessor'].named_transformers_['cat']
    all_names = num_cols + list(cat_enc.get_feature_names_out(cat_cols))
    
    imp_df = pd.DataFrame({'Feature': all_names, 'Importance': best_reg.feature_importances_})
    
    parent_imp = {}
    for col in num_cols:
        parent_imp[col] = float(imp_df[imp_df['Feature'] == col]['Importance'].values[0])
    for cat in cat_cols:
        parent_imp[cat] = float(imp_df[imp_df['Feature'].str.startswith(cat + '_')]['Importance'].sum())
        
    sorted_imp = dict(sorted(parent_imp.items(), key=lambda item: item[1], reverse=True))
    
    # save results json for the streamlit app
    summary = {
        'model_comparison': results,
        'feature_importances': sorted_imp,
        'best_model': 'Tuned XGBoost (Final Candidate)',
        'best_params': str(search.best_params_)
    }
    with open('model_metrics.json', 'w') as f:
        json.dump(summary, f, indent=4)
        
    print("training final model on all data...")
    best_params_clean = {k.replace('regressor__', ''): v for k, v in search.best_params_.items()}
    final_pipe = Pipeline([
        ('cleaner', CarFeatureCleaner()),
        ('preprocessor', build_preprocessor(cat_cols, num_cols)),
        ('regressor', xgb.XGBRegressor(**best_params_clean, random_state=42, n_jobs=-1))
    ])
    
    final_pipe.fit(X, y_log)
    joblib.dump(final_pipe, 'car_price_pipeline.joblib')
    print("saved car_price_pipeline.joblib")
    
    test_preds = np.clip(np.expm1(final_pipe.predict(df_test[feature_cols])), a_min=10000, a_max=None)
    sub_df = pd.DataFrame({'ID': df_test['ID'], 'Price': np.round(test_preds, 2)})
    sub_df.to_csv('Sample_Submission.csv', index=False)
    print("saved Sample_Submission.csv")
    print("done!")

if __name__ == '__main__':
    main()
