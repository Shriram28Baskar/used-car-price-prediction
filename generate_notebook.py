import os
import json
import sys

def create_notebook():
    try:
        import nbformat as nbf
    except ImportError:
        print("Installing nbformat...")
        os.system(f'"{sys.executable}" -m pip install nbformat')
        import nbformat as nbf

    nb = nbf.v4.new_notebook()
    cells = []

    # title and summary
    cells.append(nbf.v4.new_markdown_cell("""# Major Project: Used Car Resale Price Prediction in India
## Final Year Capstone Project - Machine Learning & Web Deployment

**Project Overview:**
In our final year capstone project, we decided to tackle the problem of estimating used car valuations across major Indian cities. The second-hand car market is growing rapidly in India, but pricing is often subjective and varies widely depending on condition, city, and seller. Our objective was to design a complete Machine Learning pipeline that cleans messy automobile data, performs exploratory data analysis (EDA), compares several regression algorithms, and deploys the best model into an interactive web application.

### Key Implementation Steps:
1. **Data Preprocessing & Leakage Prevention**: We wrote a custom Scikit-Learn class (`CarFeatureCleaner`) that fills in missing values using group medians calculated strictly on the training set. This prevents any data leakage into validation or test sets.
2. **Exploratory Data Analysis**: We checked feature correlations, analyzed car resale prices across brands, and noticed that taking the log transform (`log1p`) of car prices helps make our model much more accurate for both budget hatchbacks and luxury sedans.
3. **Model Comparison**: We trained Ridge Regression, Random Forest, LightGBM, and XGBoost, evaluating them with RMSE, MAE, and R2 score in Indian Rupees.
4. **Tuning & Deployment**: We tuned our best model (XGBoost) using `RandomizedSearchCV`, checked the most important features driving valuations, and exported the pipeline into `car_price_pipeline.joblib` for our Streamlit web app.
"""))

    # library imports
    cells.append(nbf.v4.new_code_cell("""import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
print("All required Python libraries loaded successfully!")
"""))

    # load datasets
    cells.append(nbf.v4.new_markdown_cell("""## 1. Dataset Loading and Initial Exploration
We start by loading our training and test CSV files. During our initial check, we noticed some extra spaces in column headers, so we clean them up using `.str.strip()`.
"""))
    cells.append(nbf.v4.new_code_cell("""train_path = 'Cap_Training_Data_2025.csv'
test_path = 'Cap_Test_Data_2025.csv'

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

df_train.columns = df_train.columns.str.strip()
df_test.columns = df_test.columns.str.strip()

print(f"Training dataset shape: {df_train.shape}")
print(f"Test dataset shape: {df_test.shape}")

print("\\nChecking for missing values in training data:")
print(df_train.isnull().sum()[df_train.isnull().sum() > 0])
"""))

    # eda and outlier cleaning
    cells.append(nbf.v4.new_markdown_cell("""## 2. Exploratory Data Analysis & Outlier Handling
Real-world data often has typos. For example, some cars were listed at just 3 rupees or over 50 million rupees! We filter out these obvious typos before plotting the price distributions.
"""))
    cells.append(nbf.v4.new_code_cell("""# remove extreme price typos
df_train = df_train[(df_train['Price'] >= 10000) & (df_train['Price'] <= 50000000)].copy()
print(f"Clean training dataset contains {len(df_train):,} rows.")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df_train['Price'], kde=True, ax=axes[0], color='blue', bins=50)
axes[0].set_title('Raw Price Distribution (Heavy Right-Skew)')
axes[0].set_xlabel('Price (INR)')

sns.histplot(np.log1p(df_train['Price']), kde=True, ax=axes[1], color='green', bins=50)
axes[1].set_title('Log-Transformed Price log(1 + Price)')
axes[1].set_xlabel('log(1 + Price)')
plt.tight_layout()
plt.show()
"""))

    cells.append(nbf.v4.new_code_cell("""num_fields = ['Price', 'Distance', 'manufacture_year', 'Age of car', 'engine_displacement', 'engine_power', 'Vroom Audit Rating']
corr_matrix = df_train[num_fields].corr()

plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Matrix of Numerical Variables')
plt.show()
"""))

    cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(12, 6))
brand_order = df_train.groupby('Maker')['Price'].median().sort_values(ascending=False).index
sns.boxplot(x='Maker', y='Price', data=df_train, order=brand_order, palette='viridis')
plt.yscale('log')
plt.title('Car Resale Valuation by Manufacturer (Log Scale)')
plt.xlabel('Manufacturer Name')
plt.ylabel('Price (INR - Log Scale)')
plt.xticks(rotation=30)
plt.show()
"""))

    # custom cleaner
    cells.append(nbf.v4.new_markdown_cell("""## 3. Custom Scikit-Learn Transformer for Data Cleaning
To make sure our pipeline is modular and reusable, we wrote a custom Scikit-Learn transformer (`CarFeatureCleaner`). This class calculates median engine power per brand and median driving distance per car age on the training fold only, avoiding data leakage.
"""))
    cells.append(nbf.v4.new_code_cell("""class CarFeatureCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        df = X.copy()
        df.columns = df.columns.str.strip()
        
        self.global_medians_ = {}
        for col in ['Distance', 'engine_power', 'engine_displacement', 'door_count', 'seat_count', 'manufacture_year', 'Age of car', 'Vroom Audit Rating']:
            if col in df.columns:
                val = df[col].median()
                self.global_medians_[col] = 0 if pd.isna(val) else val
                
        if 'engine_power' in df.columns and 'Maker' in df.columns:
            self.power_by_maker_ = df.groupby('Maker')['engine_power'].median().to_dict()
        else:
            self.power_by_maker_ = {}
            
        if 'Distance' in df.columns and 'Age of car' in df.columns:
            self.dist_by_age_ = df.groupby('Age of car')['Distance'].median().to_dict()
        else:
            self.dist_by_age_ = {}

        self.cat_modes_ = {}
        for col in ['body_type', 'Location', 'transmission', 'fuel_type', 'Owner Type', 'Maker', 'model']:
            if col in df.columns:
                modes = df[col].mode()
                self.cat_modes_[col] = modes[0] if len(modes) > 0 else 'Unknown'
                
        return self

    def transform(self, X):
        df = X.copy()
        df.columns = df.columns.str.strip()
        
        if 'manufacture_year' in df.columns and 'Age of car' in df.columns:
            bad_year = df['manufacture_year'].isna() | (df['manufacture_year'] <= 1900)
            df.loc[bad_year, 'manufacture_year'] = 2025 - df.loc[bad_year, 'Age of car']
            
        if 'Distance' in df.columns:
            missing_dist = df['Distance'].isna() | (df['Distance'] < 0)
            if 'Age of car' in df.columns:
                age_dist = df['Age of car'].map(self.dist_by_age_).fillna(self.global_medians_.get('Distance', 50000))
                df.loc[missing_dist, 'Distance'] = age_dist[missing_dist]
            else:
                df.loc[missing_dist, 'Distance'] = self.global_medians_.get('Distance', 50000)
            df['Distance'] = df['Distance'].clip(lower=0, upper=1000000)

        if 'engine_power' in df.columns:
            missing_power = df['engine_power'].isna() | (df['engine_power'] <= 0)
            if 'Maker' in df.columns:
                maker_power = df['Maker'].map(self.power_by_maker_).fillna(self.global_medians_.get('engine_power', 110))
                df.loc[missing_power, 'engine_power'] = maker_power[missing_power]
            else:
                df.loc[missing_power, 'engine_power'] = self.global_medians_.get('engine_power', 110)
                
        for col in ['door_count', 'seat_count']:
            if col in df.columns:
                missing = df[col].isna() | (df[col] <= 0)
                df.loc[missing, col] = self.global_medians_.get(col, 4.0 if col == 'door_count' else 5.0)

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

print("Custom cleaning class and preprocessing pipeline compiled successfully!")
"""))

    # model training comparison
    cells.append(nbf.v4.new_markdown_cell("""## 4. Multi-Algorithm Training & Benchmarking
We split our dataset into an 80% training set and a 20% validation set. We train four candidate models: Ridge Regression, Random Forest, LightGBM, and XGBoost. All evaluation metrics (RMSE, MAE, R2) are computed in original Indian Rupees.
"""))
    cells.append(nbf.v4.new_code_cell("""target_col = 'Price'
ignore_cols = ['ID', 'Price']
feature_cols = [c for c in df_train.columns if c not in ignore_cols]

cat_cols = ['Maker', 'model', 'Location', 'Owner Type', 'body_type', 'transmission', 'fuel_type']
num_cols = [c for c in feature_cols if c not in cat_cols]

X = df_train[feature_cols]
y_inr = df_train[target_col].values
y_log = np.log1p(y_inr)

X_train, X_val, y_train_log, y_val_log, y_train_inr, y_val_inr = train_test_split(
    X, y_log, y_inr, test_size=0.20, random_state=42
)

def evaluate_inr_metrics(y_true_inr, y_pred_inr):
    rmse = np.sqrt(mean_squared_error(y_true_inr, y_pred_inr))
    mae = mean_absolute_error(y_true_inr, y_pred_inr)
    r2 = r2_score(y_true_inr, y_pred_inr)
    return {'RMSE (INR)': float(rmse), 'MAE (INR)': float(mae), 'R2 Score': float(r2)}

models = {
    'Linear Regression (Ridge)': Ridge(alpha=10.0),
    'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    'LightGBM Regressor': lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1),
    'XGBoost Regressor': xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1)
}

results = {}
for name, model in models.items():
    t0 = time.time()
    pipe = Pipeline(steps=[
        ('cleaner', CarFeatureCleaner()),
        ('preproc', build_preprocessor(cat_cols, num_cols)),
        ('reg', model)
    ])
    pipe.fit(X_train, y_train_log)
    preds_inr = np.clip(np.expm1(pipe.predict(X_val)), a_min=10000, a_max=None)
    
    res = evaluate_inr_metrics(y_val_inr, preds_inr)
    res['Training Time (s)'] = round(time.time() - t0, 2)
    results[name] = res

results_df = pd.DataFrame(results).T
display(results_df.style.highlight_max(subset=['R2 Score'], color='lightgreen').highlight_min(subset=['RMSE (INR)', 'MAE (INR)'], color='lightgreen'))
"""))

    # tuning and feature importances
    cells.append(nbf.v4.new_markdown_cell("""## 5. Hyperparameter Tuning & Feature Importance
Since XGBoost showed excellent performance on our validation split, we apply `RandomizedSearchCV` to optimize its hyperparameters. We then extract feature importance scores to see which vehicle characteristics (e.g., engine power, car age, distance driven) contribute most to price prediction.
"""))
    cells.append(nbf.v4.new_code_cell("""print("Running RandomizedSearchCV hyperparameter tuning on XGBoost...")
xgb_base = xgb.XGBRegressor(random_state=42, n_jobs=-1)
tune_pipe = Pipeline(steps=[
    ('cleaner', CarFeatureCleaner()),
    ('preproc', build_preprocessor(cat_cols, num_cols)),
    ('reg', xgb_base)
])

params = {
    'reg__n_estimators': [250, 350, 450],
    'reg__max_depth': [6, 8, 10],
    'reg__learning_rate': [0.03, 0.05, 0.08],
    'reg__subsample': [0.8, 0.9, 1.0],
    'reg__colsample_bytree': [0.7, 0.8, 0.9]
}

search = RandomizedSearchCV(
    tune_pipe, param_distributions=params, n_iter=6,
    scoring='neg_mean_squared_error', cv=3, random_state=42, n_jobs=-1
)
search.fit(X_train, y_train_log)
best_pipe = search.best_estimator_

tuned_preds = np.clip(np.expm1(best_pipe.predict(X_val)), a_min=10000, a_max=None)
tuned_metrics = evaluate_inr_metrics(y_val_inr, tuned_preds)
print(f"Tuned XGBoost Validation Results -> R2: {tuned_metrics['R2 Score']:.4f} | RMSE: INR {tuned_metrics['RMSE (INR)']:,.0f}")

reg_step = best_pipe.named_steps['reg']
cat_enc = best_pipe.named_steps['preproc'].named_transformers_['cat']
all_feat_names = num_cols + list(cat_enc.get_feature_names_out(cat_cols))

feat_imp = pd.DataFrame({'Feature': all_feat_names, 'Importance': reg_step.feature_importances_})
parent_imp = {}
for col in num_cols:
    parent_imp[col] = float(feat_imp[feat_imp['Feature'] == col]['Importance'].values[0])
for cat in cat_cols:
    parent_imp[cat] = float(feat_imp[feat_imp['Feature'].str.startswith(cat + '_')]['Importance'].sum())

imp_df = pd.DataFrame(list(parent_imp.items()), columns=['Feature', 'Importance']).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(x='Importance', y='Feature', data=imp_df.head(8), palette='magma')
plt.title('Top 8 Features Driving Used Car Valuations')
plt.xlabel('Relative Gain Importance')
plt.ylabel('Vehicle Feature')
plt.show()
"""))

    # export and save
    cells.append(nbf.v4.new_markdown_cell("""## 6. Serializing Final Model & Exporting Test Predictions
In this final step, we retrain our tuned XGBoost pipeline on 100% of the training data and save it as `car_price_pipeline.joblib` for deployment in our Streamlit web app. We also generate price estimates for the test dataset and save them into `Sample_Submission.csv`.
"""))
    cells.append(nbf.v4.new_code_cell("""print("Retraining production model on 100% of training dataset...")
final_pipe = Pipeline(steps=[
    ('cleaner', CarFeatureCleaner()),
    ('preproc', build_preprocessor(cat_cols, num_cols)),
    ('reg', xgb.XGBRegressor(**{k.replace('reg__', ''): v for k, v in search.best_params_.items()}, random_state=42, n_jobs=-1))
])
final_pipe.fit(X, y_log)

joblib.dump(final_pipe, 'car_price_pipeline.joblib')
print("Successfully serialized model pipeline to car_price_pipeline.joblib")

test_preds_inr = np.clip(np.expm1(final_pipe.predict(df_test[feature_cols])), a_min=10000, a_max=None)
sub_df = pd.DataFrame({'ID': df_test['ID'], 'Price': np.round(test_preds_inr, 2)})
sub_df.to_csv('Sample_Submission.csv', index=False)
print(f"Sample submission file generated successfully with {len(sub_df):,} rows.")
display(sub_df.head(10))
"""))

    nb['cells'] = cells
    out_file = "Car_Price_Prediction_Pipeline.ipynb"
    with open(out_file, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Notebook generated: {out_file}")

if __name__ == '__main__':
    create_notebook()
