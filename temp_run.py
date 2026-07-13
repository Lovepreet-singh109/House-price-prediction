import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve, confusion_matrix)
from sklearn.inspection import permutation_importance
import joblib
import json

# ----------------------------------------

df = pd.read_csv("train.csv")
df.head()

# ----------------------------------------

print(df.shape)
print(df.info())
df.describe()

# ----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(df['SalePrice'], kde=True, ax=axes[0])
axes[0].set_title("SalePrice Distribution (raw)")

sns.histplot(np.log1p(df['SalePrice']), kde=True, ax=axes[1])
axes[1].set_title("SalePrice Distribution (log-transformed)")

plt.tight_layout()
plt.show()

print("Skewness (raw):", df['SalePrice'].skew())
print("Skewness (log):", np.log1p(df['SalePrice']).skew())

# ----------------------------------------

missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_pct = (missing / len(df)) * 100

missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df)

plt.figure(figsize=(10, 8))
sns.barplot(x=missing_pct.values, y=missing_pct.index)
plt.title("Percentage of Missing Values by Column")
plt.xlabel("% Missing")
plt.show()

# ----------------------------------------

numeric_df = df.select_dtypes(include=[np.number])
correlations = numeric_df.corr()['SalePrice'].sort_values(ascending=False)
print(correlations.head(15))
print("\n---Lowest correlations---")
print(correlations.tail(10))

# ----------------------------------------

top_features = correlations.index[1:9]  # skip SalePrice itself

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i, col in enumerate(top_features):
    sns.scatterplot(x=df[col], y=df['SalePrice'], ax=axes[i])
    axes[i].set_title(f"{col} vs SalePrice")

plt.tight_layout()
plt.show()

# ----------------------------------------

top_corr_cols = correlations.index[:12]
plt.figure(figsize=(10, 8))
sns.heatmap(df[top_corr_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap - Top Features")
plt.show()

# ----------------------------------------

plt.figure(figsize=(10, 5))
sns.boxplot(x='OverallQual', y='SalePrice', data=df)
plt.title("SalePrice by Overall Quality Rating")
plt.show()

plt.figure(figsize=(12, 5))
sns.boxplot(x='Neighborhood', y='SalePrice', data=df)
plt.xticks(rotation=90)
plt.title("SalePrice by Neighborhood")
plt.show()

# ----------------------------------------

# Columns where NaN means the house simply doesn't have that feature
none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
             'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
             'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
             'MasVnrType']

for col in none_cols:
    if col in df.columns:
        df[col] = df[col].fillna('None')

# Numeric columns where NaN means 0 (e.g. no garage means 0 garage area)
zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars',
             'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
             'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']

for col in zero_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# ----------------------------------------

# LotFrontage: impute using median per neighborhood (similar houses tend to have similar lot sizes)
df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median())
)

# Remaining categorical columns: fill with mode
remaining_cat_missing = df.select_dtypes(include='object').columns[
    df.select_dtypes(include='object').isnull().any()
]
for col in remaining_cat_missing:
    df[col] = df[col].fillna(df[col].mode()[0])

# Confirm no missing values remain (except any intentionally dropped columns)
print(df.isnull().sum().sum(), "missing values remaining")

# ----------------------------------------

# Total square footage across all floors + basement
df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']

# House age at time of sale
df['HouseAge'] = df['YrSold'] - df['YearBuilt']

# Years since last remodel
df['YearsSinceRemodel'] = df['YrSold'] - df['YearRemodAdd']

# Total bathrooms (full + half, house + basement)
df['TotalBath'] = (df['FullBath'] + 0.5 * df['HalfBath'] +
                    df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath'])

# Has pool, garage, basement flags (binary, often more useful than raw sqft when the feature is rare)
df['HasPool'] = (df['PoolArea'] > 0).astype(int)
df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
df['HasBasement'] = (df['TotalBsmtSF'] > 0).astype(int)
df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)

# Log-transform the target (fixes skewness seen earlier)
df['SalePrice_Log'] = np.log1p(df['SalePrice'])

df[['TotalSF', 'HouseAge', 'YearsSinceRemodel', 'TotalBath']].head()

# ----------------------------------------

median_price = df['SalePrice'].median()
df['AboveMedian'] = (df['SalePrice'] > median_price).astype(int)

print(f"Median sale price: ${median_price:,.0f}")
print(df['AboveMedian'].value_counts())

# ----------------------------------------

drop_cols = ['Id', 'SalePrice', 'SalePrice_Log', 'AboveMedian']
X = df.drop(columns=drop_cols)
y_reg = df['SalePrice_Log']
y_cls = df['AboveMedian']

categorical_cols = X.select_dtypes(include='object').columns.tolist()
numerical_cols = X.select_dtypes(include=np.number).columns.tolist()

print(f"Categorical columns: {len(categorical_cols)}")
print(f"Numerical columns: {len(numerical_cols)}")

# ----------------------------------------

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numerical_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# ----------------------------------------

X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
    X, y_reg, y_cls, test_size=0.2, random_state=42
)
y_test_actual = np.expm1(y_reg_test)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# ----------------------------------------

lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', LinearRegression())])
lr_pipeline.fit(X_train, y_reg_train)

y_pred_lr = np.expm1(lr_pipeline.predict(X_test))
print("RMSE:", np.sqrt(mean_squared_error(y_test_actual, y_pred_lr)))
print("MAE:", mean_absolute_error(y_test_actual, y_pred_lr))
print("R2:", r2_score(y_test_actual, y_pred_lr))

# ----------------------------------------

dt_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42))
])
dt_pipeline.fit(X_train, y_reg_train)

y_pred_dt = np.expm1(dt_pipeline.predict(X_test))
print("RMSE:", np.sqrt(mean_squared_error(y_test_actual, y_pred_dt)))
print("MAE:", mean_absolute_error(y_test_actual, y_pred_dt))
print("R2:", r2_score(y_test_actual, y_pred_dt))

# ----------------------------------------

rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1))
])
rf_pipeline.fit(X_train, y_reg_train)

y_pred_rf = np.expm1(rf_pipeline.predict(X_test))
print("RMSE:", np.sqrt(mean_squared_error(y_test_actual, y_pred_rf)))
print("MAE:", mean_absolute_error(y_test_actual, y_pred_rf))
print("R2:", r2_score(y_test_actual, y_pred_rf))

# ----------------------------------------

logreg_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', LogisticRegression(max_iter=2000))])
logreg_pipeline.fit(X_train, y_cls_train)

cls_probs = logreg_pipeline.predict_proba(X_test)[:, 1]
cls_preds = (cls_probs >= 0.5).astype(int)

print("Accuracy:", accuracy_score(y_cls_test, cls_preds))
print("Precision:", precision_score(y_cls_test, cls_preds))
print("Recall:", recall_score(y_cls_test, cls_preds))
print("F1:", f1_score(y_cls_test, cls_preds))
print("ROC-AUC:", roc_auc_score(y_cls_test, cls_probs))

# ----------------------------------------

reg_models = {'Linear Regression': lr_pipeline, 'Decision Tree': dt_pipeline, 'Random Forest': rf_pipeline}
reg_metrics = {}
scatter_data = {}
for name, pipe in reg_models.items():
    pred = np.expm1(pipe.predict(X_test))
    reg_metrics[name] = {
        "rmse": round(float(np.sqrt(mean_squared_error(y_test_actual, pred))), 2),
        "mae": round(float(mean_absolute_error(y_test_actual, pred)), 2),
        "r2": round(float(r2_score(y_test_actual, pred)), 4),
    }
    scatter_data[name] = {"actual": y_test_actual.tolist(), "predicted": pred.tolist()}

pd.DataFrame(reg_metrics).T

# ----------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, pipe) in zip(axes, reg_models.items()):
    pred = np.expm1(pipe.predict(X_test))
    ax.scatter(y_test_actual, pred, alpha=0.4)
    ax.plot([y_test_actual.min(), y_test_actual.max()],
            [y_test_actual.min(), y_test_actual.max()], 'r--')
    ax.set_title(name)
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
plt.tight_layout()
plt.show()

# ----------------------------------------

feature_importance = {}
all_models = {**reg_models, 'Logistic Regression': logreg_pipeline}

for name, pipe in all_models.items():
    if name == 'Logistic Regression':
        result = permutation_importance(pipe, X_test, y_cls_test, n_repeats=5,
                                         random_state=42, scoring='roc_auc', n_jobs=-1)
    else:
        result = permutation_importance(pipe, X_test, y_reg_test, n_repeats=5,
                                         random_state=42, scoring='r2', n_jobs=-1)
    importances = dict(zip(X.columns.tolist(), np.clip(result.importances_mean, 0, None).round(5).tolist()))
    feature_importance[name] = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:15])

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ax, (name, imp) in zip(axes, feature_importance.items()):
    s = pd.Series(imp).sort_values().tail(10)
    s.plot.barh(ax=ax, color='#A6763D')
    ax.set_title(name, fontsize=10)
plt.tight_layout()
plt.show()

# ----------------------------------------

baseline_row = {}
for col in numerical_cols:
    baseline_row[col] = float(X_train[col].median())
for col in categorical_cols:
    baseline_row[col] = X_train[col].mode()[0]

def explain_prediction(pipe, row_df, is_regression=True, baseline=baseline_row, top_n=8):
    def predict_fn(r):
        pred = pipe.predict(r)[0]
        return np.expm1(pred) if is_regression else pred

    full_pred = predict_fn(row_df)
    contributions = {}
    for col in row_df.columns:
        perturbed = row_df.copy()
        perturbed[col] = baseline[col]
        contributions[col] = full_pred - predict_fn(perturbed)
    top = dict(sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n])
    return top, full_pred

sample_row = X_test.iloc[[0]]
contribs, pred_price = explain_prediction(rf_pipeline, sample_row)
pd.Series(contribs).sort_values().plot.barh(figsize=(8, 4), color='#A6763D')
plt.title(f"Feature contributions — Random Forest (predicted price: ${pred_price:,.0f})")
plt.axvline(0, color='black', linewidth=0.8)
plt.show()

# ----------------------------------------

joblib.dump(lr_pipeline, 'house_linreg.pkl')
joblib.dump(dt_pipeline, 'house_dtree.pkl')
joblib.dump(rf_pipeline, 'house_rf.pkl')
joblib.dump(logreg_pipeline, 'house_logreg.pkl')
joblib.dump(numerical_cols, 'house_numerical_cols.pkl')
joblib.dump(categorical_cols, 'house_categorical_cols.pkl')

category_options = {col: sorted(X[col].dropna().unique().tolist()) for col in categorical_cols}
joblib.dump(category_options, 'house_category_options.pkl')
joblib.dump(baseline_row, 'house_baseline_row.pkl')

fpr, tpr, _ = roc_curve(y_cls_test, cls_probs)
cls_metrics = {
    "accuracy": round(accuracy_score(y_cls_test, cls_preds), 4),
    "precision": round(precision_score(y_cls_test, cls_preds), 4),
    "recall": round(recall_score(y_cls_test, cls_preds), 4),
    "f1": round(f1_score(y_cls_test, cls_preds), 4),
    "roc_auc": round(roc_auc_score(y_cls_test, cls_probs), 4),
    "confusion_matrix": confusion_matrix(y_cls_test, cls_preds).tolist(),
}

with open('house_model_metrics.json', 'w') as f:
    json.dump({
        'reg_metrics': reg_metrics,
        'cls_metrics': cls_metrics,
        'cls_roc': {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        'scatter_data': scatter_data,
        'feature_importance': feature_importance,
        'median_price': float(median_price),
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
    }, f, indent=2)

print('Saved: house_linreg.pkl, house_dtree.pkl, house_rf.pkl, house_logreg.pkl,')
print('       house_numerical_cols.pkl, house_categorical_cols.pkl, house_category_options.pkl,')
print('       house_baseline_row.pkl, house_model_metrics.json')

# ----------------------------------------

