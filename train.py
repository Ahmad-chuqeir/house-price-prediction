"""Train regression models and evaluate once on held-out synthetic data."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

NUM = ['area_m2', 'rooms', 'age_years', 'distance_km']
CAT = ['condition']


def evaluate(df):
    X = df[NUM+CAT]
    y = df['price_eur']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    rows, predictions = [], {}
    models = {'Mean baseline': DummyRegressor(strategy='mean'),
              'Linear regression': LinearRegression(),
              'Random forest': RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=2)}
    for name, model in models.items():
        preprocess = ColumnTransformer([('numeric', StandardScaler(), NUM),
                                        ('category', OneHotEncoder(handle_unknown='ignore', drop='first'), CAT)])
        pipe = Pipeline([('preprocess', preprocess), ('model', model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        predictions[name] = pred
        rows.append({'model':name, 'mae_eur':mean_absolute_error(y_test,pred),
                     'rmse_eur':np.sqrt(mean_squared_error(y_test,pred)),
                     'r2':r2_score(y_test,pred)})
    return pd.DataFrame(rows), y_test.to_numpy(), predictions


def plot(metrics, actual, predictions):
    fig, ax = plt.subplots(figsize=(8,4.6))
    ax.bar(metrics['model'], metrics['mae_eur'])
    ax.set_ylabel('Mean absolute error (EUR)')
    ax.set_title('Held-out test set: model comparison')
    ax.bar_label(ax.containers[0], fmt='%.0f', padding=3)
    ax.set_ylim(0, metrics.mae_eur.max()*1.16)
    fig.tight_layout(); fig.savefig('model_comparison.png', dpi=150); plt.close(fig)
    pred = predictions['Random forest']
    low, high = min(actual.min(),pred.min()), max(actual.max(),pred.max())
    fig, ax = plt.subplots(figsize=(6,5.5))
    ax.scatter(actual, pred, s=12, alpha=.35)
    ax.plot([low,high],[low,high],'--', label='Perfect prediction')
    ax.set(xlabel='Actual synthetic price (EUR)',ylabel='Predicted price (EUR)',title='Random forest: actual vs. predicted')
    ax.legend(); fig.tight_layout(); fig.savefig('predictions.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.hist(actual-pred, bins=35); ax.axvline(0,linestyle='--',color='black')
    ax.set(xlabel='Actual minus predicted price (EUR)',ylabel='Count',title='Random forest: test residuals')
    fig.tight_layout(); fig.savefig('residuals.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    metrics, actual, predictions = evaluate(pd.read_csv('housing.csv'))
    metrics.to_csv('metrics.csv', index=False)
    plot(metrics, actual, predictions)
    print(metrics.to_string(index=False))
