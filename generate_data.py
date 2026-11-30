"""Generate synthetic property data; no real market or personal data."""
import numpy as np
import pandas as pd


def generate(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    area = rng.uniform(35, 220, n).round(1)
    rooms = np.clip(np.round(area / 32 + rng.normal(0, .7, n)), 1, 8).astype(int)
    age = rng.integers(0, 100, n)
    distance = rng.uniform(.3, 25, n).round(1)
    condition = rng.choice(['basic', 'good', 'renovated'], n, p=[.25,.5,.25])
    bonus = pd.Series(condition).map({'basic':0,'good':18000,'renovated':45000}).to_numpy()
    price = (55000 + 2350*area + 6500*rooms - 850*age
             + 95000*np.exp(-distance/7) + bonus + 1.8*area**2
             + rng.normal(0, 24000, n))
    return pd.DataFrame({'area_m2':area,'rooms':rooms,'age_years':age,
                         'distance_km':distance,'condition':condition,
                         'price_eur':np.maximum(price, 35000).round(2)})

if __name__ == '__main__':
    generate().to_csv('housing.csv', index=False)
