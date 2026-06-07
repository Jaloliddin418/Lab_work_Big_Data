import pandas as pd
import numpy as np

np.random.seed(42)
n = 100_000

cities = ['Moscow', 'SPb', 'Kazan', 'Novosibirsk', 'Yekaterinburg']
categories = ['Electronics', 'Clothing', 'Food', 'Sports', 'Books']
genders = ['Male', 'Female']

df = pd.DataFrame({
    'age':        np.random.randint(18, 70, n),
    'income':     np.random.normal(60000, 20000, n).clip(10000, 200000).round(2),
    'score':      np.random.normal(500, 100, n).clip(200, 800).round(1),
    'purchases':  np.random.poisson(5, n),
    'avg_check':  np.random.exponential(2000, n).round(2),
    'city':       np.random.choice(cities, n),
    'category':   np.random.choice(categories, n),
    'gender':     np.random.choice(genders, n),
    'is_premium': np.random.choice([0, 1], n, p=[0.7, 0.3]),
})

df['total_spent'] = (df['purchases'] * df['avg_check']).round(2)
df.loc[np.random.choice(n, 3000, replace=False), 'income'] = np.nan
df.loc[np.random.choice(n, 1500, replace=False), 'score'] = np.nan

df.to_csv('sample_data.csv', index=False)
print(f'Generated {n} rows -> sample_data.csv')
print(df.head())
