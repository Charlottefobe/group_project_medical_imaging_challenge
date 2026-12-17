import pandas as pd
import numpy as np
from pathlib import Path

folder = Path('outputs/bootstrap_ensemble')
df = pd.read_csv(folder / 'bootstrap_scores.csv')
results = []
for model in ['CatBoost', 'EfficientNetV2']:
    delta = (df['ensemble'] - df[model]).dropna()
    n = len(delta)
    if n == 0:
        raise ValueError('No valid bootstrap differences')
    lo, hi = np.percentile(delta, [2.5, 97.5])
    p = min(1., 2 * min(((delta <= 0).sum()+1)/(n+1), ((delta >= 0).sum()+1)/(n+1)))
    results.append(dict(comparison=f'Ensemble vs {model}', n_resamples=n, ci95_low=lo, ci95_high=hi, p_value=p))
r = pd.DataFrame(results)
p = r.p_value.to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))
adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
r['p_holm'] = adjusted
r['significant'] = adjusted <= .05
print(r.to_string(index=False))
r.to_csv(folder / 'holm_results.csv', index=False)
print('Saved:', folder / 'holm_results.csv')
