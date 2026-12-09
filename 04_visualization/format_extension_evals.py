"""Build extension_evals_formatted_new.csv from eval_results/norms/*_eval.csv.

One row per (dataset, norm, model) using the L2-normalized results, which is
what the manuscript reports. Columns match the file the figures and app read.
Variable names are the norms files' own column names (e.g. aoa_mean).
Run from the repository root; writes both copies of the file.
"""
import glob, os
import pandas as pd

frames = []
for f in sorted(glob.glob('eval_results/norms/*_eval.csv')):
    lang = os.path.basename(f).split('_')[0]
    d = pd.read_csv(f)
    d = d[d['normalized']]
    parts = d['source'].str.split('_', expand=True)
    out = pd.DataFrame({
        'var': d['norm'], 'adjusted_r': d['adjusted r'],
        'adjusted_r_squared': d['adjusted r-squared'],
        'r_squared': d['r-squared'], 'r': d['r'],
        'language': lang, 'dim': parts[1].astype(int),
        'window': parts[2].astype(int), 'algo': parts[3],
        'dataset': d['dataset']})
    frames.append(out)
df = pd.concat(frames, ignore_index=True)
df.insert(0, 'Unnamed: 0', range(1, len(df) + 1))
for p in ['04_visualization/extension_evals_formatted_new.csv',
          '04_visualization/observable-app/src-data/extension_evals_formatted_new.csv']:
    df.to_csv(p, index=False)
print(len(df), 'rows;', df.dataset.nunique(), 'datasets;', df.language.nunique(), 'languages')
