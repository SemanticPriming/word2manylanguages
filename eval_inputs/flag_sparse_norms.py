"""List catalog rows whose rating column is mostly empty in the dataset itself.

Writes sparse_norms.csv: for each (dataset, language, variable_original) the
number of rows, how many have a value, and the share filled. Rows under
THRESHOLD are flagged. Low coverage in eval_results for these is a property of
the file (often a column filled from a different paper), not a word-matching
problem.
"""
import pandas as pd
THRESHOLD = 0.5
cat = pd.read_csv('datasets_norms.csv')
out = []
for (ds, col), g in cat.groupby(['dataset', 'variable_original']):
    d = pd.read_csv(f'norms/{ds}', encoding='utf-8', low_memory=False)
    if col not in d: continue
    n = len(d); k = int(pd.to_numeric(d[col], errors='coerce').notna().sum())
    out.append(dict(dataset=ds, variable_original=col, languages=';'.join(sorted(g.language.dropna().unique())),
                    rows=n, rated=k, share_rated=round(k / n, 3), flag=k / n < THRESHOLD))
r = pd.DataFrame(out).sort_values('share_rated')
r.to_csv('sparse_norms.csv', index=False)
print(r.flag.sum(), 'flagged of', len(r))
print(r[r.flag].head(25).to_string(index=False))
