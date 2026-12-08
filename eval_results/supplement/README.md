# Low-matched norm columns (supplement)

`low_matched_norms.csv` holds results for rating columns where fewer than 100
words had both a rating and a vector (Alyahya2015, Rami2022, Benjafield1989,
Soares2012). Ridge regression on so few words is unreliable, so these are kept
out of the main results in `eval_results/norms/` and are reported here only.
Same columns as the main files, plus `language` and `matched_words`.

`evaluation.py` skips such columns (`MIN_MATCHED_WORDS = 100`), so a rerun will
not put them back into the main files.
