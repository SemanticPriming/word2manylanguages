# Downloading Data and Trained Models

Everything the pipeline reads that's too large (or too numerous) to check into this repo, and where it goes:

1. [Raw corpus text](#1-raw-corpus-text-raw) → `raw/`
2. [Prebuilt trained models](#2-prebuilt-trained-models-models) → `models/`
3. [Frequency counts](#3-frequency-count-data-eval_inputscounts) → `eval_inputs/counts/`
4. [Extended psycholinguistic norms](#4-extended-norms-eval_inputsnorms) → `eval_inputs/norms/`
5. [Replication norms](#5-replication-norms-eval_inputsreplication) → `eval_inputs/replication/`

Each destination folder is checked in with just an Afrikaans (`af`)-scale worked example — real data for 1–4 (for 4, that's `Luniewska2016.csv`, the one LAB dataset with an Afrikaans column), nothing but a README for 5 (there's no Afrikaans data anywhere in subs2vec's replication set, real or synthetic) — see [`raw/README.md`](../raw/README.md) for the full rundown of what's checked in vs. gitignored across all these working folders.

## 1. Raw corpus text (`raw/`)

The OpenSubtitles and Wikipedia dumps that [`01_corpus_preprocessing/`](../01_corpus_preprocessing/) cleans are fetched by that stage's own `download()` function, not by anything in this folder — see [`01_corpus_preprocessing/README.md`](../01_corpus_preprocessing/README.md) for the full worked example. In short:

```python
import sys
sys.path.insert(0, '01_corpus_preprocessing')
import corpus_preprocessing as cp

cp.basedir = '.'
cp.download('wikipedia', 'af')   # -> raw/wikipedia-af.bz2
cp.download('subtitles', 'af')   # -> raw/subtitles-af.zip
```

## 2. Prebuilt trained models (`models/`)

Trained models (`{lang}_{dim}_{window}_{algo}_wxd.csv.bz2`) are too large to check into this repo — the full `models/` output across all 59 languages is ~2.9 TiB. Two ways to get them locally, into `../models/`:

### MinIO (lab-internal)

`minio_download.py` downloads from the lab's MinIO bucket. Requires credentials in `.env` at the repo root:

```
MINIO_ENDPOINT=<bare host, no scheme/path -- e.g. s3.example.cloud>
MINIO_ACCESS_KEY=...
MINIO_SECRET_KEY=...
MINIO_BUCKET=<bucket name>
```

> The MinIO web console and the S3 API it's proxying are usually different hosts even when they share credentials — copy the *console* URL's bucket name into `MINIO_BUCKET`, but don't use the console URL itself as `MINIO_ENDPOINT`.

```bash
set -a; source .env; set +a   # load credentials into the environment
pip install minio
python download/minio_download.py --object models/af_50_1_cbow_wxd.csv.bz2 --dest models/af_50_1_cbow_wxd.csv.bz2
python download/minio_download.py --prefix models/af_ --dest models/   # every af_ model in one go
```

### Zenodo (public archive)

Trained models are also permanently archived on Zenodo, one DOI per language (or several "part" DOIs for languages whose files didn't fit a single upload's size limit). `zenodo_download.py` resolves a language to its DOI(s) via `zenodo_dois.csv` and downloads directly — no credentials needed, these are public records.

Some individual models were themselves too large for a single Zenodo file and got split into `_part_aa`/`_part_ab`/... chunks within the record; `zenodo_download.py` downloads every chunk and reassembles them automatically, so you always end up with the real `{lang}_{dim}_{window}_{algo}_wxd.csv.bz2`, never raw chunks.

```bash
pip install requests
python download/zenodo_download.py --language af --dest models/
python download/zenodo_download.py --language af --dest models/ --pattern af_50_   # just the dim=50 configs
```

#### Where `zenodo_dois.csv` comes from

`source/dataset_list_source.pdf` is the source-of-truth DOI table (one row per language, multi-part languages listed as free text like "Part 1: ...\nPart 2: ..."). Hand-editing that into a spreadsheet is exactly what corrupted `../05_manuscript/dataset_list.xlsx` before — instead, regenerate both derived files straight from the PDF (this also queries the Zenodo API once per record to list actual file contents, so it makes ~100 HTTP requests and takes a few minutes):

```bash
pip install pdfplumber openpyxl requests
python download/build_dataset_list.py
```

This writes two views of the same data, both keyed on `(language, part, doi)`:
- `zenodo_dois.csv` — the detailed, machine-readable one, one row per **model file** (`language,part,file,doi`; large files that Zenodo forced to be chunked are collapsed back to their single logical filename — see [`zenodo_common.py`](zenodo_common.py))
- `../05_manuscript/dataset_list.xlsx` — the manuscript appendix's "DOIs for Word Embeddings" table, one row per `(language, part)` with a short `Included` summary (`language,part,included,doi`) instead of enumerating every file

Known data issues in the source PDF:
- **`es`** Part 2: the PDF lists the same DOI as Part 1 (`17450685`, a copy-paste error) — corrected in code via the `CORRECTIONS` dict in `build_dataset_list.py` (confirmed correct value: `17459793`)
- **`de`**: total file count shown as `60*` in the source (unexplained footnote) — left as-is, unresolved
- **`eo`**: dimension list shown as `...,500x` in the source (stray character) — left as-is, unresolved

If the source table changes (new language, more parts, another wrong DOI discovered), edit `source/dataset_list_source.pdf` and re-run `build_dataset_list.py`, adding a new `CORRECTIONS` entry if it's a specific-cell fix rather than a PDF update — don't hand-edit `zenodo_dois.csv` or `dataset_list.xlsx` directly.

## 3. Frequency count data (`eval_inputs/counts/`)

Word-frequency counts computed from van Paridon & Thompson's (2021) subtitle/Wikipedia corpora — used by `evaluation.py`'s `predict_counts` (Research Question 2, frequency prediction). `eval_inputs/counts/` ships with just the Afrikaans example (`af.subs.2018.tsv.zip` and `af.wiki.2018.tsv.zip`, small enough to keep tracked). Other languages' frequency data lives in the lab's MinIO bucket under `frequency_source/`, zip-compressed; `evaluation.py`'s `load_count_freqs` reads `.tsv.zip` transparently, so there's no need to unzip after downloading:

```bash
set -a; source .env; set +a
pip install minio
python download/minio_download.py --prefix frequency_source/dedup.bg --dest eval_inputs/counts/   # both dedup.bg. and dedup.bgwiki-meta. files
```

(This MinIO mirror isn't part of the DOI-archived deposits below — the original public source is van Paridon's own [subs2vec](https://github.com/jvparidon/subs2vec) project; the lab's MinIO bucket is a mirror of those counts, kept alongside the trained models for convenience.)

**Languages subs2vec never covered** (Japanese, Chinese, Thai — none of them use whitespace to separate words, so counting unigrams needs a real segmenter, not just a split) have no `frequency_source/` entry to download at all. For those, [`eval_inputs/build_counts_tokenized.py`](../eval_inputs/build_counts_tokenized.py) builds the same `{language}.subs.{version}.tsv.zip` / `{language}.wiki.2018.tsv.zip` pair locally, straight from `preprocessed/{subtitles,wikipedia}-{language}-pruned.zip` (Stage 1's deduplicated output — see [`01_corpus_preprocessing/README.md`](../01_corpus_preprocessing/README.md)):

```python
import sys
sys.path.insert(0, 'eval_inputs')
import build_counts_tokenized as bc

bc.basedir = '.'
bc.build_counts('ja')   # requires preprocessed/{subtitles,wikipedia}-ja-pruned.zip to already exist
```

`run_language_pipeline.ipynb`'s step 6 calls this same function for *every* language (not just the subs2vec-uncovered ones) — the project builds its own frequency baseline from its own cleaned corpus rather than trusting the external mirror, so `eval_inputs/counts/` accumulates one `{language}.subs.{version}.tsv.zip` + `{language}.wiki.2018.tsv.zip` pair per language processed.

### Publishing this project's own counts to Zenodo

Unlike the trained models (published per-language, immediately after each language finishes step 7 — see §2 above), the frequency counts are **not** published per language. Once you've built counts for however many languages you want (they pile up in `eval_inputs/counts/` as you run the pipeline), archive the whole directory to Zenodo as one bundled dataset — run manually, whenever you want, not from inside `run_language_pipeline.ipynb`:

```bash
pip install requests
python download/zenodo_upload.py --sync-counts --counts-dir eval_inputs/counts/ --dry-run   # review the plan first
python download/zenodo_upload.py --sync-counts --counts-dir eval_inputs/counts/             # actual upload
```

This publishes every `*.tsv.zip` currently in `eval_inputs/counts/` as one Zenodo record (or a few, if the file count ever exceeds Zenodo's 100-files-per-record limit — see `zenodo_upload.py`'s `sync_all_counts()`), carrying the same creators/ORCID/license/manuscript-link boilerplate as the model records (`REFERENCE_RECORD_ID` in `zenodo_upload.py`). Tracked in `zenodo_counts_dois.csv` (kept separate from `zenodo_dois.csv`, which is model-only) — commit that file afterward the same way `zenodo_dois.csv` gets committed in step 8b. Re-running this later, after more languages have been added, publishes a **new version** of the same record(s) rather than a duplicate — same "correction" semantics as the models' new-version path.

## 4. Extended norms (`eval_inputs/norms/`)

Psycholinguistic norm datasets from Buchanan, Valentine, & Maxwell's (2019) [**Linguistic Annotated Bibliography (LAB)**](https://doi.org/10.3758/s13428-018-1130-8) — used by `evaluation.py`'s `load_extended_norms`/`predict_norms` (Research Question 3, extended norm prediction beyond the original subs2vec replication set). `eval_inputs/norms/` ships with only `Luniewska2016.csv` for exercising this code path (the one LAB dataset with an Afrikaans column) — the rest of the per-dataset files (`Riegel2015.csv`, `Torrance2018.csv`, `Alario1999.csv`, etc., ~300 files, one per cited study) are published as release assets on the [`SemanticPriming/semanticprimeR`](https://github.com/SemanticPriming/semanticprimeR) repo, release [`v0.0.1` ("LAB-data")](https://github.com/SemanticPriming/semanticprimeR/releases/tag/v0.0.1).

`eval_inputs/datasets_norms.csv` is the full catalog `load_extended_norms` reads: one row per `(dataset, language, variable)`, already filtered to the mean-valued columns for the constructs the pipeline predicts (valence, arousal, dominance, concreteness, familiarity, imageability, aoa, emotion, sensory) and mapped to those normalized names — see [`eval_inputs/build_datasets_norms.py`](../eval_inputs/build_datasets_norms.py) for how it's generated and re-run it after adding new dataset files. Download with the [GitHub CLI](https://cli.github.com/):

```bash
# every dataset (~300 files, all languages)
gh release download v0.0.1 --repo SemanticPriming/semanticprimeR --dir eval_inputs/norms/

# just the files needed for one language -- look them up in datasets_norms.csv first
awk -F, -v lang=german '$2==lang || index($2,"|"lang) || index($2,lang"|") {print $1}' \
  eval_inputs/datasets_norms.csv | sort -u
gh release download v0.0.1 --repo SemanticPriming/semanticprimeR --dir eval_inputs/norms/ \
  --pattern 'Riegel2015.csv' --pattern 'Russell1970.csv' --pattern 'Schauenburg2015.csv'
```

`--skip-existing` avoids re-downloading files you already have.

**Then replace `Alyahya2015.csv`.** The `v0.0.1` copy has scrambled Arabic words, so nothing matches the model vocabulary. Run this after any download from `v0.0.1` to restore the good file from `data-v1.3`:

```bash
gh release download data-v1.3 --repo SemanticPriming/semanticprimeR --dir eval_inputs/norms/ --pattern 'Alyahya2015.csv' --clobber
```

## 5. Replication norms (`eval_inputs/replication/`)

The lexical norm datasets van Paridon & Thompson (2021) used to evaluate subs2vec — used by `evaluation.py`'s `load_replication_norms`/`predict_norms` (Research Question 1, the direct replication of their evaluation). `eval_inputs/replication/` ships with only a synthetic `af-fake-2025.tsv` for exercising this code path — the real files live in the [`jvparidon/subs2vec`](https://github.com/jvparidon/subs2vec) repo, under `subs2vec/datasets/norms/`, one file per `{language}-{author}-{year}.tsv` (e.g. `en-kuperman-2012.tsv`) — the same naming convention the synthetic example follows.

GitHub doesn't offer per-folder downloads, so pull just that subfolder with a sparse, blobless clone rather than the whole repo:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/jvparidon/subs2vec.git /tmp/subs2vec
git -C /tmp/subs2vec sparse-checkout set subs2vec/datasets/norms

cp /tmp/subs2vec/subs2vec/datasets/norms/en-*.tsv eval_inputs/replication/   # just English
cp /tmp/subs2vec/subs2vec/datasets/norms/*.tsv eval_inputs/replication/      # every language subs2vec covers
rm -rf /tmp/subs2vec
```

`load_replication_norms(lang)` picks up any file in `eval_inputs/replication/` whose name starts with `lang`, so there's nothing further to wire up beyond copying the files in.
