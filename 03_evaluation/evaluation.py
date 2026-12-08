# Libraries
import bz2
import numpy as np
import os
import pandas as pd
import sklearn.linear_model
import sklearn.model_selection
import sklearn.utils
import unicodedata
from unidecode import unidecode


# Define directories
modeldir = 'models'
evaldir = 'eval_results'
datasetsdir = "eval_inputs"
countdir = "counts"
normsdir = "norms"
replicationdir = "replication"
normscatalog = "datasets_norms.csv"

dimension_list = [50,100,200,300,500]
window_list = [1,2,3,4,5,6]
algo_list = ['cbow','sg']

# Load one trained model at a time 
def load_model(lang, dim, win, alg):
    """
    Loads a single trained word-by-dimension model file. Transparently reads
    either a plain .csv or a bz2-compressed .csv.bz2 (as downloaded from
    storage) without decompressing to disk first.
    Returns (words, vectors) as numpy arrays, or (None, None) if this
    dim/window/algorithm combination was never trained.
    """
    base_file_name = f'{lang}_{dim}_{win}_{alg}'
    plain_path = os.path.join(basedir, modeldir, f'{base_file_name}_wxd.csv')
    compressed_path = plain_path + '.bz2'

    if os.path.exists(plain_path):
        opener, input_path = open, plain_path
    elif os.path.exists(compressed_path):
        opener, input_path = bz2.open, compressed_path
    else:
        print(f'Model {base_file_name} not found, skipping.')
        return None, None

    with opener(input_path, 'rt', encoding='utf-8') as vecfile:
        # skip header
        next(vecfile)
        # initialize arrays
        vectors = np.zeros((10000000, dim))
        words = np.empty(10000000, dtype=object)
        i = -1
        for i, line in enumerate(vecfile):
            # Limit to 10 million, although it looks like 7.5 million is the largest
            if i >= 10000000:
                break
            rowentries = line.rstrip('\n').split(',')
            words[i] = rowentries[0].casefold()
            vectors[i] = rowentries[1:dim + 1]

        # truncate empty part of arrays, if necessary
        vectors = vectors[:i + 1]
        words = words[:i + 1]

    # the training corpus isn't casefolded, so words that only differ in
    # case (e.g. "Apple"/"apple") get separate vectors here; since words[]
    # above is already casefolded, those collapse to duplicate entries,
    # which would otherwise multiply rows on the join in predict(). Average
    # each casefolded word's vectors down to one row.
    if len(words) != len(set(words)):
        deduped = pd.DataFrame(vectors, index=words).groupby(level=0).mean()
        words = deduped.index.to_numpy()
        vectors = deduped.to_numpy()

    return words, vectors

def normalize_vectors(vectors):
    """L2-normalizes each word's vector to unit length."""
    return vectors / np.linalg.norm(vectors, axis=1).reshape(-1, 1)

# Columns with fewer rated words than this are not evaluated (too few for
# 5-fold cross-validation to mean anything).
MIN_RATED_WORDS = 100
# Likewise for words that have both a rating and a vector; columns below this
# are reported in eval_results/supplement instead.
MIN_MATCHED_WORDS = 100

# Shared ridge regression prediction
def predict(vectors, targets, alpha=1.0, label_col='norm', fallback_index=None):
    """
    Ridge regression function to use the embeddings to predict target values
    (psycholinguistic norms, replication norms, or frequency counts).
    `fallback_index` (currently only set for counts, see load_count_freqs) is
    an alternate, Unicode-transliterated key tried only for words that don't
    match `vectors` under `targets`'s own index, so a lossy fallback form
    never displaces a real, direct match.
    """
    cols = targets.columns.values
    df = targets.join(vectors, how='inner')

    if fallback_index is not None:
        unmatched = ~targets.index.isin(df.index)
        if unmatched.any():
            fallback_targets = targets[unmatched].copy()
            fallback_targets.index = fallback_index[unmatched]
            # An unmatched word's transliterated fallback key can coincide
            # with a DIFFERENT word that already matched directly (e.g.
            # unmatched 'café' -> fallback 'cafe', while some other word
            # already matched 'cafe' directly) -- exclude those so the same
            # vector row doesn't end up attached twice under one key with
            # two different, contradictory target values.
            fallback_targets = fallback_targets[~fallback_targets.index.isin(df.index)]
            fallback_df = fallback_targets.join(vectors, how='inner')
            if len(fallback_df) > 0:
                df = pd.concat([df, fallback_df])

    # compensate for missing ys somehow
    total = len(targets)
    missing = len(targets) - len(df)
    print(f'missing vectors for {missing} out of {total} words')
    df = sklearn.utils.shuffle(df)  # shuffle is important for unbiased results on ordered datasets!

    model = sklearn.linear_model.Ridge(alpha=alpha)  # use ridge regression models
    n_splits = 5
    cv = sklearn.model_selection.RepeatedKFold(n_splits=n_splits, n_repeats=10)

    # compute crossvalidated prediction scores
    scores = []
    for col in cols:
        # set dependent variable and calculate 10-fold mean fit/predict scores
        df_subset = df.loc[:, vectors.columns.values]  # use .loc[] so copy is created and no setting with copy warning is issued
        # some norms files mark missing values with non-numeric placeholders
        # (e.g. '.', '…..') that aren't caught by na_values at load time;
        # coerce to numeric here so those become NaN and get dropped below
        df_subset[col] = pd.to_numeric(df[col], errors='coerce')
        df_subset = df_subset.dropna()  # drop NaNs for this specific y
        # Words the file itself has a value for. Cells the file leaves empty
        # (often a column filled from a different study) say nothing about
        # the vectors, so they are NOT counted against the model: the
        # penalty below is matched/rated, not matched/all rows.
        rated = int(pd.to_numeric(targets[col], errors='coerce').notna().sum())
        if rated < MIN_RATED_WORDS:
            print(f'skipping {col}: the file has only {rated} rated words, need at least {MIN_RATED_WORDS}')
            continue
        if len(df_subset) < n_splits:
            # RepeatedKFold needs at least n_splits samples; some norm/replication
            # columns have very few non-missing values once joined to a language's
            # vocabulary, so skip rather than let cross_val_score raise
            print(f'skipping {col}: only {len(df_subset)} words have both a vector and a value, need at least {n_splits}')
            continue
        if len(df_subset) < MIN_MATCHED_WORDS:
            print(f'skipping {col}: only {len(df_subset)} words have both a vector and a value, need at least {MIN_MATCHED_WORDS}')
            continue
        # Penalty = share of this column's rated words that have a vector.
        penalty = len(df_subset) / rated
        x = df_subset[vectors.columns.values]
        y = df_subset[col]
        cv_scores = sklearn.model_selection.cross_val_score(model, x, y, cv=cv)
        median_score = np.median(cv_scores)
        penalized_score = median_score * penalty
        ars = np.sqrt(penalized_score) if penalized_score > 0 else 0
        rs = np.sqrt(median_score) if median_score > 0 else 0
        scores.append({
            label_col: col,
            'adjusted r': ars,
            'adjusted r-squared': penalized_score,
            'r-squared': median_score,
            'r': rs
        })
    # keep the columns even when every column was skipped, so append_scores
    # doesn't fail on an empty frame
    return pd.DataFrame(scores, columns=[label_col, 'adjusted r', 'adjusted r-squared', 'r-squared', 'r'])

def predict_norms(vectors, norms, alpha=1.0):
    return predict(vectors, norms, alpha, label_col='norm')

def predict_counts(vectors, freqs, alpha=1.0):
    return predict(vectors, freqs, alpha, label_col='var', fallback_index=freqs.attrs.get('fallback_index'))

# Load ground-truth evaluation datasets once per language
def load_replication_norms(lang):
    """Loads every replication norms file for this language once."""
    norms_path = os.path.join(basedir, datasetsdir, replicationdir)
    loaded = []
    for norms_fname in os.listdir(norms_path):
        if norms_fname.startswith(lang):
            norms = pd.read_csv(os.path.join(norms_path, norms_fname), sep='\t', comment='#')
            norms = norms.set_index('word')
            # lowercase to match load_model's casefolded vector words, so the
            # join in predict() doesn't silently drop case-mismatched rows
            norms.index = norms.index.str.casefold()
            loaded.append((norms_fname, norms))
    return loaded

# Map two-letter language code to language name.  Some data files have "word",
# and others have "word_{language}" so we need to try both.
code2lang = {'af':'afrikaans',
             'ar':'arabic',
             'bg':'bulgarian',
             'bn':'bengali',
             'br':'breton',
             'bs':'bosnian',
             'ca':'catalan',
             'cs':'czech',
             'da':'danish',
             'de':'german',
             'el':'greek',
             'en':'english',
             'eo':'esperanto',
             'es':'spanish',
             'et':'estonian',
             'eu':'basque',
             'fa':'farsi',
             'fi':'finnish',
             'fr':'french',
             'gl':'galician',
             'he':'hebrew',
             'hi':'hindi',
             'hr':'croatian',
             'hu':'hungarian',
             'hy':'armenian',
             'id':'indonesian',
             'is':'icelandic',
             'it':'italian',
             'ja':'japanese',
             'ka':'georgian',
             'kk':'kazakh',
             'ko':'korean',
             'lt':'lithuanian',
             'lv':'latvian',
             'mk':'macedonian',
             'ml':'malayalam',
             'ms':'malay',
             'nl':'dutch',
             'no':'norwegian',
             'pl':'polish',
             'pt':'portuguese',
             'ro':'romanian',
             'ru':'russian',
             'si':'sinhalese',
             'sk':'slovak',
             'sl':'slovenian',
             'sq':'albanian',
             'sr':'serbian',
             'sv':'swedish',
             'ta':'tamil',
             'te':'telugu',
             'th':'thai',
             'tl':'tagalog',
             'tr':'turkish',
             'tw':'taiwanese',
             'uk':'ukrainian',
             'ur':'urdu',
             'vi':'vietnamese',
             'zh':'chinese'}

# A few code2lang names don't match the literal language tokens found in
# eval_inputs/datasets_norms.csv's `language` column (built from each
# dataset's word_{language} column name, spelled as that paper's authors
# wrote it) -- these are the mismatches that actually occur in the data.
lang_aliases = {
    'farsi': {'farsi', 'persian'},
    'chinese': {'chinese', 'chinese_simplified', 'chinese_traditional'},
}

# Norms files are UTF-8, optionally with a BOM (utf-8-sig strips that
# transparently, and reads identically to plain utf-8 when there's no BOM).
# Add a file here only if it is saved in some other encoding.
norms_encoding_overrides = {}

# A few (lang, dataset) pairs have word column(s) that don't match any of
# load_extended_norms()'s generic 'word'/'word_{language}'[_simple/_uk]
# guesses -- confirmed by inspecting each file's header directly. Each
# candidate is (wordcol, label, col_suffix):
#   - label: None for a file with only one usable word column (used as-is);
#     a short string when a file has multiple independent word lists worth
#     evaluating separately (appended to the dataset name so results stay
#     distinguishable, e.g. Boukadi2016.csv:intended vs. :modal).
#   - col_suffix: None to use every catalog-selected column for this file
#     (the normal case: one word list, several measures over the same
#     words); a suffix string when a file's independent word lists each
#     pair with their own disjoint measure columns (Smolka2018's prime/
#     target word lists have separate aoa_mean_prime/aoa_mean_target
#     columns -- pairing the prime word list with target-suffixed columns,
#     or vice versa, would silently join the wrong words to the wrong
#     values) -- only columns ending in this suffix are kept for that
#     candidate.
word_column_overrides = {
    # word_arabic_moroccan is encoded with Arabic Presentation Forms-B
    # codepoints (U+FB50-FEFF isolated/contextual glyph shapes -- likely
    # from a PDF/font copy-paste) instead of the standard Arabic block
    # (U+0600-06FF) that embedding vocabularies use. These render
    # identically but are different codepoints, so this used to produce
    # zero overlap; load_extended_norms's NFKC normalization now converts
    # them back to standard-form Arabic before matching.
    # Alyahya2015's *_synonym measures rate the word in word_arabic_synonym,
    # not word_arabic -- keep them from being joined to the primary words.
    # (Only 15 synonyms, too few to evaluate as a separate list.)
    ('ar', 'Alyahya2015.csv'): [('word_arabic', None, '_mean')],
    ('ar', 'Rami2022.csv'): [('word_arabic_moroccan', None, None)],
    ('ar', 'Boukadi2016.csv'): [
        ('word_arabic_intended', 'intended', None),
        ('word_arabic_modal', 'modal', None),
    ],
    # Citron2016.csv's only word column is word_idiom_german -- deliberately
    # left unmapped (not skipped by mistake): these are multi-word idioms,
    # not single words, so they don't belong in this single-word embedding
    # evaluation regardless of column-name resolution.
    #
    # Bonin2021.csv's word_french column is entirely compound nouns/idioms
    # (e.g. 'abaisse-langue', 'arc-en-ciel', 'accusé de réception') --
    # deliberately left unmapped for the same reason as Citron2016 above.
    # Corpus tokenization splits on both hyphens and spaces, so the model
    # vocabulary never contains these as single tokens ('abaisse-langue'
    # only ever appears as separate 'abaisse'/'langue' entries) -- 0/506
    # words would match regardless of language or column-name resolution.
    #
    # Tabossi2011.csv's only word column is word_italian_idiom -- deliberately
    # left unmapped for the same reason as Citron2016 above: multi-word
    # idioms, not single words.
    #
    # DellAcqua2000_2.csv's only word column is word_italian -- the catalog
    # also registers this file under language='french' (familiar_mean_french/
    # aoa_mean_french), but those columns are French RATERS' judgments of the
    # same Italian words, not ratings of French words -- there is no
    # word_french column, so 'fr' can never be mapped here regardless of
    # column-name resolution. Left unmapped deliberately.
    #
    # Primarily French/Polish stimulus sets; only their German-translation
    # column is usable for lang='de'.
    ('de', 'Quadflieg2014.csv'): [('translate_word_german', None, None)],
    ('de', 'Riegel2015.csv'): [('translate_word_german', None, None)],
    ('de', 'Smolka2018.csv'): [
        ('word_german_prime', 'prime', '_prime'),
        ('word_german_target', 'target', '_target'),
    ],
    # word_english_loanword holds actual English words borrowed into
    # Croatian; word_croatian_* are their three Croatian-side variants
    # (rated in/out of context, and as an adapted spelling) -- each catalog
    # value column is already suffixed to match exactly one of these, same
    # pattern as Boukadi2016 above.
    ('en', 'Bogunovic2024.csv'): [('word_english_loanword', None, None)],
    ('hr', 'Bogunovic2024.csv'): [
        ('word_croatian_incontext', 'incontext', '_croatian_incontext'),
        ('word_croatian_outcontext', 'outcontext', '_croatian_outcontext'),
        ('word_croatian_adaptedform', 'adaptedform', '_croatian_adaptedform'),
    ],
    # word_english_acronym holds single-token acronyms (e.g. 'nato', 'radar');
    # Izura2012's word_english_phrase is each acronym's multi-word expansion
    # (a gloss, not a rated word) -- excluded for the same reason as
    # translate_word_* columns.
    ('en', 'Bonin2015.csv'): [('word_english_acronym', None, None)],
    ('en', 'Izura2012.csv'): [('word_english_acronym', None, None)],
    # word_hebrew_modal_l1 / word_modal_l2 are two Hebrew word lists: naming
    # responses from L1 Hebrew speakers and from native Arabic speakers using
    # Hebrew as their L2. Each catalog column is suffixed to match one of them.
    ('he', 'Hirosh2025.csv'): [
        ('word_hebrew_modal_l1', 'l1', '_l1'),
        ('word_modal_l2', 'l2', '_l2'),
    ],
    # word_english_us / word_english_gb are two spellings of the same
    # picture-naming items (e.g. 'airplane'/'aeroplane') sharing one
    # unsuffixed set of measure columns -- same shared-columns pattern as
    # Boukadi2016's intended/modal split above.
    ('en', 'Johnston2010.csv'): [
        ('word_english_us', 'us', None),
        ('word_english_gb', 'gb', None),
    ],
    # word_english_concept is the picture-naming target (single word);
    # word_english_feature is a generated feature description (frequently
    # multi-word, e.g. 'is_used_for_flying') with many rows per concept --
    # not a word list at all, so left unmapped.
    ('en', 'McRae2005.csv'): [('word_english_concept', None, None)],
    ('en', 'Siew2025.csv'): [('word_english_singapore', None, None)],
    # Header has a stray leading space on every column name
    # (', word_english_name, count, ...'); skipinitialspace=True above
    # strips it, but the resolved name still needs the '_name' suffix
    # spelled out explicitly.
    ('en', 'Zechmeister1975.csv'): [('word_english_name', None, None)],
    # filename_english is an image filename, not a word; the real word list
    # is word_french_modal_name (naming-task responses -- occasionally a
    # multi-word phrase like 'billet de 50$', which simply won't match the
    # single-token model vocabulary, same as any other unmatched word).
    ('fr', 'Brodeur2012.csv'): [('word_french_modal_name', None, None)],
    # word_japanese_katana is the native-script naming response (matches the
    # corpus vocabulary's script); word_japanese_romanized is a romanized
    # transliteration of the same word, not a separate word list.
    ('ja', 'Nishimoto2012.csv'): [('word_japanese_katana', None, None)],
    # Clarke2018 has the same intended/modal split as Boukadi2016's Arabic
    # columns above, but word_thai_intended is left out deliberately: it has
    # only 55 distinct words and few of them match, so its scores aren't
    # informative.
    ('th', 'Clarke2018.csv'): [('word_thai_modal', 'modal', None)],
    # word_polish_cue is the picture/task prompt; the measures (aoa_mean
    # etc.) vary across a cue's multiple word_polish_response rows, so
    # they're rated on the response actually produced, not the cue.
    ('pl', 'Wolna2023.csv'): [('word_polish_response', None, None)],
}

# (lang, dataset) pairs whose words carry Arabic vowel marks and/or a '*' flag.
# For these only, the marks are stripped from both the norm words and the model
# vocabulary before matching; the source files are left as published. Removed
# after NFKC: U+064B-U+065F, U+0670, U+0640 (tatweel), U+200C-U+200F
# (zero-width and direction marks) and '*'.
strip_marks_datasets = {('ar', 'Boukadi2016.csv'), ('ar', 'Khwaileh2018.csv')}
arabic_marks_pattern = '[\u064b-\u065f\u0670\u0640\u200c-\u200f*]'

def strip_arabic_marks(words):
    """NFKC-normalizes a pandas Index of words and removes Arabic marks."""
    return words.str.normalize('NFKC').str.replace(arabic_marks_pattern, '', regex=True).str.strip()

def strip_vocab_marks(wordsXdims):
    """
    Applies strip_arabic_marks() to a model vocabulary. Words that become
    identical are averaged into one vector, as load_model() does for words
    that differ only by case.
    """
    stripped = wordsXdims.set_axis(strip_arabic_marks(wordsXdims.index))
    stripped = stripped[stripped.index != '']
    shared = stripped.index.duplicated(keep=False)
    return pd.concat([stripped[~shared], stripped[shared].groupby(level=0).mean()])

# (lang, dataset) pairs where one word legitimately appears on several rows, so
# the rows are averaged instead of keeping only the first.
average_repeated_words = {('no', 'Lind2015.csv'), ('pt', 'Soares2012.csv')}
# Datasets whose words carry a trailing stimulus-variant number (rosnar1,
# rosnar2). The digits are removed; the variants then count as one word and
# are averaged via average_repeated_words.
strip_trailing_digits = {('pt', 'Soares2012.csv')}

def load_extended_norms(lang):
    """
    Loads and resolves the word column for every extended norms file that
    has at least one target-construct mean column for this language, using
    the pre-built catalog at eval_inputs/datasets_norms.csv (see
    eval_inputs/build_datasets_norms.py) to know which file/column pairs to
    read. The catalog is already filtered to mean-valued columns for the
    constructs we predict (valence, arousal, dominance, concreteness,
    familiarity, imageability, aoa, emotion, sensory), so no further column
    filtering is needed here.
    """
    catalogpath = os.path.join(basedir, datasetsdir, normscatalog)
    catalog = pd.read_csv(catalogpath)
    langname = code2lang[lang]
    accepted = lang_aliases.get(langname, {langname})
    match = catalog[catalog['language'].fillna('').apply(
        lambda cell: bool(accepted & set(cell.split('|'))))]
    if len(match) == 0:
        return []

    loaded = []
    for langfile, group in match.groupby('dataset'):
        datapath = os.path.join(basedir, datasetsdir, normsdir, langfile)
        try:
            encoding = norms_encoding_overrides.get(langfile, 'utf-8-sig')
            norms = pd.read_csv(datapath, sep=',', comment='#', na_values=['-', '–'],
                                 encoding=encoding, skipinitialspace=True)

            check = norms.columns

            # Get the column(s) that have the words in them. Usually just
            # one candidate: 'word', or 'word_{language_name}' (with a few
            # generic suffix/lang-specific fallbacks); word_column_overrides
            # covers the handful of files that need something else entirely.
            if (lang, langfile) in word_column_overrides:
                candidates = word_column_overrides[(lang, langfile)]
            elif 'word' in check:
                candidates = [('word', None, None)]
            else:
                wordcol = 'word_' + langname
                if wordcol not in check:
                    if wordcol + '_simple' in check:
                        wordcol = wordcol + '_simple'
                    elif wordcol + '_uk' in check:
                        wordcol = wordcol + '_uk'
                    elif lang == 'fa' and 'word_persian' in check:
                        wordcol = 'word_persian'
                    elif lang == 'zh':
                        for candidate in ('word_chinese_simplified', 'word_chinese_traditional'):
                            if candidate in check:
                                wordcol = candidate
                                break
                candidates = [(wordcol, None, None)]

            # Catalog already tells us exactly which mean columns this
            # dataset/language pair has -- just select them.
            all_cols = [c for c in dict.fromkeys(group['variable_original']) if c in check]

            for wordcol, label, col_suffix in candidates:
                cols = [c for c in all_cols if c.endswith(col_suffix)] if col_suffix else all_cols
                if wordcol not in check or not cols:
                    # Unlike every other skip path in this file (load_model,
                    # load_count_freqs), this used to continue with no printed
                    # trace at all -- a catalog-matched language/file pair could
                    # silently vanish from evaluation entirely, with nothing in
                    # the output to show it was ever expected to contribute.
                    reason = f"no usable word column (tried '{wordcol}')" if wordcol not in check else "no matching value columns"
                    print(f'Skipping {langfile} for {lang}: {reason}.')
                    continue

                variant = norms[[wordcol] + cols].copy()
                # Some files (e.g. McRae2005's concept/feature norms) repeat
                # the same word across many rows with an identical value on
                # this column (one row per elicited feature, not per word) --
                # joining on that index as-is would attach the same vector to
                # every repeat, giving that one word many times the weight of
                # a single-occurrence word in cross-validation. Keep only the
                # first occurrence per word.
                average = (lang, langfile) in average_repeated_words
                # Some files pad words with spaces ('agenda '), which would never
                # match; trim before deduplicating so padded and unpadded
                # spellings count as the same word.
                variant[wordcol] = variant[wordcol].map(
                    lambda w: (w.strip() or None) if isinstance(w, str) else w)
                variant.dropna(subset=[wordcol], inplace=True)  # rows with no word
                if not average:
                    variant.drop_duplicates(subset=[wordcol], inplace=True)
                variant.set_index(wordcol, inplace=True)
                # NFKC-normalize before casefolding: some source files (e.g.
                # Rami2022.csv's Arabic) encode words with compatibility
                # codepoints -- Presentation Forms glyph variants that render
                # identically to standard letters but are distinct
                # codepoints -- which would otherwise never match the model
                # vocabulary's standard-form words. NFKC is a no-op for
                # already-standard text, so this doesn't affect other files.
                # Then lowercase to match load_model's casefolded vector
                # words, so the join in predict() doesn't silently drop
                # case-mismatched rows.
                variant.index = variant.index.str.normalize('NFKC').str.casefold()
                if (lang, langfile) in strip_marks_datasets:
                    variant.index = strip_arabic_marks(variant.index)
                    # spellings that differed only by marks are now one word
                    variant = variant[~variant.index.duplicated()]
                if (lang, langfile) in strip_trailing_digits:
                    variant.index = variant.index.str.replace(r'\d+$', '', regex=True)
                if average:
                    variant = variant.apply(pd.to_numeric, errors='coerce').groupby(level=0).mean()
                variant_name = f'{langfile}:{label}' if label else langfile
                loaded.append((variant_name, variant))

        except Exception as ex:
            print("Error loading " + langfile)
            print(f"An exception of type {type(ex).__name__} occurred loading {langfile}. Arguments:\n{ex.args!r}")
    return loaded

def load_count_freqs(lang, version='2018'):
    """
    Loads and cleans both frequency-count datasets for this language once.
    Transparently reads either a plain .tsv or a zip-compressed .tsv.zip (as
    downloaded from storage) without decompressing to disk first.

    `lang` is the bare two-letter code. `version` ('2018' or '2024') selects
    the subtitles-side file, e.g. 'en.subs.2024.tsv'; the wikipedia-side
    file is always tagged 2018 regardless of `version`, since Wikipedia has
    no dated-vintage concept and is shared/reused across corpus versions
    (see corpus_preprocessing.py's version param).
    """
    datasetspath = os.path.join(basedir, datasetsdir, countdir)
    flist = [f'{lang}.subs.{version}.tsv', f'{lang}.wiki.2018.tsv']

    loaded = []
    for langfile in flist:
        plain_path = os.path.join(datasetspath, langfile)
        compressed_path = plain_path + '.zip'
        if os.path.exists(plain_path):
            datapath = plain_path
        elif os.path.exists(compressed_path):
            datapath = compressed_path
        else:
            print(f'Counts file {langfile} not found, skipping.')
            continue
        freqs = pd.read_csv(datapath, sep='\t', comment='#', na_values=['-', '–'])
        freqs.set_index('unigram', inplace=True)

        # lowercase to match load_model's casefolded vector words, so the
        # join in predict() doesn't silently drop case-mismatched rows.
        # Corpus preprocessing never transliterates, so the model vocabulary
        # keeps whatever script/diacritics the source text used -- matching
        # on the untouched word first (rather than an always-transliterated
        # one) is what actually lines up with it.
        freqs_index = list(freqs.index.values)
        for i in range(len(freqs_index)):
            if isinstance(freqs_index[i], str):
                freqs_index[i] = freqs_index[i].casefold()
        freqs.index = freqs_index

        # Case-variant duplicates (e.g. "Apple"/"apple") collapse onto the
        # same casefolded key -- raw corpus counts routinely contain both.
        # load_model() guards the equivalent collision for vectors (by
        # averaging); here the right merge is SUM, not mean: these are
        # independent occurrence tallies of what's really one word, not
        # competing estimates of one value. Without this, predict()'s join
        # would attach the same (deduped) vector row to multiple duplicate-
        # keyed count rows carrying different, un-summed frequencies --
        # feeding the regression contradictory (x, y) pairs for one word.
        if len(freqs_index) != len(set(freqs_index)):
            freqs = freqs.groupby(level=0).sum()
            freqs_index = list(freqs.index.values)

        # Unicode-normalize + transliterate as a *fallback* key only, tried
        # in predict() solely for words that don't match directly. Applying
        # this unconditionally used to actively destroy matches for
        # non-Latin-script languages (e.g. Bengali words in native script
        # transliterated to a romanization the model vocabulary never
        # contains), while still occasionally rescuing a genuinely
        # differently-encoded word for other languages.
        fallback_index = []
        for word in freqs_index:
            if isinstance(word, str):
                fallback = unidecode(unicodedata.normalize("NFKD", word)).strip().casefold()
            else:
                fallback = word
            fallback_index.append(fallback)
        freqs.attrs['fallback_index'] = pd.Index(fallback_index)

        loaded.append((langfile, freqs))
    return loaded

##### evaluate one already-loaded model against one already-loaded dataset group #####
def evaluate_replication(wordsXdims, replication_norms, alpha=1.0):
    """Replicates the original van Paridon & Thompson norm predictions using ridge regression."""
    scores = []
    for norms_fname, norms in replication_norms:
        print(f'predicting norms from {norms_fname}')
        score = predict_norms(wordsXdims, norms, alpha)
        # NOT 'source' -- evaluate_language() sets that to the model config
        # name (base_file_name) below, which would silently clobber this per-
        # file value if it used the same column. 'dataset' matches the column
        # evaluate_norms()/evaluate_counts() already use for the same purpose
        # (which model's 'source' column) doesn't collide with (which file's
        # 'dataset' column) -- so replication results, unlike norms/counts,
        # were losing which of a language's multiple replication files each
        # row actually came from.
        score['dataset'] = norms_fname
        scores.append(score)
    if len(scores) > 0:
        return pd.concat(scores)
    return None

def evaluate_norms(wordsXdims, extended_norms, alpha=1.0):
    """Predicts extended psycholinguistic norms datasets (valence, AoA, concreteness, etc.)."""
    scores = []
    for langfile, norms in extended_norms:
        print('Evaluating ' + langfile)
        score = predict_norms(wordsXdims, norms, alpha)
        score['dataset'] = langfile
        scores.append(score)
    if len(scores) > 0:
        return pd.concat(scores)
    return None

def evaluate_counts(wordsXdims, count_freqs, alpha=1.0):
    """Predicts word frequency counts."""
    scores = []
    for langfile, freqs in count_freqs:
        print('Evaluating ' + langfile)
        score = predict_counts(wordsXdims, freqs, alpha)
        score['dataset'] = langfile
        scores.append(score)
    if len(scores) > 0:
        return pd.concat(scores)
    return None

# Write output incrementally, one file per language per evaluation type
def append_scores(outfile, scores):
    """
    Appends a scores dataframe to a per-language eval file, writing the
    header only once. Reindexes to the file's existing on-disk column order
    first (rather than trusting `scores`'s own column order) -- append with
    header=False writes positionally, so if a future code change ever
    reorders the columns a DataFrame is built with, appending it as-is would
    silently write values under the wrong header names for every row after
    that point, corrupting 'dataset' (and everything else) for
    load_done_combos() without any error. See conversation history: this is
    exactly what happened to el_eval.csv's Dimitripoulou2009.csv rows.
    """
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    write_header = not os.path.exists(outfile)
    if not write_header:
        with open(outfile, 'r', encoding='utf-8') as f:
            existing_header = f.readline().rstrip('\n').split(',')
        scores = scores[existing_header]
    with open(outfile, 'a', encoding='utf-8') as f:
        scores.to_csv(f, mode='a', header=write_header, index=False)

def load_done_combos(outfile):
    """
    Returns the set of (source, normalized, dataset) combos already written
    to outfile, so a run that quit partway through -- or a catalog that
    gained a new dataset file after this language was already evaluated --
    can pick back up instead of redoing finished work or, worse, silently
    never backfilling the new dataset into model configs that were already
    marked complete before it existed. Tracking 'dataset' alongside
    'source'/'normalized' (not just the model/normalization pair) is what
    makes that backfill possible: see conversation history for the bug this
    fixed (SelviBalo2020 landing in only 1 of 60 tr_eval.csv configs after
    being added to the norms catalog post-hoc).
    """
    if not os.path.exists(outfile):
        return set()
    existing = pd.read_csv(outfile, usecols=['source', 'normalized', 'dataset'])
    return set(zip(existing['source'], existing['normalized'], existing['dataset']))

# Main driver: one pass per language, one model load per configuration
def evaluate_language(lang, version='2018', alpha=1.0, overwrite=False):
    """
    For a given language, loads each trained model exactly once and runs it
    against replication norms, extended norms, and frequency counts -- with
    both the raw vectors and L2-normalized vectors, to compare the two --
    writing results to one output file per evaluation type as each model
    finishes, before moving on to the next model. Already-completed
    model/normalization/dataset combos (per output file) are skipped, so a
    run that got interrupted partway through a language resumes where it
    left off, and a dataset added to the catalog after a model config was
    already fully evaluated gets backfilled into that config instead of
    being silently skipped forever (see load_done_combos()).

    `lang` is always the bare two-letter code (norms/replication ground
    truth has no corpus-vintage concept, and code2lang only has bare-code
    keys). `version` selects which trained models/counts to evaluate --
    '2018' (default) reads models/{lang}_*, matching every already-published
    DOI; any other version (e.g. '2024') reads models/{lang}-{version}_*
    instead, same version-suffix convention as corpus_preprocessing.py's
    subs_key. Output files are named after that same (possibly suffixed)
    key, so 2018 and 2024 results for a language never collide on disk; a
    'version' column is also stamped on every row, so results from both can
    still be told apart after being concatenated together downstream.
    """
    subs_key = lang if version == '2018' else f'{lang}-{version}'

    replication_out = os.path.join(basedir, evaldir, replicationdir, f'{subs_key}_eval.csv')
    norms_out = os.path.join(basedir, evaldir, normsdir, f'{subs_key}_eval.csv')
    counts_out = os.path.join(basedir, evaldir, countdir, f'{subs_key}_eval.csv')
    outfiles = [replication_out, norms_out, counts_out]

    if overwrite:
        for outfile in outfiles:
            if os.path.exists(outfile):
                os.remove(outfile)

    replication_norms = load_replication_norms(lang)
    extended_norms = load_extended_norms(lang)
    count_freqs = load_count_freqs(lang, version=version)

    # Names of every dataset file currently expected for this language/type
    # -- used to detect "this model config is on record, but a dataset that
    # exists NOW wasn't there when it ran" (a new file added to the catalog
    # since), not just "this config was never run at all".
    replication_names = {name for name, _ in replication_norms}
    norms_names = {name for name, _ in extended_norms}
    counts_names = {name for name, _ in count_freqs}

    done_replication = load_done_combos(replication_out) if replication_norms else set()
    done_norms = load_done_combos(norms_out) if extended_norms else set()
    done_counts = load_done_combos(counts_out) if count_freqs else set()

    def missing_datasets(done, names, base_file_name, normalized):
        return [n for n in names if (base_file_name, normalized, n) not in done]

    for dim in dimension_list:
        for win in window_list:
            for alg in algo_list:
                base_file_name = f'{subs_key}_{dim}_{win}_{alg}'

                # Skip loading this model entirely only if every dataset
                # currently in the catalog already has a recorded row for
                # every relevant output file -- so a dataset added to the
                # catalog after this config was last evaluated still gets
                # backfilled instead of the whole config being skipped.
                work_remaining = any(
                    missing_datasets(done_replication, replication_names, base_file_name, normalized) or
                    missing_datasets(done_norms, norms_names, base_file_name, normalized) or
                    missing_datasets(done_counts, counts_names, base_file_name, normalized)
                    for normalized in (False, True)
                )
                if not work_remaining:
                    continue

                words, raw_vectors = load_model(subs_key, dim, win, alg)
                if words is None:
                    continue
                print(f'Evaluating model {base_file_name}')
                stripped_vocab = None  # built only if a dataset needs it

                for normalized in (False, True):
                    vectors = normalize_vectors(raw_vectors) if normalized else raw_vectors
                    wordsXdims = pd.DataFrame(vectors)
                    wordsXdims.set_index(words, inplace=True)

                    todo_replication = missing_datasets(done_replication, replication_names, base_file_name, normalized)
                    if todo_replication:
                        subset = [(n, df) for n, df in replication_norms if n in todo_replication]
                        scores = evaluate_replication(wordsXdims, subset, alpha)
                        if scores is not None:
                            scores['source'] = base_file_name
                            scores['normalized'] = normalized
                            scores['version'] = version
                            append_scores(replication_out, scores)
                        done_replication.update((base_file_name, normalized, n) for n in todo_replication)

                    todo_norms = missing_datasets(done_norms, norms_names, base_file_name, normalized)
                    if todo_norms:
                        subset = [(n, df) for n, df in extended_norms if n in todo_norms]
                        marked = [(n, df) for n, df in subset if (lang, n.split(':')[0]) in strip_marks_datasets]
                        plain = [(n, df) for n, df in subset if (lang, n.split(':')[0]) not in strip_marks_datasets]
                        results = [evaluate_norms(wordsXdims, plain, alpha)]
                        if marked:
                            if stripped_vocab is None:
                                stripped_vocab = strip_vocab_marks(pd.DataFrame(raw_vectors, index=words))
                            marked_vectors = stripped_vocab
                            if normalized:
                                marked_vectors = pd.DataFrame(normalize_vectors(stripped_vocab.to_numpy()),
                                                              index=stripped_vocab.index)
                            results.append(evaluate_norms(marked_vectors, marked, alpha))
                        results = [r for r in results if r is not None]
                        scores = pd.concat(results) if results else None
                        if scores is not None:
                            scores['source'] = base_file_name
                            scores['normalized'] = normalized
                            scores['version'] = version
                            append_scores(norms_out, scores)
                        done_norms.update((base_file_name, normalized, n) for n in todo_norms)

                    todo_counts = missing_datasets(done_counts, counts_names, base_file_name, normalized)
                    if todo_counts:
                        subset = [(n, df) for n, df in count_freqs if n in todo_counts]
                        scores = evaluate_counts(wordsXdims, subset, alpha)
                        if scores is not None:
                            scores['source'] = base_file_name
                            scores['normalized'] = normalized
                            scores['version'] = version
                            append_scores(counts_out, scores)
                        done_counts.update((base_file_name, normalized, n) for n in todo_counts)
