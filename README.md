# Do character n-grams make SMS spam filters more robust to typos?

**Author:** Sampath Thotamatam

## 1. Research question and application

I investigate whether character n-gram TF-IDF features make an English SMS spam classifier less sensitive to internal adjacent-letter transpositions than word n-gram TF-IDF features. My prototype accepts a single SMS and predicts `spam` or `ham` (legitimate). It is intended as a review-queue demonstration, not an automatic message deletion system. False positives can hide legitimate communications, while false negatives can expose users to suspicious messages.

My hypothesis is that character features retain some useful overlapping substrings when a word is misspelled. This is a hypothesis, not a measured result. I define practical success before final evaluation: character-model perturbed macro F1 must exceed word-model perturbed macro F1 by at least 0.03, and character-model clean macro F1 must be no more than 0.02 below word-model clean macro F1.

## 2. Repository structure

| Path | Role |
|---|---|
| `sms_spam_project.py` | Single executable implementation: ingestion, splitting, perturbation, fitting, scoring, diagnostics, exports, inference and self-tests |
| `README.md` | Research protocol, setup, reproduction and interpretation |
| `requirements.txt` | Pinned Python dependencies |
| `config.yaml` | Descriptive manifest of fixed experiment settings |
| `data/SMSSpamCollection` | Official dataset, downloaded locally by the script |
| `results/development/` | Generated development artifacts |
| `results/final/` | Generated held-out test artifacts and fitted models |

The YAML file documents the settings; the current Python implementation does not read YAML. Its `CONFIG` dictionary and model construction functions are the executable source of truth. I keep the manifest synchronized with those settings and do not claim that editing YAML changes the experiment.

## 3. Data source and responsible handling

I use the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84), attributed to Tiago A. Almeida and José María Gómez Hidalgo. The dataset is distributed under CC BY 4.0. It contains historical English SMS messages with ham/spam labels. Each input line contains a label, a tab and message text. The loader assigns a stable identifier based on the original line number. The script records the SHA-256 digest of the input file in each run's metrics.

The benchmark does not represent all contemporary spam, dialects or adversarial attacks. My typo transformation is synthetic, not a sample of actual human typing behavior. I retain attribution when redistributing data. Diagnostic excerpts mask digits, common email addresses and URLs, and truncate text to 160 characters. This is not comprehensive anonymization; I manually review excerpts and feature evidence for residual personal information before publishing.

## 4. Installation

I use a CPU-only Python environment. The dependency pins correspond to the package versions available in the preparation environment. Python 3.11 or newer is needed for the pinned numerical stack; Python 3.12 is a suitable target. No paid API, GPU or external model is required.

Windows Command Prompt:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the commands from the repository root. I verify the environment with `python --version` and `python -m pip check`.

## 5. Reproduction order

```bash
python sms_spam_project.py selftest
python sms_spam_project.py download
python sms_spam_project.py dev
python sms_spam_project.py final
```

I run self-tests before downloading data. If the automatic download fails, I obtain the archive from the UCI dataset page, extract `SMSSpamCollection` into `data/`, and rerun development. I can also pass `--data data/SMSSpamCollection` to the `dev` or `final` command.

The development command evaluates only the development fold. I inspect its outputs and verify that both models and all exports work before running final evaluation. I do not choose hyperparameters or thresholds using test scores. Both commands independently fit on the same clean training partition. Re-running a mode overwrites its generated outputs; I preserve the final artifacts and corresponding source revision for submission.

## 6. Split and leakage control

I normalize grouping keys by lowercasing, replacing digit runs with `0`, replacing punctuation and underscores with spaces, and collapsing whitespace. This keeps identical normalized templates together. I use five shuffled stratified group folds with seed 42. Fold 0 is test, fold 1 is development and the remaining three folds form training. The target proportions are 60/20/20; exact message counts can differ because groups are indivisible. The script checks group disjointness and that every partition contains both labels. The `splits.csv` file records message IDs, labels, partition assignments and hashed group keys. This grouping does not guarantee that all semantically similar templates are separated.

## 7. Controlled model comparison

| Setting | Word baseline | Character method |
|---|---|---|
| Analyzer | word | char_wb |
| N-gram range | 1–2 | 3–5 |
| Lowercase | true | true |
| Minimum document frequency | 2 | 2 |
| TF-IDF normalization | L2 | L2 |
| Classifier | Logistic regression | Logistic regression |
| Regularization | L2, C=1 | L2, C=1 |
| Solver | liblinear | liblinear |
| Maximum iterations | 1000 | 1000 |
| Spam threshold | 0.5 | 0.5 |

I fit both vectorizers exclusively on clean training messages. I use scikit-learn's default smoothed IDF, raw term frequency and no class weighting. The word analyzer uses its default token pattern (word tokens of at least two characters); `char_wb` extracts character sequences within whitespace-delimited word boundaries with boundary padding. The feature representation is the experimental factor; the classifier settings, data and decision rule are held constant.

## 8. Typo transformation

I identify contiguous ASCII letter sequences of length four or more. For every eligible sequence I swap the first unequal adjacent internal letter pair, comparing letters case-insensitively. I preserve the first and last letters, word length and character multiset. Numbers, punctuation and whitespace are unchanged. For example, `hello` becomes `hlelo`, `abcd` becomes `acbd`, and `book` stays unchanged because its internal letters are identical. The same deterministic transformation is applied to both models' held-out inputs. Training remains clean. I report changed-message counts separately for ham and spam; messages with no eligible swap remain in the primary evaluation.

## 9. Course alignment

I connect my design to Chapters 2, 4 and 5 of Jurafsky and Martin, *Speech and Language Processing*, third edition, August 2026 draft. Chapter 2 informs tokenization and controlled string edits. Chapter 4 informs binary logistic regression, which converts weighted feature evidence into a spam probability. Chapter 5 informs sparse TF-IDF representations and the importance of feature overlap. I implement the experiment orchestration, grouping, typo transformation, evaluation and inference handling, and use scikit-learn for feature extraction and classification.

## 10. Evaluation and uncertainty

I calculate macro F1 as the arithmetic mean of the ham and spam F1 scores. Each class F1 is the harmonic mean of precision and recall, with undefined scores set to zero. Spam precision measures the fraction of spam predictions that are correct; spam recall measures the fraction of actual spam detected. Confusion matrices use true labels as rows and predictions as columns in `[ham, spam]` order.

I report the clean-to-typo macro-F1 drop separately for each model (clean minus typo), the perturbed gap (character minus word), and the clean gap (character minus word). A negative drop indicates improved rather than reduced performance under the edit. I report CPU process time for fitting and combined clean/typo prediction, plus vocabulary feature counts. These times are not wall-clock latency benchmarks.

I estimate a 95% percentile interval for the perturbed macro-F1 difference using 2,000 paired bootstrap resamples of held-out normalized message groups, with seed 42. Both systems' predictions remain paired in each resample. The interval captures variation across held-out groups for fixed fitted systems, not variability from retraining or future datasets.

## 11. Generated evidence

| File in each results directory | Contents |
|---|---|
| `splits.csv` | All partition identifiers and group hashes |
| `predictions.csv` | True label, change flag and four paired predictions per evaluated message |
| `metrics.json` | Scores, confusion matrices, gaps, interval, success flag, counts, environment and data hash |
| `comparison.csv` | Model-by-condition macro F1, precision, recall and feature counts |
| `robustness.csv` | Both clean-to-typo drops, both model gaps and interval endpoints |
| `changed_by_class.csv` | Total and actually changed messages by class |
| `comparison.png` | Clean versus typo macro-F1 bar chart |
| `error_examples.csv` | Selected prediction outcome examples |
| `diagnostic_examples.csv` | Redacted excerpts, active features, weighted feature evidence and correctness changes |
| `word.joblib`, `char.joblib` | Fitted pipelines |
| `environment.txt` | Runtime Python and core package versions |

I inspect at least five examples spanning successes and failures, including all failures if fewer than five occur. I use active feature counts and signed feature contributions to investigate whether typo edits remove useful evidence. I distinguish observed evidence from hypotheses about why a prediction failed. If failures are scarce, I discuss plausible failure conditions such as very short messages and previously unseen spam vocabulary. The script selects and exports examples; the written interpretation requires review of the actual outputs.

## 12. Inference demonstration

After final evaluation I run:

```bash
python sms_spam_project.py infer --model char --text "Are we meeting for lunch today?"
python sms_spam_project.py infer --model word --text "Claim your free prize now"
python sms_spam_project.py infer --model char --text ""
```

The first two commands print the fitted model's actual label, which is not guaranteed to match the intended example category. Empty or whitespace-only input prints `Review required: empty input`. I demonstrate a real failure selected from the final diagnostic output rather than inventing one. I load only trusted joblib files because deserializing untrusted models can execute code.

## 13. Submission and development history

I use the instructor-assigned GitHub repository and preserve genuine development commits. I commit meaningful implementation, testing, experimental and documentation work as it is completed. I do not manufacture a historical commit sequence. Before submission I check `git status`, `git log --oneline` and `git rev-parse HEAD`, and push the actual final revision. I include the final commit identifier and repository link in the Canvas submission alongside the PDF report. I also submit the required 8–10 minute presentation separately.

## 14. Results status and limitations

The repository implementation is prepared for execution; actual UCI benchmark scores are not included in these documentation files. I will use the generated final metrics, runtime, feature counts, split sizes and diagnostic examples as the evidence for my report. I do not infer a positive result from the hypothesis. The experiment addresses one historical dataset, one classifier family and one deterministic typo rule; it does not establish production readiness or robustness to every spelling error.

## 15. References and assistance

- Almeida, T. A., & Gómez Hidalgo, J. M. (2011). *SMS Spam Collection* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- Jurafsky, D., & Martin, J. H. (2026). *Speech and language processing* (3rd ed., August 2026 draft). https://web.stanford.edu/~jurafsky/slp3/
- Scikit-learn developers. *Scikit-learn documentation*. https://scikit-learn.org/stable/
- NumPy developers. *NumPy documentation*. https://numpy.org/doc/
- Matplotlib developers. *Matplotlib documentation*. https://matplotlib.org/stable/

