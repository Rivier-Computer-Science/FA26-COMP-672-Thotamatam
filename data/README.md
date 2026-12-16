# Dataset preparation and provenance

I use the UCI SMS Spam Collection (dataset 228), a historical English SMS classification benchmark distributed under CC BY 4.0. The original collection contains 5,574 messages; I report the actual loaded counts rather than assuming that every downloaded version is identical.

Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
DOI: https://doi.org/10.24432/C5CC84

## Preparation

From the repository root, after installing requirements.txt, I run:

```sh
python sms_spam_project.py download
python data/validate_dataset.py
python sms_spam_project.py dev
python sms_spam_project.py final
```

If automatic download fails, I download the archive from the official dataset page, extract the file named SMSSpamCollection, and place it in this directory without adding an extension. Each nonempty line must contain a ham or spam label, a tab, and the message. I retain original line numbers as example identifiers. I do not manually remove duplicates: the normalized template grouping keeps matching templates within one partition.

## Split and provenance

I use five shuffled stratified group folds with seed 42, reserving the first fold for test, the second for development, and the remaining three for training. The proportions are approximate because groups cannot be divided. The group key lowercases text, replaces digit runs with 0, replaces punctuation with spaces, and collapses whitespace. I fit vectorizers on clean training messages only. The final workflow exports split identifiers and group hashes to results/final/splits.csv and the dataset SHA-256 to metrics.json. The validation utility writes dataset_manifest.json containing the observed counts and checksum.

## Responsible use

I use this benchmark for research, not production blocking. Historical SMS may contain personal information. I avoid redistributing raw messages unnecessarily and review diagnostic excerpts before publication; automated redaction cannot guarantee anonymity. The typo rule is a controlled simulation, not a measured distribution of real typing mistakes. No benchmark data is bundled here because the official download was unavailable during preparation.
