# Fitted model artifacts

I train both models on the same clean training partition using the pinned dependencies and seed 42. The final experiment saves complete TF-IDF and logistic regression pipelines as results/final/word.joblib and results/final/char.joblib.

To reproduce and export them from the repository root:

```sh
python sms_spam_project.py download
python sms_spam_project.py dev
python sms_spam_project.py final
python models/export_models.py
python sms_spam_project.py infer --model char --text "Are we meeting tomorrow?"
python sms_spam_project.py infer --model word --text "Claim your free prize now"
python sms_spam_project.py infer --text ""
```

The export utility checks class labels, representation settings and feature counts against the final metrics, copies the two pipelines into this directory, and records SHA-256 hashes in manifest.json. The existing inference command reads the original copies in results/final. I preserve the dependency versions because joblib artifacts are not guaranteed to be compatible across scikit-learn versions. I never load untrusted joblib files because deserialization can execute code.
