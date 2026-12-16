"""I run my controlled SMS representation experiment from this entry point."""
import argparse
import csv
import hashlib
import json
import platform
import re
import time
import urllib.request
import zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
import joblib
import unittest
import tempfile

ROOT = Path(__file__).resolve().parent
LABELS = ['ham', 'spam']
URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
CONFIG = {'seed': 42, 'min_df': 2, 'C': 1.0, 'threshold': 0.5, 'bootstrap_runs': 2000}

def normalize(text):
    return text.lower()

def group_key(text):
    text = re.sub(r'\d+', '0', normalize(text))
    text = re.sub(r'[^\w\s]|_', ' ', text)
    return ' '.join(text.split())

def perturb(text):
    def swap(match):
        word = match.group()
        positions = [i for i in range(1, len(word)-2) if word[i].lower() != word[i+1].lower()]
        if not positions:
            return word
        i = positions[0]
        return word[:i] + word[i+1] + word[i] + word[i+2:]
    return re.sub(r'[A-Za-z]{4,}', swap, text)

def download():
    target = ROOT / 'data' / 'SMSSpamCollection'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        archive = target.with_suffix('.zip')
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            target.write_bytes(z.read('SMSSpamCollection'))
    return target

def load(path):
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines()):
        if not line.strip():
            continue
        label, message = line.split('\t', 1)
        if label not in LABELS:
            raise ValueError(f'Invalid label at line {i+1}')
        rows.append(dict(id=i+1, label=label, text=message, group=group_key(message)))
    return rows

def split(rows):
    y = np.array([r['label'] for r in rows]); g = np.array([r['group'] for r in rows])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=CONFIG['seed']).split(np.zeros(len(y)), y, g))
    test, dev = folds[0][1], folds[1][1]
    train = np.setdiff1d(np.arange(len(y)), np.r_[test, dev])
    parts = dict(train=train, dev=dev, test=test)
    groups = [set(g[ix]) for ix in parts.values()]
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
    assert sum(map(len, parts.values())) == len(rows)
    return parts

def build(kind):
    if kind not in ('word','char'):
        raise ValueError(kind)
    vector = TfidfVectorizer(analyzer='word' if kind=='word' else 'char_wb', ngram_range=(1,2) if kind=='word' else (3,5), lowercase=True, min_df=CONFIG['min_df'])
    return make_pipeline(vector, LogisticRegression(C=CONFIG['C'], penalty='l2', solver='liblinear', random_state=CONFIG['seed'], max_iter=1000))

def predict(model, texts):
    return np.where(model.predict_proba(texts)[:, list(model.classes_).index('spam')] >= CONFIG['threshold'], 'spam', 'ham')

def metrics(y, p):
    return dict(macro_f1=float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)), spam_precision=float(precision_score(y,p,pos_label='spam',zero_division=0)), spam_recall=float(recall_score(y,p,pos_label='spam',zero_division=0)), confusion_matrix=confusion_matrix(y,p,labels=LABELS).tolist())

def bootstrap(y, a, b, groups):
    # I resample whole groups and preserve the pairing of both predictions.
    buckets = {}
    for i,g in enumerate(groups): buckets.setdefault(g, []).append(i)
    # I aggregate confusion counts per group to avoid repeatedly scoring raw text.
    counts = []
    for ix in buckets.values():
        counts.append([confusion_matrix(y[ix], p[ix], labels=LABELS).ravel() for p in (a,b)])
    counts = np.asarray(counts)
    rng = np.random.default_rng(CONFIG['seed'])
    def score(c):
        m = c.reshape(2,2); den = m.sum(0)+m.sum(1)
        return np.divide(2*m.diagonal(),den,out=np.zeros(2),where=den!=0).mean()
    diffs = []
    for _ in range(CONFIG['bootstrap_runs']):
        c = counts[rng.integers(0,len(counts),len(counts))].sum(0)
        diffs.append(score(c[1])-score(c[0]))
    return np.quantile(diffs,[.025,.975]).tolist()

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run(path, final=False, output=None):
    rows=load(path); parts=split(rows)
    out=Path(output) if output is not None else ROOT/'results'/('final' if final else 'development'); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'splits.csv',[dict(id=rows[i]['id'],split=k,label=rows[i]['label'],group_hash=hashlib.sha256(rows[i]['group'].encode()).hexdigest()) for k,ix in parts.items() for i in ix])
    if any(set(rows[i]['label'] for i in ix) != set(LABELS) for ix in parts.values()):
        raise ValueError('Each split must contain both classes.')
    train=[rows[i] for i in parts['train']]; held=[rows[i] for i in parts['test' if final else 'dev']]
    x=[r['text'] for r in held]; typo=[perturb(t) for t in x]; y=np.array([r['label'] for r in held]); preds={}; report={}
    models = {}
    for kind in ('word','char'):
        model=build(kind); start=time.process_time(); model.fit([r['text'] for r in train],[r['label'] for r in train]); fit=time.process_time()-start
        start=time.process_time(); clean=predict(model,x); noisy=predict(model,typo); elapsed=time.process_time()-start
        preds[kind]=(clean,noisy)
        report[kind]=dict(clean=metrics(y,clean),typo=metrics(y,noisy),fit_cpu_seconds=fit,predict_cpu_seconds=elapsed,features=len(model[0].vocabulary_))
        report[kind]['clean_to_typo_drop']=report[kind]['clean']['macro_f1']-report[kind]['typo']['macro_f1']
        models[kind] = model
        joblib.dump(model,out/f'{kind}.joblib')
    gap=report['char']['typo']['macro_f1']-report['word']['typo']['macro_f1']; clean_gap=report['char']['clean']['macro_f1']-report['word']['clean']['macro_f1']
    report.update(perturbed_gap=gap,clean_gap=clean_gap,success=bool(gap>=.03 and clean_gap>=-.02),paired_group_bootstrap_95=bootstrap(y,preds['word'][1],preds['char'][1],[r['group'] for r in held]),changed_by_class={l:dict(total=int(sum(y==l)),changed=sum(bool(a!=b and c==l) for a,b,c in zip(x,typo,y))) for l in LABELS}, split_sizes={k:len(v) for k,v in parts.items()}, environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,hardware=platform.platform(), processor=platform.processor(), numpy=np.__version__, joblib=joblib.__version__),data_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),config=CONFIG)
    records=[dict(id=r['id'],label=r['label'],changed=a!=b,word_clean=preds['word'][0][i],word_typo=preds['word'][1][i],char_clean=preds['char'][0][i],char_typo=preds['char'][1][i]) for i,(r,a,b) in enumerate(zip(held,x,typo))]
    write_csv(out/'predictions.csv',records)
    # I select examples deterministically across distinct prediction outcomes.
    selected=[]; seen=set()
    for rec in records:
        key=tuple(rec[k] for k in ('label','word_clean','word_typo','char_clean','char_typo'))
        if key not in seen: selected.append(rec); seen.add(key)
    selected.extend(r for r in records if r not in selected and (r['word_typo']!=r['label'] or r['char_typo']!=r['label']))
    if len(selected)<5: selected.extend(r for r in records if r not in selected)
    failures=[r for r in records if any(r[k]!=r['label'] for k in ('word_clean','word_typo','char_clean','char_typo'))]
    examples=selected[:max(5,min(12,len(selected)))]; examples.extend(r for r in failures if len(failures)<5 and r not in examples)
    if failures and not any(r in failures for r in examples):
        examples.append(failures[0])
    successes = [r for r in records if all(r[k] == r['label'] for k in ('word_clean','word_typo','char_clean','char_typo'))]
    if successes and not any(r in successes for r in examples):
        examples.append(successes[0])
    write_csv(out/'error_examples.csv',examples)
    (out/'environment.txt').write_text('\n'.join([f'python=={platform.python_version()}', f'numpy=={np.__version__}', f'scikit-learn=={sklearn.__version__}', f'joblib=={joblib.__version__}']) + '\n')
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    export_tables(out, report)
    export_diagnostics(out, held, typo, records, examples, models)
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['download','dev','final','infer','selftest']); p.add_argument('--data',type=Path,default=ROOT/'data'/'SMSSpamCollection'); p.add_argument('--text',default=''); p.add_argument('--model',choices=['word','char'],default='char'); args=p.parse_args()
    if args.mode=='selftest':
        run_selftests()
    elif args.mode=='download': print(download())
    elif args.mode=='infer':
        if not args.text.strip(): print('Review required: empty input'); return
        model=joblib.load(ROOT/'results'/'final'/f'{args.model}.joblib'); print(predict(model,[args.text])[0])
    else: print(json.dumps(run(args.data,args.mode=='final'), indent=2))


if __name__ == '__main__':
    main()
