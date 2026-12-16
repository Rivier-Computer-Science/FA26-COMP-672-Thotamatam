import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sms_spam_project import load, split, LABELS


def main():
    path = ROOT / 'data' / 'SMSSpamCollection'
    if not path.is_file():
        raise SystemExit('Run python sms_spam_project.py download first.')
    rows = load(path)
    counts = Counter(r['label'] for r in rows)
    if set(counts) != set(LABELS) or any(not r['text'].strip() for r in rows):
        raise ValueError('Expected both classes and nonempty messages.')
    partitions = split(rows)
    manifest = {
        'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection',
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'messages': len(rows), 'class_counts': dict(counts),
        'unique_templates': len({r['group'] for r in rows}),
        'splits': {name: dict(Counter(rows[i]['label'] for i in indices))
                   for name, indices in partitions.items()}
    }
    if any(set(c) != set(LABELS) for c in manifest['splits'].values()):
        raise ValueError('Both classes must occur in every split.')
    output = path.parent / 'dataset_manifest.json'
    output.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
