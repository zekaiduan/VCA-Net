
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', required=True)
args = parser.parse_args()
manifests = sorted((ROOT / 'features/manifests').glob('*.json'))
if not manifests:
    parser.error('Extract the ICLR feature archive into the package root first.')
destination = Path(args.out)
destination.mkdir(parents=True, exist_ok=False)
for source in manifests:
    rows = json.loads(source.read_text(encoding='utf-8'))
    available = []
    for row in rows:
        if row['venue'] != 'ICLR':
            raise ValueError('Unexpected venue')
        cache = row.get('cache_path')
        if not cache or not cache.startswith('features/'):
            continue
        path = ROOT / cache
        if not path.is_file():
            raise FileNotFoundError(path)
        row['cache_path'] = str(path.resolve())
        available.append(row)
    (destination / source.name).write_text(json.dumps(available, indent=2), encoding='utf-8')
    print(f'{source.name}: {len(available)} available cached records')
