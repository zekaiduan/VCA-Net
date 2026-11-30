






import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

from pdf_parsing.prediction_cache import canonical, parser_fingerprint, sha256_file, _validate

LEGACY_FINGERPRINT = '7a6beeeaec7f74ab54a9b3cc1e5a8dc74209e9a85bfc88e881616dff6f1a1651'
LEGACY_DEPENDENCIES = (
    'pdf_parsing/prediction_cache.py', 'pdf_parsing/pdf_parser.py',
    'pdf_parsing/structures.py', 'pdf_parsing/page_artifacts.py',
    'pdf_parsing/reading_order.py', 'prediction/pdf_content.py',
    'prediction/policy.py', 'agent_parsing/document.py',
)
ALLOWED_CHANGED_DEPENDENCIES = {
    'pdf_parsing/prediction_cache.py', 'pdf_parsing/pdf_parser.py', 'pdf_parsing/structures.py'}


def verify_revision(before):
    root = Path(__file__).resolve().parents[1]
    legacy = {n: before[n] for n in LEGACY_DEPENDENCIES}
    if hashlib.sha256(canonical(legacy)).hexdigest() != LEGACY_FINGERPRINT:
        raise ValueError('The before-code record is not the pinned pre-fix parser.')
    for name in set(LEGACY_DEPENDENCIES) - ALLOWED_CHANGED_DEPENDENCIES:
        if sha256_file(root / name) != before[name]:
            raise ValueError('An unrelated parsing or prediction policy dependency changed: ' + name)
    if parser_fingerprint() == LEGACY_FINGERPRINT:
        raise ValueError('Deploy the Unicode repair before migration.')


def atomic_bytes(path, packed):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.unicode-migrate-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(packed)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def migrate_one(path, sources, new_fingerprint, journal):
    packed = path.read_bytes()
    old_hash = hashlib.sha256(packed).hexdigest()
    payload = json.loads(gzip.decompress(packed))
    old_identity = payload.get('identity', {})
    if old_identity.get('parser_fingerprint') != LEGACY_FINGERPRINT:
        return {'state': 'other_revision', 'old': str(path)}
    expected_name = hashlib.sha256(canonical(old_identity)).hexdigest() + '.json.gz'
    if path.name != expected_name:
        raise ValueError('Cache filename does not match its identity: ' + str(path))
    source = sources.get((old_identity.get('paper_id'), old_identity.get('source_sha256')))
    if source is None:
        return {'state': 'outside_current_inputs', 'old': str(path)}
    if sha256_file(source) != old_identity['source_sha256']:
        raise ValueError('Frozen PDF source changed: ' + str(source))
    views_hash = hashlib.sha256(canonical(payload['views'])).hexdigest()
    if views_hash != payload.get('views_sha256'):
        raise ValueError('Cache payload checksum mismatch: ' + str(path))
    
    
    audit_path = Path(str(path) + '.audit.json')
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    if audit is not None:
        if audit.get('cache_sha256') != old_hash:
            raise ValueError('Audit belongs to different cache bytes: ' + str(path))
        if not audit.get('audit_passed'):
            return {'state': 'audit_failed_preserved', 'old': str(path)}
    identity = dict(old_identity, parser_fingerprint=new_fingerprint)
    _validate(payload['views'], identity, source)
    key = hashlib.sha256(canonical(identity)).hexdigest()
    target = path.parents[1] / key[:2] / (key + '.json.gz')
    if target.exists():
        present = json.loads(gzip.decompress(target.read_bytes()))
        if present.get('identity') != identity or present.get('views_sha256') != views_hash:
            raise ValueError('Existing migration target differs; preserve it for inspection: ' + str(target))
        if hashlib.sha256(canonical(present['views'])).hexdigest() != views_hash:
            raise ValueError('Existing migration target checksum mismatch.')
        state = 'already_migrated'
    else:
        migrated = dict(payload, identity=identity)
        atomic_bytes(target, gzip.compress(canonical(migrated), compresslevel=6, mtime=0))
        state = 'migrated'
    new_hash = sha256_file(target)
    target_audit = Path(str(target) + '.audit.json')
    if audit is not None:
        if target_audit.exists():
            existing = json.loads(target_audit.read_text())
            if existing.get('cache_sha256') != new_hash or not existing.get('audit_passed'):
                raise ValueError('Existing migration target audit did not pass; preserve it.')
        else:
            atomic_bytes(target_audit, canonical(dict(audit, cache_sha256=new_hash,
                         migrated_from_cache=str(path), migration_journal=str(journal))))
    if sha256_file(path) != old_hash:
        raise ValueError('Original cache changed during migration.')
    return {'state': state, 'paper_id': identity['paper_id'], 'source_sha256': identity['source_sha256'],
            'old': str(path), 'new': str(target), 'old_cache_sha256': old_hash,
            'new_cache_sha256': new_hash, 'unchanged_views_sha256': views_hash,
            'audit_passed': audit.get('audit_passed') if audit else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--before-code', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    before = json.loads(Path(args.before_code).read_text())
    verify_revision(before)
    rows = json.loads(Path(args.manifest).read_text())
    sources = {(r['paper_id'], r.get('expected_source_sha256') or r.get('sanitized_sha256')): r['manuscript_path']
               for r in rows if not r.get('input_quality_hold')}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    journal = out / 'migration.jsonl'
    fingerprint = parser_fingerprint()
    counts = {}
    
    paths = sorted(Path(args.cache_dir).glob('*/*.json.gz'))
    with journal.open('a', encoding='utf-8', buffering=1) as stream:
        for path in paths:
            result = migrate_one(path, sources, fingerprint, journal)
            counts[result['state']] = counts.get(result['state'], 0) + 1
            stream.write(json.dumps(result, ensure_ascii=True) + '\n')
    summary = {'old_fingerprint': LEGACY_FINGERPRINT, 'new_fingerprint': fingerprint,
               'counts': counts, 'old_files_preserved': True, 'pdf_parser_calls': 0}
    atomic_bytes(out / 'migration_summary.json', canonical(summary))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
