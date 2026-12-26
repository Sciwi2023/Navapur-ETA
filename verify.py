"""Check the CSV against the official submission template, using only Python's standard library."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import hashlib
import io
import math

def verify(file, data):
    with ZipFile(data) as archive:
        template = list(csv.reader(io.StringIO(archive.read('sample_submission.csv').decode('utf-8-sig'))))
        ids = {row['id'] for row in csv.DictReader(io.StringIO(archive.read('test.csv').decode('utf-8-sig')))}
    with file.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f))
    if len(rows) != len(template) or len(rows) != 33062:
        raise ValueError('Expected a header followed by 33,061 predictions.')
    if rows[0] != ['id', 'delivery_minutes'] or rows[0] != template[0]:
        raise ValueError('Unexpected column names.')
    if any(len(r) != 2 for r in rows):
        raise ValueError('Check for extra columns or blank lines.')
    if [r[0] for r in rows] != [r[0] for r in template]:
        raise ValueError('Test IDs differ from the official template order.')
    if {r[0] for r in rows[1:]} != ids or len(ids) != 33061:
        raise ValueError('Missing or repeated test IDs.')
    if not all(math.isfinite(float(r[1])) and float(r[1]) >= 0 for r in rows[1:]):
        raise ValueError('Found a negative, missing or non-finite prediction.')
    if file.stat().st_size >= 5_000_000:
        raise ValueError('File too large.')
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    print('All 33,061 rows passed the format checks.')
    expected = Path(__file__).parent / 'evidence' / 'submission_sha256.txt'
    print('SHA-256',digest)
    if expected.exists() and file.name=='Navapur_V9.csv':
        print('Exact match to original V9 file' if expected.read_text().split()[0] == digest
              else 'File differs from original V9. Check input order, package versions and numerical variation.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('dataset.zip'))
    parser.add_argument('--file', type=Path, default=Path('outputs/Navapur_V9.csv'))
    args = parser.parse_args()
    verify(args.file, args.data)
