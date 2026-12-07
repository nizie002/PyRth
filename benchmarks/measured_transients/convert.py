"""Rebuild attributed public fixtures from pinned, locally supplied source files."""
import argparse
import csv
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

GONG_SHA = 'd3b235dc978a1ea173b77a0b7392a008edcf93fd5f517eb51fa8238c86afb28c'
HU_SHA = 'a1242664d2ce5520c1f750ed29d8d4cfaf7321656ef93a4058c79030d7e71833'


def verify_hash(data, expected, label):
    actual = sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f'{label} SHA-256 {actual} differs from pinned {expected}')


def gong(path):
    data = path.read_bytes()
    verify_hash(data, GONG_SHA, path.name)
    with ZipFile(BytesIO(data)) as book:
        rows = ET.fromstring(book.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')
    values = [
        {cell.get('r').rstrip('0123456789'): float(cell.findtext('{*}v'))
         for cell in row if cell.findtext('{*}v') is not None}
        for row in rows[3:]
    ]
    text = StringIO()
    writer = csv.writer(text, lineterminator='\n')
    writer.writerow(['submodule', 'interface', 'seconds', 'K_per_W'])
    for t, z, group, interface in (
        ('A', 'B', 'B', 'grease'), ('C', 'D', 'B', 'oil'),
        ('F', 'G', 'C', 'grease'), ('H', 'I', 'C', 'oil'),
    ):
        writer.writerows((f'Ga2O3_{group}', interface, row[t], row[z]) for row in values)
    return text.getvalue().encode('ascii')


def dataset_rows(rows):
    text = StringIO()
    writer = csv.writer(text, lineterminator='\n')
    writer.writerow(['trace', 'seconds', 'K_per_W'])
    writer.writerows(rows)
    return text.getvalue().encode('ascii')


def hu(path):
    archive = path.read_bytes()
    verify_hash(archive, HU_SHA, path.name)
    rows = []
    with ZipFile(BytesIO(archive)) as outer:
        inner = outer.read('ch5/Raw_data_Figure_5_12_Thermal_TST.zip')
    with ZipFile(BytesIO(inner)) as book:
        for member in sorted(name for name in book.namelist() if name.endswith('_0.txt')):
            device = member.removesuffix('_0.txt')
            table = np.loadtxt(BytesIO(book.read(member)))
            for index in (0, 2):
                previous_time = previous_z = None
                label = f'{device}/pair{index//2+1}'
                for t, z in table[:, index:index+2]:
                    if not (np.isfinite(t) and np.isfinite(z) and t > 0):
                        continue
                    if t == previous_time:
                        if z != previous_z:
                            raise ValueError(f'Conflicting duplicate timestamp in {label}')
                        continue
                    if previous_time is not None and t < previous_time:
                        raise ValueError(f'Decreasing timestamps in {label}')
                    rows.append((label, t, z))
                    previous_time, previous_z = t, z
    return dataset_rows(rows)


def compress(payload):
    out = BytesIO()
    with gzip.GzipFile(fileobj=out, mode='wb', filename='', mtime=0) as compressed:
        compressed.write(payload)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gong_workbook', type=Path)
    parser.add_argument('hu_archive', type=Path, help='4TU ch5.zip')
    parser.add_argument('output', type=Path, help='new output directory')
    args = parser.parse_args()
    outputs = {'gong_fig3a.csv': gong(args.gong_workbook),
               'hu_igbt.csv.gz': compress(hu(args.hu_archive))}
    args.output.mkdir()
    for name, data in outputs.items():
        (args.output/name).write_bytes(data)
        print(name, sha256(data).hexdigest())


if __name__ == '__main__':
    main()
