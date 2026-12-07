"""Run public measured standard-step fits without downloads or private inputs."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import platform
import sys
from time import process_time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from PyRth import Evaluation

ROOT = Path(__file__).resolve().parent

BANDS = ((.20, .32), (.45, .57), (.70, .82))


def load_corpus(root=ROOT):
    """Return the manifest and verified native traces as shared trial inputs."""
    manifest = json.loads((root / 'manifest.json').read_text(encoding='ascii'))
    protocol = manifest['protocol']
    if (manifest['schema_version'] != 1
            or protocol['id'] != 'pyrth-standard-held-band-v1'
            or tuple(map(tuple, protocol['band_fractions'])) != BANDS
            or protocol['methods'] != ['standard']
            or protocol['fit_points_max'] != 160):
        raise ValueError('Unsupported measured-transient benchmark protocol')

    traces = []
    used = set()
    for dataset in manifest['datasets']:
        path = root / dataset['file']
        if not path.is_file():
            raise FileNotFoundError(f'Missing required public fixture {dataset["file"]}. Restore it from the checkout.')
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != dataset['sha256']:
            raise ValueError(f'Checksum mismatch for {dataset["file"]}. Restore the pinned fixture.')
        if path.suffix == '.gz':
            payload = gzip.decompress(payload)
        points = defaultdict(list)
        for row in csv.DictReader(StringIO(payload.decode('ascii'))):
            trace_id = row['trace'] if 'trace' in row else f'{row["submodule"]}/{row["interface"]}'
            points[trace_id].append((float(row['seconds']), float(row['K_per_W'])))
        if set(points) != {trace['id'] for trace in dataset['traces']}:
            raise ValueError(f'Trace IDs differ from manifest for {dataset["id"]}')
        for trace in dataset['traces']:
            source = dataset.get('source', dataset['id'])
            key = source, trace['id']
            t, y = np.array(points[trace['id']]).T
            if (trace['units'] != 'K/W' or key in used or len(t) != trace['points']
                    or not np.isfinite(t).all() or not np.isfinite(y).all()
                    or t[0] <= 0 or np.any(np.diff(t) <= 0)
                    or (t[0], t[-1]) != (trace['t_min'], trace['t_max'])):
                raise ValueError(f'Invalid native trace {key}')
            used.add(key)
            traces.append(dict(source=source, trace=trace['id'], group=trace['group'],
                               device=trace['device'], condition=trace['condition'], role=trace['split'],
                               units=trace['units'], smoke=trace['smoke'], t=t, y=y))
    if not traces:
        raise ValueError('The public corpus contains no verified traces')
    return manifest, traces


def indices(time, band, limit):
    """Select a held band and the nearest distinct native training samples."""
    start, stop = BANDS[band]
    lo, hi = time[0] * np.exp(np.array([start, stop]) * np.log(time[-1] / time[0]))
    held = (time >= lo) & (time <= hi)
    if held.sum() < 4:
        first = max(1, int(len(time) * start))
        last = max(first + 4, int(len(time) * stop))
        held = (time >= time[first]) & (time <= time[last])
    pool = np.flatnonzero(~held)
    available = time[pool]
    targets = np.geomspace(available[0], available[-1], limit)
    right = np.searchsorted(available, targets).clip(1, len(pool) - 1)
    nearest = np.where(abs(available[right] - targets) < abs(available[right-1] - targets),
                       right, right-1)
    return pool[np.unique(nearest)], held


def fit_step(time, impedance, *, structure=False):
    """Use the package default estimator in physical units at native times."""
    return Evaluation().standard_module({
        'data': np.column_stack((time, impedance)), 'input_mode': 'impedance',
        'calc_struc': structure,
    })


def evaluate(manifest, traces, mode):
    """Fit retained observations and predict each held band in K/W."""
    limit = manifest['protocol']['fit_points_max']
    with threadpool_limits(limits=1):
        for case in traces:
            if mode == 'smoke' and not case['smoke']:
                continue
            t, z = case['t'], case['y']
            for band in ((1,) if mode == 'smoke' else range(len(BANDS))):
                train, held = indices(t, band, limit)
                scale = max(1e-8, abs(float(np.median(z[train[-5:]]))))
                row = {key: case[key] for key in ('source', 'group', 'device', 'trace', 'condition', 'units')}
                row.update(method='standard', band=band, lo_s=t[held][0], hi_s=t[held][-1],
                           fit_n=len(train), test_n=int(held.sum()), scale=scale, failure='')
                start = process_time()
                try:
                    model = fit_step(t[train], z[train])
                    prediction, _ = model.predict_step(t[held])
                    rms = float(np.sqrt(np.mean((prediction - z[held])**2)))
                    if not np.isfinite(rms):
                        raise ValueError('Nonfinite held-band error')
                    row.update(hold_native=rms, hold_pp=100*rms/scale, offset=model.step_offset,
                               R=json.dumps(model.therm_resist_fost.tolist()),
                               tau_s=json.dumps(np.exp(model.crop_log_time).tolist()))
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                    row['failure'] = f'{type(error).__name__}: {error}'
                row['cpu_ms'] = 1000 * (process_time() - start)
                yield row


def summarize(rows, by_band):
    fields = ['source', 'group', 'units', 'method']
    if by_band:
        fields.append('band')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    for key, items in groups.items():
        valid = [item for item in items if not item['failure']]
        result = dict(zip(fields, key))
        result.update(traces=len({item['trace'] for item in items}), folds=len(items),
                      failures=len(items)-len(valid),
                      cpu_ms=sum(item['cpu_ms'] for item in items))
        for metric in ('hold_pp', 'hold_native'):
            values = [item[metric] for item in valid]
            result[metric+'_mean'] = float(np.mean(values)) if values else None
            result[metric+'_p90'] = float(np.percentile(values, 90)) if values else None
        yield result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', encoding='ascii', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    parser.add_argument('--out', type=Path, help='new report directory (required for full)')
    args = parser.parse_args()
    if args.mode == 'full' and args.out is None:
        parser.error('full requires --out')
    if args.out is not None and args.out.exists():
        parser.error(f'output already exists: {args.out}')
    try:
        manifest, traces = load_corpus()
        rows = list(evaluate(manifest, traces, args.mode))
        if args.out is not None:
            args.out.mkdir(parents=True)
            write_csv(args.out/'fits.csv', rows)
            write_csv(args.out/'groups.csv', list(summarize(rows, by_band=False)))
            write_csv(args.out/'bands.csv', list(summarize(rows, by_band=True)))
            metadata = dict(mode=args.mode, manifest=manifest, python=platform.python_version(),
                            numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform())
            (args.out/'run.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='ascii')
    except (OSError, ValueError) as error:
        parser.exit(2, f'{error}\n')
    failed = sum(bool(row['failure']) for row in rows)
    print(f'{args.mode}: {len(rows)} fits, {failed} failures')
    for row in summarize(rows, by_band=False):
        print(f'{row["source"]}/{row["group"]} {row["method"]}: '
              f'{row["hold_pp_mean"]} % RMS across {row["folds"]} folds')
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
