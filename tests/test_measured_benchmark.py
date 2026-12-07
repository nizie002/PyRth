"""Numerical smoke coverage on licensed public measured traces."""
import json
from shutil import copyfile

import numpy as np
import pytest

from benchmarks.measured_transients.__main__ import ROOT, evaluate, load_corpus


def test_measured_foster_prediction():
    manifest, cases = load_corpus()
    fits = list(evaluate(manifest, cases, 'smoke'))
    # Pin inclusive band endpoints and native sample counts. The generous
    # prediction gates allow optimizer variation while detecting a broken fit.
    expected = {
        'gong': (.00423, .03415, 18, .070),
        'hu': (.02382, .09418, 57, .050),
    }
    assert {row['source'] for row in fits} == set(expected)
    assert len(fits) == 2
    for row in fits:
        assert not row['failure'], row
        lo, hi, count, gate_kw = expected[row['source']]
        assert (row['lo_s'], row['hi_s'], row['test_n']) == (lo, hi, count)
        assert row['method'] == 'standard'
        case = next(c for c in cases if (c['source'], c['trace']) == (row['source'], row['trace']))
        hold = (case['t'] >= lo) & (case['t'] <= hi)
        r, tau = np.array(json.loads(row['R'])), np.array(json.loads(row['tau_s']))
        assert np.all(r >= 0) and np.all(tau > 0) and len(r) == len(tau) > 0
        # Independently decode the exported parameters in physical units.
        prediction = row['offset'] + (1 - np.exp(-case['t'][hold, None]/tau)) @ r
        error = np.linalg.norm(prediction - case['y'][hold]) / np.sqrt(count)
        assert error == pytest.approx(row['hold_native'], abs=1e-10)
        assert error < gate_kw

        corrupted_holdout = case['y'].copy()
        corrupted_holdout[hold] += 10.
        replay, = evaluate(manifest, [dict(case, y=corrupted_holdout)], 'smoke')
        assert replay['R'] == row['R'] and replay['tau_s'] == row['tau_s']
        assert replay['offset'] == row['offset'] and replay['scale'] == row['scale']
        assert replay['hold_native'] > 9.


def test_only_measured_tta_fixtures_are_shipped():
    manifest, cases = load_corpus()
    assert {ds['id'] for ds in manifest['datasets']} == {'gong', 'hu'}
    assert {str(path.relative_to(ROOT)) for path in (ROOT/'fixtures').iterdir()} == {
        ds['file'] for ds in manifest['datasets']
    }
    assert len(cases) == 28
    assert len({(case['source'], case['group']) for case in cases}) == 14
    assert {case['units'] for case in cases} == {'K/W'}
    gong = [case for case in cases if case['source'] == 'gong']
    hu = [case for case in cases if case['source'] == 'hu']
    assert len(gong) == 4 and len({case['group'] for case in gong}) == 2
    assert len(hu) == 24 and len({case['group'] for case in hu}) == 12
    assert all(len(case['t']) == 424 for case in hu)
    np.testing.assert_array_equal(hu[0]['t'][[0, -1]], [.00012, 14.37976])


def test_missing_or_changed_public_fixture_fails_closed(tmp_path):
    copyfile(ROOT/'manifest.json', tmp_path/'manifest.json')
    with pytest.raises(FileNotFoundError, match='Missing required public fixture fixtures/gong_fig3a.csv'):
        load_corpus(tmp_path)
    (tmp_path/'fixtures').mkdir()
    (tmp_path/'fixtures/gong_fig3a.csv').write_text('tampered\n')
    with pytest.raises(ValueError, match='Checksum mismatch for fixtures/gong_fig3a.csv'):
        load_corpus(tmp_path)
