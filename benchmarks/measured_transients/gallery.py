"""Generate an offline gallery of measured steps and standard PyRth fits."""

import argparse
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from .__main__ import BANDS, fit_step, indices, load_corpus


def draw(case, limit, destination, archive, stem):
    time, measured = case['t'], case['y']
    model = fit_step(time, measured, structure=True)
    level, slope = model.predict_step(time)
    figure = Figure(figsize=(10, 7), layout='constrained')
    step, derivative, cumulative, differential = figure.subplots(2, 2).flat
    step.semilogx(time, measured, '.', color='0.25', label='Measured samples')
    step.plot(time, level, color='#176b85', label='Fit to all samples')
    withheld = np.full(time.shape, np.nan)
    fold_ids = np.full(time.shape, -1)
    for band in range(len(BANDS)):
        train, held = indices(time, band, limit)
        fitted = fit_step(time[train], measured[train])
        withheld[held], _ = fitted.predict_step(time[held])
        fold_ids[held] = band
        step.plot(time[held], withheld[held], '--', color='#ae4219',
                  label='Prediction with band withheld' if band == 0 else None)
    step.set(xlabel='Time (s)', ylabel='Thermal impedance (K/W)')
    step.legend(fontsize=8)
    derivative.semilogx(time, slope)
    derivative.set(xlabel='Time (s)', ylabel='Fitted dZ / d ln(t) (K/W)')
    cumulative.semilogy(model.int_cau_res, model.int_cau_cap)
    cumulative.set(xlabel='Cumulative resistance (K/W)', ylabel='Cumulative capacitance (J/K)')
    differential.semilogy(model.int_cau_res[:-1], model.diff_struc)
    differential.set(xlabel='Cumulative resistance (K/W)', ylabel='Differential capacitance (J W/K^2)')
    title = f"{case['source']} / {case['device']} / {case['condition']}"
    figure.suptitle(title)
    figure.savefig(destination / f'{stem}.png', dpi=110)
    for name, header, columns in (
        ('step', 'seconds,measured_K_per_W,fit_K_per_W,dZ_dlogt_K_per_W,fold_id,held_prediction_K_per_W',
         (time, measured, level, slope, fold_ids, withheld)),
        ('foster', 'tau_s,R_K_per_W,measurement_offset_K_per_W',
         (np.exp(model.crop_log_time), model.therm_resist_fost,
          np.full_like(model.therm_resist_fost, model.step_offset))),
        ('cauer', 'R_K_per_W,C_J_per_K,cumulative_R_K_per_W,cumulative_C_J_per_K',
         (model.cau_res, model.cau_cap, model.int_cau_res, model.int_cau_cap)),
    ):
        with archive.open(f'{stem}/{name}.csv', 'w') as stream:
            np.savetxt(stream, np.column_stack(columns), delimiter=',', header=header, comments='')
    return title


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='new gallery directory')
    out = parser.parse_args().out
    manifest, cases = load_corpus()
    out.mkdir(parents=True, exist_ok=False)
    links, figures = [], []
    with threadpool_limits(limits=1), ZipFile(out/'intermediates.zip', 'x', ZIP_DEFLATED) as archive:
        for i, case in enumerate(cases, 1):
            stem = f'trace-{i:02d}'
            title = escape(draw(case, manifest['protocol']['fit_points_max'], out, archive, stem))
            links.append(f'<a href="#{stem}">{title}</a>')
            figures.append(f'<section id="{stem}"><h2>{title}</h2><img loading="lazy" src="{stem}.png" '
                           f'alt="Measured step, predictions, derivative and Cauer curves for {title}"></section>')
    (out/'gallery.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Measured thermal steps</title>'
        '<style>body{max-width:65rem;margin:auto;padding:1rem;font:1rem/1.5 system-ui}'
        'img{max-width:100%;height:auto}nav a{display:inline-block;margin-right:1rem}</style>'
        '<h1>Measured thermal steps</h1><p>Dots are measured junction impedances. The solid line uses '
        'all samples. Each dashed segment comes from a fit that withheld that time band. Derivatives '
        'and Cauer curves come from the full fit.</p><p><a href="intermediates.zip">Download numerical '
        'curves and networks (CSV ZIP)</a></p><nav>' + ' '.join(links) + '</nav>' + ''.join(figures)
        + '</html>', encoding='utf-8')


if __name__ == '__main__':
    main()
