"""Project EdgeBOL source tables onto the measurements used here."""
import csv
import sys
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['img_resolution','airtime_ratio','gpu_power']
METRICS = ['powermeter_av','av_end2end_delay','AP1']


def project(source, images=None):
    grid = pd.read_csv(source, float_precision='round_trip')[KEY + METRICS]
    if (len(grid) != 1000 or grid.duplicated(KEY).any()
            or not np.isfinite(grid.values).all() or list(grid[KEY].nunique()) != [10]*3):
        raise ValueError('expected complete 10 × 10 × 10 table')
    grid.to_csv('grid.csv', index=False)
    if not images:
        return
    aligned = []
    with open(images) as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i == 584:
                break
            for k in KEY + ['powermeter_av']:
                if not np.isclose(float(row[k]), grid.loc[i,k]):
                    raise ValueError('unexpected source order')
            if not i:
                ids = row['im_ids']
                assert len(set(ids.strip('[]').split(', '))) == 150
            if row['im_ids'] != ids:
                raise ValueError('unaligned IDs')
            ap, delay = [[float(v) for v in row[k].strip('[]').split(',')]
                         for k in ['AP_per_image','end2end_delay']]
            if len(ap) == len(delay) == 150:
                aligned.append([i]+ap+delay)
    if len(aligned) != 544:
        raise ValueError('unexpected subset')
    np.savetxt('panel.csv', aligned, delimiter=',',fmt='%.17g')


if __name__ == '__main__':
    project(*sys.argv[1:])
