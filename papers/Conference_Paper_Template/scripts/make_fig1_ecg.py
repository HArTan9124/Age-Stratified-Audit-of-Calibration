"""Fig. 1: representative 12-lead ECG, raw vs. 0.5-40 Hz zero-phase band-pass.

Same record (ecg_id 1, TRAIN row 0) and same arrays the pipeline uses: the raw 100 Hz
signal and NB01's cached filtered signal (third-order Butterworth, filtfilt), both in mV.
Each lead's raw and filtered traces sit side by side and share one amplitude axis.
Drawn at print size (full IEEE text width) so fonts read at their nominal size.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data' / 'processed'
OUT = Path(__file__).resolve().parents[1] / 'figures' / 'fig1_ecg_raw_vs_filtered.pdf'

ECG_ID = 1
FS = 100.0
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
TEXT_WIDTH_IN = 7.16                       # IEEEtran two-column text width
HEIGHT_IN = 2.3
FONT_PT = 7
N_ROWS, N_PAIRS = 4, 3                     # 12 leads as 4 rows x 3 (raw, filtered) pairs

meta = pd.read_csv(DATA / 'MASTER_RESEARCH_METADATA.csv')
train_ids = meta.loc[meta.split == 'TRAIN', 'ecg_id'].values
assert ECG_ID in train_ids
pos = int(np.where(train_ids == ECG_ID)[0][0])
raw = np.load(DATA / 'X_train_100.npy', mmap_mode='r')[pos]
flt = np.load(DATA / 'X_train_clean_100.npy', mmap_mode='r')[pos]
t = np.arange(raw.shape[0]) / FS

plt.rcParams.update({'font.size': FONT_PT, 'axes.titlesize': FONT_PT, 'axes.labelsize': FONT_PT,
                     'xtick.labelsize': FONT_PT - 0.5, 'ytick.labelsize': FONT_PT - 0.5,
                     'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2, 'pdf.fonttype': 42})

fig = plt.figure(figsize=(TEXT_WIDTH_IN, HEIGHT_IN))
outer = fig.add_gridspec(N_ROWS, N_PAIRS, left=0.06, right=0.995, top=0.94, bottom=0.11,
                         wspace=0.16, hspace=0.38)
for lead in range(12):
    r, c = divmod(lead, N_PAIRS)
    inner = outer[r, c].subgridspec(1, 2, wspace=0.04)
    ax_raw = fig.add_subplot(inner[0])
    ax_flt = fig.add_subplot(inner[1], sharey=ax_raw)
    lo = min(raw[:, lead].min(), flt[:, lead].min())
    hi = max(raw[:, lead].max(), flt[:, lead].max())
    pad = 0.08 * (hi - lo)
    for ax, sig, colour in ((ax_raw, raw, '#8c1c13'), (ax_flt, flt, '#0b2545')):
        ax.plot(t, sig[:, lead], color=colour, lw=0.45)
        ax.set_xlim(0, 10)
        ax.set_xticks([0, 5, 10])
        ax.grid(True, color='#f2c4c4', lw=0.3)
        if r < N_ROWS - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('Time (s)', labelpad=1)
    ax_raw.set_ylim(lo - pad, hi + pad)
    ax_raw.text(0.03, 0.95, LEADS[lead], transform=ax_raw.transAxes, va='top', ha='left',
                fontweight='bold', zorder=5,
                bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85))
    ax_flt.set_xticklabels(['', '5', '10'])        # avoid '10'/'0' collision at the pair seam
    ax_flt.tick_params(labelleft=False)
    if r == 0:
        ax_raw.set_title('Raw', pad=2)
        ax_flt.set_title('Filtered', pad=2)
    if c == 0:
        ax_raw.set_ylabel('mV', labelpad=1)

fig.savefig(OUT, bbox_inches='tight', pad_inches=0.01)
print('wrote', OUT)
