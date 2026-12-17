# CREME96 SEU analysis: run with: python creme96_seu_analysis.py  (needs numpy, pandas, matplotlib, scipy)
import matplotlib
matplotlib.use('Agg')  # saves figures to files; remove this line to show windows
import numpy as np, pandas as pd, matplotlib.pyplot as plt, zipfile, os
from scipy.interpolate import interp1d
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3})

BITS = 2.1e8
BASE = {'L0': 1.29, 'W': 20.0, 's': 1.0, 'sigma_sat': 2e-10, 'z_um': 1.0, 'shield_mils': 100.0}

# (run, group, param, numeric value, label, rate/bit/day, rate/device/day)
rows = [
 (1,'A','baseline',np.nan,'none (baseline)',3.79608e-12,7.97177e-4),
 (2,'B','L0',0.65,'L0 0.65',1.29592e-11,2.72143e-3),
 (3,'B','L0',2.0,'L0 2.0',1.65753e-12,3.48082e-4),
 (4,'B','L0',3.0,'L0 3.0',6.64770e-13,1.39602e-4),
 (5,'B','W',10.0,'W 10',7.24677e-12,1.52182e-3),
 (6,'B','W',40.0,'W 40',1.94578e-12,4.08614e-4),
 (7,'B','s',0.7,'s 0.7',8.72816e-12,1.83291e-3),
 (8,'B','s',1.5,'s 1.5',1.12330e-12,2.35893e-4),
 (9,'B','s',2.0,'s 2.0',4.07225e-13,8.55172e-5),
 (10,'B','sigma_sat',1e-10,'sigma_sat 1e-10',1.89804e-12,3.98589e-4),
 (11,'B','sigma_sat',4e-10,'sigma_sat 4e-10',7.58190e-12,1.59220e-3),
 (12,'C','z_um',0.1,'z 0.1 um',8.75046e-11,1.83760e-2),
 (13,'C','z_um',0.5,'z 0.5 um',9.74019e-12,2.04544e-3),
 (14,'C','z_um',2.0,'z 2 um',1.18326e-12,2.48485e-4),
 (15,'C','z_um',5.0,'z 5 um',1.70129e-13,3.57271e-5),
 (16,'C','z_um',10.0,'z 10 um',4.46843e-14,9.38370e-6),
 (17,'D','shield_mils',1.0,'1 mil',1.28136e-11,2.69085e-3),
 (18,'D','shield_mils',20.0,'20 mils',3.34988e-12,7.03474e-4),
 (19,'D','shield_mils',50.0,'50 mils',3.54886e-12,7.45261e-4),
 (20,'D','shield_mils',200.0,'200 mils',4.02676e-12,8.45619e-4),
 (21,'D','shield_mils',500.0,'500 mils',3.52368e-12,7.39973e-4),
 (22,'D','shield_mils',1000.0,'1000 mils',2.77442e-12,5.82628e-4),
 (23,'E','solar',np.nan,'Solar max GCR',5.13273e-13,1.07787e-4),
 (24,'E','spe',np.nan,'SPE worst week',1.64830e-9,3.46142e-1),
 (25,'E','spe',np.nan,'SPE peak 5-min',1.99561e-8,4.19078),
 (26,'F','orbit',np.nan,'28.5°, 450 km',6.06720e-15,1.27411e-6),
 (27,'F','orbit',np.nan,'98°, 800 km',2.12150e-11,4.45515e-3),
 (28,'F','orbit',np.nan,'90°, 600 km',2.08117e-11,4.37046e-3),
 (29,'F','orbit',np.nan,'51.6°, 1200 km',4.68701e-12,9.84272e-4),
 (30,'F','orbit',np.nan,'GEO',8.87123e-11,1.86296e-2),
 (31,'G','interaction',np.nan,'Solar max + 1000 mils',8.19298e-13,1.72053e-4),
 (32,'G','interaction',np.nan,'GEO + 1000 mils',3.23298e-11,6.78926e-3),
 (33,'G','interaction',np.nan,'L0 2.0 + 1000 mils',1.21099e-12,2.54308e-4),
 (37,'H','repeat',np.nan,'Baseline repeat',3.79608e-12,7.97177e-4),
]
df = pd.DataFrame(rows, columns=['run','group','param','value','label','rate_bit','rate_dev']).sort_values('run').reset_index(drop=True)
R0 = df.loc[df.run == 1, 'rate_bit'].iloc[0]
df['ratio_to_baseline'] = df.rate_bit / R0
df['dev_check'] = df.rate_bit * BITS
df['dev_err_pct'] = 100 * (df.rate_dev / df.dev_check - 1)
print('Max |device-ratio error| (%):', df.dev_err_pct.abs().max().round(3))
df[['run','group','label','rate_bit','rate_dev','ratio_to_baseline','dev_err_pct']]

def weibull(L, L0=1.29, W=20.0, s=1.0, sig=2e-10):
    L = np.asarray(L, float)
    out = np.zeros_like(L)
    m = L > L0
    out[m] = sig * (1 - np.exp(-((L[m] - L0) / W) ** s))
    return out

L = np.linspace(0, 60, 601)
table2 = {'N':1.3,'O':1.7,'Ne':2.9,'Si':5.6,'Cl':9.1,'Ar':9.6,'V':15.1,'Cu':25.2,'Kr':40.0,'Xe':63.9}
# Approximate points read by eye from Fig. 8: replace with properly digitized values if you have them.
fig8_approx = np.array([[1.3,1e-13],[9.5,4.5e-11],[10.0,6e-11],[26.0,1.2e-10],[41.0,1.8e-10]])

fig, ax = plt.subplots(figsize=(7,4.5))
ax.semilogy(L[L>1.29], weibull(L)[L>1.29], label='Weibull (L0 1.29, W 20, s 1, σsat 2e-10)')
ax.semilogy(fig8_approx[:,0], fig8_approx[:,1], 'ks', label='Fig. 8 points (approx., read by eye)')
for k, v in table2.items():
    ax.axvline(v, color='gray', lw=0.5, ls=':')
ax.set_xlim(0,60); ax.set_ylim(1e-14,1e-9)
ax.set_xlabel('LET (MeV·cm²/mg)'); ax.set_ylabel('σ (cm²/bit)')
ax.set_title('Weibull input vs. published configuration-memory data')
ax.legend(); fig.tight_layout(); fig.savefig('fig_weibull_check.png', dpi=200); plt.show()
for Lv in (9.6, 40.0):
    print(f'sigma({Lv}) = {weibull([Lv])[0]:.3e} cm2/bit')

XL = {
 'L0': r'Onset $L_0$ (MeV·cm²/mg)', 'W': r'Width $W$ (MeV·cm²/mg)', 's': r'Exponent $s$',
 'sigma_sat': r'$\sigma_{sat}$ (cm²/bit)', 'z_um': 'SV depth z (µm)', 'shield_mils': 'Al shielding (mils)',
}
def sweep(p):
    d = df[df.param == p][['value','rate_bit']]
    d = pd.concat([d, pd.DataFrame({'value':[BASE[p]], 'rate_bit':[R0]})]).sort_values('value').reset_index(drop=True)
    return d

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, (p, xl) in zip(axes.flat, XL.items()):
    d = sweep(p)
    ax.loglog(d.value, d.rate_bit, 'o-')
    ax.loglog(BASE[p], R0, 'o', ms=13, mfc='none', mec='r', label='baseline')
    ax.set_xlabel(xl); ax.set_ylabel('Upsets/bit/day'); ax.grid(True, which='both', alpha=0.3)
axes.flat[0].legend()
fig.suptitle('SEU rate vs. each input (others at baseline)'); fig.tight_layout()
fig.savefig('fig_trends.png', dpi=200); plt.show()

base_row = pd.DataFrame([{'label':'Solar min GCR (baseline)','rate_bit':R0}])
solar = pd.concat([base_row, df[df.param=='solar'][['label','rate_bit']]])
orbit = pd.concat([pd.DataFrame([{'label':'51.6°, 450 km (baseline)','rate_bit':R0}]),
                   df[df.param=='orbit'][['label','rate_bit']]]).sort_values('rate_bit')
spe = pd.concat([base_row, df[df.param=='spe'][['label','rate_bit']]])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, d, t in zip(axes, (solar, orbit, spe), ('Solar activity (GCR)', 'Orbit (solar min, 100 mils)', 'Flare conditions (event rates)')):
    ax.bar(range(len(d)), d.rate_bit, color='tab:blue')
    ax.set_yscale('log'); ax.set_xticks(range(len(d))); ax.set_xticklabels(d.label, rotation=30, ha='right')
    ax.set_ylabel('Upsets/bit/day'); ax.set_title(t)
fig.tight_layout(); fig.savefig('fig_environment.png', dpi=200); plt.show()

print('Orbit ratios to baseline:'); print((orbit.assign(ratio=orbit.rate_bit/R0)).to_string(index=False))
print('\nSPE ratios to baseline:'); print((spe.assign(ratio=spe.rate_bit/R0)).to_string(index=False))

d = sweep('shield_mils'); d['g_cm2'] = d.value * 0.00686
d['pct_vs_100mils'] = 100 * (d.rate_bit / R0 - 1)
d['pct_vs_20mils'] = 100 * (d.rate_bit / d.loc[d.value == 20, 'rate_bit'].iloc[0] - 1)
print(d.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(d.value, d.rate_bit, 'o-')
ax.set_xlabel('Al shielding (mils)'); ax.set_ylabel('Upsets/bit/day'); ax.set_yscale('log')
sec = ax.secondary_xaxis('top', functions=(lambda x: x*0.00686, lambda x: x/0.00686)); sec.set_xlabel('g/cm² Al')
ax.set_title('Shielding effectiveness (51.6°, 450 km, solar min)')
fig.tight_layout(); fig.savefig('fig_shielding.png', dpi=200); plt.show()

def local_and_global_slope(p):
    d = sweep(p); x = np.log(d.value.values); y = np.log(d.rate_bit.values)
    i = int(np.where(np.isclose(d.value.values, BASE[p], rtol=1e-9, atol=0))[0][0])
    lo, hi = max(i-1, 0), min(i+1, len(d)-1)
    local = (y[hi] - y[lo]) / (x[hi] - x[lo])
    glob = np.polyfit(x, y, 1)[0]
    return local, glob

def rate_at(p, v):
    d = sweep(p)
    f = interp1d(np.log(d.value), np.log(d.rate_bit), kind='linear', fill_value='extrapolate')
    return float(np.exp(f(np.log(v))))

FACTOR = 2.0   # equal relative step: x(1/FACTOR) and xFACTOR
recs = []
for p in XL:
    loc, glob = local_and_global_slope(p)
    dlo, dhi = BASE[p] / FACTOR, BASE[p] * FACTOR
    d = sweep(p)
    extrap = (dlo < d.value.min() * 0.99) or (dhi > d.value.max() * 1.01)
    rlo, rhi = rate_at(p, dlo) / R0, rate_at(p, dhi) / R0
    recs.append({'input': p, 'local_slope': loc, 'global_slope': glob,
                 f'R(x1/{FACTOR:g})/R0': rlo, f'R(x{FACTOR:g})/R0': rhi,
                 'swing_log10': abs(np.log10(rlo / rhi)), 'extrapolated': extrap})
sens = pd.DataFrame(recs).sort_values('swing_log10', ascending=False).reset_index(drop=True)
print('Local slope = d ln R / d ln p around baseline (log-log). Equal relative step uses interpolation in log-log.')
sens.round(3)

# Tornado chart: equal relative step (x1/2 and x2) on a log10 scale
s_ = sens.iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4.5))
y = np.arange(len(s_))
lo_col, hi_col = f'R(x1/{FACTOR:g})/R0', f'R(x{FACTOR:g})/R0'
ax.barh(y, np.log10(s_[lo_col]), color='tab:orange', label=f'input ×1/{FACTOR:g}')
ax.barh(y, np.log10(s_[hi_col]), color='tab:blue', label=f'input ×{FACTOR:g}')
ax.set_yticks(y); ax.set_yticklabels([n + (' *' if e else '') for n, e in zip(s_.input, s_.extrapolated)])
ax.axvline(0, color='k', lw=0.8); ax.set_xlabel('log10( rate / baseline rate )')
ax.set_title('Sensitivity at equal relative steps (* = partly extrapolated)'); ax.legend()
fig.tight_layout(); fig.savefig('fig_tornado.png', dpi=200); plt.show()

# Full tested range per input (max/min rate over all tested values, incl. baseline)
ranges = []
def rng(name, mask):
    r = pd.concat([df.loc[mask, 'rate_bit'], pd.Series([R0])])
    ranges.append((name, r.max() / r.min()))
for p in XL: rng(p, df.param == p)
rng('solar (min vs max)', df.param == 'solar')
rng('orbit (28.5° to GEO)', df.param == 'orbit')
rg = pd.DataFrame(ranges, columns=['input', 'max/min']).sort_values('max/min')
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(rg.input, np.log10(rg['max/min']), color='tab:green')
for i, v in enumerate(rg['max/min']): ax.text(np.log10(v) + 0.05, i, f'{v:,.1f}×', va='center')
ax.set_xlabel('log10( max rate / min rate ) over tested values'); ax.set_title('Full tested range (depends on the range chosen)')
ax.set_xlim(0, np.log10(rg['max/min'].max()) + 0.8)
fig.tight_layout(); fig.savefig('fig_range.png', dpi=200); plt.show()
rg.sort_values('max/min', ascending=False).round(2)

r = df.set_index('run').rate_bit
checks = pd.DataFrame([
 {'run':31,'case':'Solar max + 1000 mils','independent_pred':r[23]*r[22]/R0,'actual':r[31]},
 {'run':32,'case':'GEO + 1000 mils','independent_pred':r[30]*r[22]/R0,'actual':r[32]},
 {'run':33,'case':'L0 2.0 + 1000 mils','independent_pred':r[3]*r[22]/R0,'actual':r[33]},
])
checks['actual/pred'] = checks.actual / checks.independent_pred
print(checks.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
print(f"\nRun 37 vs Run 01: {100*(r[37]/r[1]-1):+.4f} %")

df.to_csv('creme96_runs.csv', index=False)
sens.to_csv('creme96_sensitivity.csv', index=False)
with zipfile.ZipFile('figures.zip', 'w') as z:
    for f in sorted(os.listdir('.')):
        if f.startswith('fig_') and f.endswith('.png'): z.write(f)
    z.write('creme96_runs.csv'); z.write('creme96_sensitivity.csv')
try:
    from google.colab import files
    files.download('figures.zip')
except Exception as e:
    print('Saved figures.zip in the working directory.', e)