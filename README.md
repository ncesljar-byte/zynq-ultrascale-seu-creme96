# zynq-ultrascale-seu-creme96


# Sensitivity of Zynq UltraScale+ FPGA Upset Rates to Device and Orbit Parameters (CREME96)

ENGR-E399/599 Final Mini Project, Nora Cesljarev, December 2026

## Summary
CREME96 direct-ionization SEU rate sensitivity study of the Xilinx Zynq
UltraScale+ XCZU9EG configuration memory, using the heavy-ion Weibull fit
from Koga et al., 2018 (REDW). 34 runs, one factor varied at a time.

## Baseline
450 km, 51.6 deg, solar minimum GCR, 100 mils Al, quiet geomagnetic conditions.
Weibull: L0 = 1.29, W = 20, s = 1, sigma_sat = 2e-10 cm2/bit. RPP 0.14 x 0.14 x 1 um.
2.1e8 configuration bits.

## Contents
- analysis/: Python script and notebook that produce all figures and tables
- data/creme96_runs.csv: all 34 runs (rate per bit and per device per day)
- data/creme96_sensitivity.csv: sensitivity table
- figures/: figures used in the presentation
- creme96_inputs_outputs/: CREME96 HUP files for each run
- notebook/lab_notebook.pdf: lab notebook

## How to reproduce
1. CREME96 chain per run: GTRN -> FLUX -> TRANS -> LETSPEC -> HUP
   (settings are in the lab notebook and in each .HUP header).
2. Analysis: pip install numpy pandas matplotlib scipy, then
   python analysis/creme96_seu_analysis.py

## Notes
- Run 17 used 1 mil in place of 0.
- Runs 24 and 25 (SPE) are event rates, not mission averages.
- Absolute rates depend on the assumed sensitive volume depth.

## Reference
R. Koga et al., "Heavy ion and proton induced single event effects on Xilinx
Zynq UltraScale+ field programmable gate array (FPGA)," in Proc. IEEE REDW,
Waikoloa, HI, USA, Jul. 2018, pp. 1-5, doi: 10.1109/NSREC.2018.8584319.
EOF

printf "__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.DS_Store\n" > .gitignore
