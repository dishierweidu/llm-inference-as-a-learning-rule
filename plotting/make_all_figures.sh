#!/bin/sh
# Regenerate the data figures of the manuscript from the supplement. Needs Python with NumPy and Matplotlib.
# usage: sh make_all_figures.sh <output directory>
set -e
HERE=$(cd "$(dirname "$0")" && pwd); SUPP=$(dirname "$HERE"); OUT=${1:-"$HERE/figures"}; mkdir -p "$OUT"
python "$HERE/make_figure1.py" "$SUPP/scripts" "$OUT/fig1_protocol.pdf"
for pair in risk_checkpoints:fig2_risk_checkpoints blocks:fig_blocks complete_searches:fig3_complete_searches same_state:fig4_same_state geometry_gaps:fig5_geometry_gaps streak:fig_streak recovery:fig_recovery needs:fig_needs early_curves:fig7_early_curves fitted_functions:fig6_fitted_functions; do
  python "$HERE/make_figure_${pair%%:*}.py" "$SUPP" "$OUT/${pair##*:}.pdf"
done
python "$HERE/make_figure_pilot.py" "$SUPP" "$OUT/fig_pilot.pdf"
