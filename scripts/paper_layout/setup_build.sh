#!/bin/bash
# Prepare the local pdfLaTeX build directory used by place_floats.py (default /tmp/imuhoi_paper_build):
# the two class / package files that the local TeX installation lacks, and the figure PDFs of Sec. 5.
#   bash scripts/paper_layout/setup_build.sh [BUILD_DIR]
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
B=${1:-/tmp/imuhoi_paper_build}
mkdir -p "$B/texdl" "$B/Figures"
for u in macros/latex/contrib/IEEEtran/IEEEtran.cls macros/latex/contrib/algorithm2e/tex/algorithm2e.sty; do
  f="$B/texdl/$(basename $u)"
  if [ ! -s "$f" ]; then
    for host in https://mirrors.ctan.org https://ctan.math.illinois.edu https://mirrors.mit.edu/CTAN https://ftp.fau.de/ctan; do
      curl -sS -f -L --max-time 120 -o "$f" "$host/$u" && [ -s "$f" ] && break || rm -f "$f"
    done
    [ -s "$f" ] || { echo "could not download $u"; exit 1; }
  fi
done
E="$REPO/experiments"
cp "$E/11_qualitative_selection/qualitative_overlay.pdf" \
   "$E/15_pose_encoding_map/figures/transition_supervision.pdf" \
   "$E/15_pose_encoding_map/figures/pose_encoding_map.pdf" "$E/15_pose_encoding_map/figures/pose_encoding_phase.pdf" \
   "$E/03_vc_contact_event_timing/response_curves/vc_response_curves.pdf" \
   "$E/05_contact_error_sensitivity/contact_sensitivity_obj.pdf" "$E/05_contact_error_sensitivity/contact_sensitivity_obj_full.pdf" \
   "$E/08_error_drift_curves/drift_long_horizon.pdf" \
   "$E/17_topdown_trajectories/topdown_object_trajectories.pdf" \
   "$E/13_interaction_mode_strata/interaction_modes.pdf" \
   "$E/10_state_recovery_b3/perturbation_recovery.pdf" "$E/10_state_recovery_b3/perturbation_recovery_full.pdf" "$B/Figures/"
echo "build directory ready: $B"
