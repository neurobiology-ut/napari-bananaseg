#!/bin/bash
# One fully automatic BananaSeg run per ground-truth field (fields from fetch_gt_fields.py). Same targets,
# options and one-sentence descriptions for every volume (pixel size stated per volume); no per-field tuning.
# Usage: run_gt_fields.sh [OUT] [MAX_HELPERS] [FIELD ...]   (defaults: runs/r1, 4, all fields)
# Fig. 1e (14 Dec 2026): run_gt_fields.sh runs/r2_max3 3 jrc_mus-liver_crop145 jrc_fly-mb-1a_crop120 jrc_mus-heart-1_crop452 jrc_zf-cardiac-1_crop378
cd ~/dataset/160_public/gt
desc() {
  case "$1" in
    jrc_mus-liver_*)    echo "FIB-SEM image of mouse liver tissue, 8 nm/pixel, membranes appear dark." ;;
    jrc_fly-mb-1a_*)    echo "FIB-SEM image of Drosophila brain (mushroom body), 4 nm/pixel, membranes appear dark." ;;
    jrc_mus-heart-1_*)  echo "FIB-SEM image of mouse heart tissue, 8 nm/pixel, membranes appear dark." ;;
    jrc_zf-cardiac-1_*) echo "FIB-SEM image of zebrafish heart tissue, 8 nm/pixel, membranes appear dark." ;;
  esac
}
OUT=${1:-runs/r1}; MAXH=${2:-4}; shift 2 2>/dev/null
FIELDS=$( [ $# -gt 0 ] && printf "%s.png\n" "$@" || ls *.png | grep -v "_gt_" )
for f in $FIELDS; do
  n="${f%.png}"
  GEMINI_API_KEY="${GEMINI_API_KEY:?set GEMINI_API_KEY}" bananaseg "$f" \
    --mode auto --target "mitochondria, endoplasmic reticulum, nucleus" --context "$(desc "$n")" \
    --stretch 1,99.8 --strict --size 2K --thinking high --max-helpers "$MAXH" --out "$OUT" &
done
wait
