#!/bin/bash
# BananaSeg runs of the final setting on the images listed in runs/final_r1_todo.txt (in the paper: run 1 on all
# 200 images; runs 2 and 3 on the 183 non-tuning images, the 17 tuning images having been run before). Command:
# automatic mode, final sample description, vesicle and
# ribosome helpers excluded, thinking high, 2K, strict. Images that already have labels.tif are skipped, so the
# script can be re-run to fill failures. Token usage is recorded per request (NNNN_params.json) and per run.
# usage: run_ensemble.sh [1|2|3 ...]   (default: 2 3, run concurrently); needs GEMINI_API_KEY
L=~/dataset/159_nagao_llps
CTX="$(cat "$(dirname "$0")/ctx_final.txt")"
run() {
  out=$L/runs/final_r$1; mkdir -p "$out"
  files=()
  while read -r s; do [ -f "$out/$s/labels.tif" ] || files+=("$L/input_blind/$s.png"); done < $L/runs/final_r1_todo.txt
  echo "run $1: ${#files[@]} images to do"
  [ ${#files[@]} -eq 0 ] && return
  GEMINI_API_KEY="${GEMINI_API_KEY:?set GEMINI_API_KEY}" bananaseg "${files[@]}" \
    --mode auto --target "mitochondria, endoplasmic reticulum" --context "$CTX" --exclude-helpers "vesicle,ribosome" \
    --thinking high --size 2K --strict --workers 4 --out "$out" > $L/runs/final_r$1_full.log 2>&1
  echo "run $1 finished: $(ls $out/*/labels.tif 2>/dev/null | wc -l) of 200 images have labels"
}
for r in ${@:-2 3}; do run "$r" & done
wait
