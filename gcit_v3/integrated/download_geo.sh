#!/usr/bin/env bash
set -euo pipefail
D=${1:?usage: bash integrated/download_geo.sh DATA_DIR}; mkdir -p "$D"; cd "$D"
BASE=https://ftp.ncbi.nlm.nih.gov/geo/series
for G in GSE249954 GSE250117 GSE250118 GSE254832 GSE254833 GSE283752; do
 P="$BASE/${G%???}nnn/$G"; mkdir -p "$G"
 curl -fL --retry 3 "$P/soft/${G}_family.soft.gz" -o "$G/${G}_family.soft.gz.part"
 mv "$G/${G}_family.soft.gz.part" "$G/${G}_family.soft.gz"
 # Enumerate actual deposited file names, not guessed count-column assignments.
 gzip -dc "$G/${G}_family.soft.gz" | awk '/^!Series_supplementary_file(_[0-9]+)? = / {print $3}' | sort -u > "$G/urls.txt"
 while IFS= read -r U; do
   [[ "$U" == ftp://ftp.ncbi.nlm.nih.gov/* || "$U" == https://ftp.ncbi.nlm.nih.gov/* ]] || continue
   U=${U/ftp:\/\//https:\/\/}; F="$G/${U##*/}"
   curl -fL --retry 3 "$U" -o "$F.part"; mv "$F.part" "$F"
 done < "$G/urls.txt"
 # Metadata for manual mapping; keep full SOFT for provenance.
 gzip -dc "$G/${G}_family.soft.gz" | awk '/^\^SAMPLE = |^!Sample_title = |^!Sample_characteristics_ch1 = |^!Sample_supplementary_file/ ' > "$G/samples.txt"
done
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
