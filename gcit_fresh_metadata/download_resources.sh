#!/usr/bin/env bash
# Run on VALAR; fresh downloads only. No graph filtering at this stage.
set -u
DATA=${1:?Usage: bash download_resources.sh /absolute/data/path}
mkdir -p "$DATA/mapping" "$DATA/interactomes"
report="$DATA/interactomes/download_sources.tsv"
if [[ ! -e "$report" ]]; then printf 'file\turl\tutc_download\tsha256\n' > "$report"; fi
fail=0
fetch() {
 local dest=$1 url=$2
 if [[ -e "$dest" ]]; then
   # Do not overwrite frozen resources. Verify previous recorded hash.
   local expected actual
   expected=$(awk -F '\t' -v p="$dest" -v u="$url" '$1==p&&$2==u{print $4}' "$report" | tail -n 1)
   actual=$(sha256sum "$dest" | awk '{print $1}')
   if [[ -n "$expected" && "$actual" == "$expected" ]]; then echo "ALREADY_VERIFIED $dest"; return; fi
   echo "FAIL existing unverified $dest"; fail=1; return
 fi
 if curl -fL --retry 2 --connect-timeout 20 --max-time 1800 "$url" -o "$dest.part"; then
   case "$dest" in
    *.gz) gzip -t "$dest.part" || { echo "FAIL gzip $dest"; fail=1; return; };;
    *.zip) unzip -tq "$dest.part" || { echo "FAIL zip $dest"; fail=1; return; };;
    *) [[ -s "$dest.part" ]] && ! head -c 512 "$dest.part" | grep -qiE '<!doctype html|<html' || { echo "FAIL text $dest"; fail=1; return; };;
   esac
   mv "$dest.part" "$dest" || { fail=1; return; }
   printf '%s\t%s\t%s\t%s\n' "$dest" "$url" "$(date -u +%FT%TZ)" "$(sha256sum "$dest" | awk '{print $1}')" >> "$report"
   echo "PASS $dest"
 else echo "FAIL download $dest"; fail=1; fi
}
fetch "$DATA/mapping/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz" 'https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_43/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz'
fetch "$DATA/mapping/hgnc_complete_set.txt" 'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt'
fetch "$DATA/interactomes/9606.protein.links.v12.0.txt.gz" 'https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz'
fetch "$DATA/interactomes/9606.protein.aliases.v12.0.txt.gz" 'https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz'
fetch "$DATA/interactomes/9606.protein.info.v12.0.txt.gz" 'https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz'
fetch "$DATA/interactomes/hippie_v2_3.txt.gz" 'https://cbdm-01.zdv.uni-mainz.de/hippie/downloads/hippie_v2_3.txt.gz'
fetch "$DATA/interactomes/BIOGRID-ORGANISM-4.4.240.tab3.zip" 'https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.240/BIOGRID-ORGANISM-4.4.240.tab3.zip'
fetch "$DATA/interactomes/omnipath_snapshot.tsv" 'https://omnipathdb.org/interactions?datasets=omnipath&organisms=9606&genesymbols=yes&fields=sources,references&format=tsv'
fetch "$DATA/interactomes/intact_snapshot.zip" 'https://ftp.ebi.ac.uk/pub/databases/intact/current/psimitab/intact.zip'
if [[ "$fail" == 0 ]]; then echo RESOURCE_DOWNLOAD_PASS; else echo RESOURCE_DOWNLOAD_INCOMPLETE; fi
exit "$fail"
