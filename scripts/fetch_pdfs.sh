#!/bin/bash
# Polite one-by-one PDF fetch on the MNIT campus network (IP-based access). Plain curl, no UA spoofing.
cd "/c/Users/Gaurav Agrawal/pet-bhet-ml/pdfs"
python -I -c "import json;[print(o['id'],o['doi']) for o in json.load(open('../data/blocked_papers.json'))]" | tr -d '\r' | while read id doi; do
  [ -s "$id.pdf" ] && { echo "$id skip (have)"; continue; }
  d=$(echo "$doi" | tr 'A-Z' 'a-z')
  case "$d" in
    10.1007/*) url="https://link.springer.com/content/pdf/$doi.pdf" ;;
    10.1039/*) land=$(curl -sIL --max-time 30 -o /dev/null -w "%{url_effective}" "https://doi.org/$doi"); url="${land/articlelanding/articlepdf}" ;;
    10.3390/*) land=$(curl -sIL --max-time 30 -o /dev/null -w "%{url_effective}" "https://doi.org/$doi"); url="${land%/}/pdf" ;;
    10.1021/*) url="https://pubs.acs.org/doi/pdf/$doi" ;;
    10.1002/*) url="https://onlinelibrary.wiley.com/doi/pdfdirect/$doi" ;;
    10.1098/*) url="https://royalsocietypublishing.org/doi/pdf/$doi" ;;
    10.1016/*) echo "$id elsevier-later $doi"; continue ;;
    *) echo "$id unknown-publisher $doi"; continue ;;
  esac
  code=$(curl -sL --max-time 90 -o "$id.tmp" -w "%{http_code}" "$url")
  if [ "$(head -c 4 "$id.tmp" 2>/dev/null)" = "%PDF" ]; then mv "$id.tmp" "$id.pdf"; echo "$id OK $(wc -c <"$id.pdf") bytes $url"; else rm -f "$id.tmp"; echo "$id FAIL http=$code $url"; fi
  sleep 6
done
