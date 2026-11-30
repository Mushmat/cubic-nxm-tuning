#!/usr/bin/env bash
# Converts the text of every EPS figure to outlines (vector paths), so no fonts are needed.
set -euo pipefail
cd "$(dirname "$0")/../figures"
for f in *.eps; do
  gs -q -dSAFER -dBATCH -dNOPAUSE -dNoOutputFonts -dEPSCrop -sDEVICE=eps2write -sOutputFile="$f.tmp" "$f" && mv "$f.tmp" "$f"
done
