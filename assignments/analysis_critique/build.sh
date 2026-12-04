#!/usr/bin/env bash
# Usage: ./build.sh <version-folder>  -> renders <folder>/critique.md to <folder>/Analysis_Critique.pdf
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; dir="$here/$1"
html="$(mktemp --suffix=.html)"
pandoc "$dir/critique.md" -s --css "$here/style.css" --embed-resources --metadata pagetitle="46-924 Analysis Critique" -o "$html"
HTML="$html" OUT="$dir/Analysis_Critique.pdf" node -e "
const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://'+process.env.HTML);await p.pdf({path:process.env.OUT,format:'Letter',
margin:{top:'0.9in',bottom:'0.9in',left:'0.9in',right:'0.9in'}});await b.close()})()"
rm -f "$html"; echo "built $dir/Analysis_Critique.pdf"
