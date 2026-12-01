#!/bin/bash
# opcode census of a torch extension's device code: sass.sh <extension-name-prefix> [kernel-substring]
o=$(ls -d /root/.cache/torch_extensions/$1*/cuda.cuda.o | head -1)
echo "object: $o"
cuobjdump -sass "$o" > /tmp/sass.txt
grep -n "Function :" /tmp/sass.txt
awk -v want="${2:-}" '/Function :/ {inside = (want == "" || index($0, want) > 0)} inside && /^ +\/\*[0-9a-f]+\*\// {op=$2; if (op ~ /^@/) op=$3; sub(/\..*/, "", op); sub(/;/, "", op); n[op]++; tot++} END {for (k in n) printf "%6d %s\n", n[k], k; printf "%6d TOTAL\n", tot}' /tmp/sass.txt | sort -rn | head -45
