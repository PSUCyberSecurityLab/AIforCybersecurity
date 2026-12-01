#!/bin/bash
# Create a small version of the UNSW-NB15 per-IP flow files (first 3000 lines each).
# Usage: bash data/unswnb15/small-dset.sh [N_LINES]
# Output: datasets/unsw-small/<ip>/flow_{from,to}_this.csv

N=${1:-3000}

# Run from the project root regardless of where the script is invoked
cd "$(dirname "$0")/../.." || exit 1

for dir in datasets/unsw-nb15/*/; do
    ip=$(basename "$dir")

    for f in flow_from_this.csv flow_to_this.csv flows.csv; do
        src="datasets/unsw-nb15/$ip/$f"
        # Some IPs lack some of these files
        [ -f "$src" ] || continue
        mkdir -p "datasets/unsw-small/$ip"
        head -n "$N" "$src" > "datasets/unsw-small/$ip/$f"
    done
done
