set -e
# Remove the per-IP folders created by process.sh so it can be re-run without
# appending duplicate rows. The downloaded UNSW-NB15_*.csv files are kept.
OUT=../../datasets/unsw-nb15
if [ ! -d "$OUT" ]; then
    echo "Nothing to flush: $OUT does not exist"
    exit 0
fi
count=0
for d in "$OUT"/*/; do
    [ -d "$d" ] || continue
    rm -rf "$d"
    count=$((count + 1))
done
echo "Removed $count IP folders from $OUT"
