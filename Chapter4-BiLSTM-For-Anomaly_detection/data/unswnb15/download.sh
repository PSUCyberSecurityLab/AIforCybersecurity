set -e
# The original cloudstor.aarnet.edu.au host was decommissioned in 2023, so the
# raw CSVs are pulled from the public Kaggle mirror instead. Uses curl rather
# than wget since curl ships with Windows/Git Bash.
OUT=../../datasets/unsw-nb15
mkdir -p "$OUT"
curl -L --fail -o "$OUT/unsw-nb15.zip" https://www.kaggle.com/api/v1/datasets/download/mrwellsdavid/unsw-nb15
# UNSW-NB15_1.csv ... UNSW-NB15_4.csv
unzip -o -j "$OUT/unsw-nb15.zip" UNSW-NB15_1.csv UNSW-NB15_2.csv UNSW-NB15_3.csv UNSW-NB15_4.csv -d "$OUT"
rm "$OUT/unsw-nb15.zip"
