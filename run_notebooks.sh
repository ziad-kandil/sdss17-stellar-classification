#!/usr/bin/env bash
# Executes the SDSS17 pipeline notebooks 01 -> 05 in place (about 30 min on one CPU core).
# Requires the dataset at data/star_classification.csv (or SDSS17_DATA set) - see README.
set -euo pipefail
cd "$(dirname "$0")"
for nb in notebooks/01_Data_Analysis_EDA.ipynb \
          notebooks/02_EMeans_Clustering.ipynb \
          notebooks/03_CatBoost_Optuna_MLflow.ipynb \
          notebooks/04_LightGBM_Optuna_MLflow.ipynb \
          notebooks/05_Model_Comparison_and_Final_Model.ipynb; do
  echo "=== executing $nb ==="
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
echo "Done. Launch the app with:  streamlit run app.py"
