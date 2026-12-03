#!/usr/bin/env bash
# Rejoue toutes les experiences du rapport, dans l'ordre.
#
#   bash scripts/run_experiments.sh
#
# Duree indicative sur un portable (CPU, 10 coeurs) : environ une heure.
# Chaque etape ecrit ses resultats dans results/<campagne>/.
set -euo pipefail

PY="${PY:-python}"
run() { echo; echo "=== $* ==="; "$PY" -u -W ignore "$@"; }

# --- modeles -------------------------------------------------------------
[ -f data/models/gnn-s0.pt ] || \
  run -m hyte.cli train --config configs/train_gnn.yaml --seed 0 --ppo-steps 0
run -m hyte.cli train --config configs/train_mlp.yaml --seed 0 --ppo-steps 0
run -m hyte.cli train --config configs/train_gnn_abilene.yaml --seed 0 --ppo-steps 0

# --- campagnes -------------------------------------------------------------
for c in ${CAMPAIGNS:-trois_bras pannes fautes generalisation perceptron}; do
  run -m hyte.cli eval --campaign "configs/campaigns/$c.yaml" --quiet
done

echo; echo "Termine. Resultats dans results/."
