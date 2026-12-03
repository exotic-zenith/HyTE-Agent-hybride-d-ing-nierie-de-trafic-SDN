# Raccourcis du projet HyTE.
#
#   make install     dependances
#   make test        tests unitaires, de proprietes et de contrat
#   make demo        demonstration de bout en bout
#   make train       entraine la politique sur graphe
#   make eval        ablation a trois bras + pannes + fautes
#   make all         enchaine entrainement et evaluation
#
# Tout est reproductible : les graines sont fixees dans les fichiers de
# configuration, et une campagne se relance a l'identique (EF-21).

PY ?= python
SEED ?= 0

.PHONY: help install install-dev test lint demo train train-mlp eval \
        eval-pannes eval-fautes figures all clean docker-build

help:
	@grep -E '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) \
	 | awk 'BEGIN{FS=":.*?## "}{printf "  %-16s %s\n", $$1, $$2}'

install: ## installe les dependances de l'agent
	$(PY) -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.txt

install-dev: ## installe aussi pytest et le second solveur
	$(PY) -m pip install -r requirements-dev.txt

test: ## lance la suite de tests
	$(PY) -m pytest tests/ -q

test-verbose: ## tests avec le detail
	$(PY) -m pytest tests/ -v

demo: ## demonstration de bout en bout (quelques minutes)
	$(PY) -m hyte.cli demo --cycles 10 --epochs 40

topologies: ## liste les topologies disponibles
	$(PY) -m hyte.cli topologies

optimum: ## optimum PL de reference, verifie par deux solveurs
	$(PY) -m hyte.cli optimum --topology abilene --cross-check

train: ## entraine la politique sur graphe
	$(PY) -m hyte.cli train --config configs/train_gnn.yaml --seed $(SEED)

train-mlp: ## entraine la variante perceptron (ablation graphe/perceptron)
	$(PY) -m hyte.cli train --config configs/train_mlp.yaml --seed $(SEED)

eval: ## ablation a trois bras
	$(PY) -m hyte.cli eval --campaign configs/campaigns/trois_bras.yaml

eval-pannes: ## campagne de resilience
	$(PY) -m hyte.cli eval --campaign configs/campaigns/pannes.yaml

eval-fautes: ## campagne d'injection de fautes
	$(PY) -m hyte.cli eval --campaign configs/campaigns/fautes.yaml

figures: ## regenere les figures depuis les CSV
	$(PY) -m hyte.cli figures --results results/trois_bras

all: train eval eval-pannes eval-fautes ## tout enchainer

docker-build: ## construit les deux images
	docker compose build

clean: ## efface les resultats et les caches
	rm -rf results/* .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
