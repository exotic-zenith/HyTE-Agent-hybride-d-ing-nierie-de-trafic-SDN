# HyTE — Agent hybride d'ingénierie de trafic SDN

**RL sur graphe qui propose, optimiseur linéaire qui vérifie.**
Projet n°3 — Module Réseaux haut débit — INSAT, RT4, 2026–2027.
Encadrant : M. Kamel Karoui.

HyTE choisit comment répartir le trafic d'un réseau SDN sur ses chemins pour
minimiser l'utilisation maximale des liens (MLU). Un réseau de neurones sur
graphe (GNN) **propose** un routage, un programme linéaire (PL) le **vérifie**
et le projette sur l'ensemble des routages admissibles, un garde-fou décide de
l'appliquer ou de **replier** sur ECMP.

Sur 900 cycles de contrôle par méthode, HyTE se place à **8,9 %** de
l'optimum théorique, contre 55,6 % pour ECMP et 27,0 % pour l'agent RL seul,
en reconfigurant le réseau 6 fois moins souvent que l'agent seul.

| Document | Emplacement |
|---|---|
| Rapport (article scientifique) | [`docs/rapport/rapport_HyTE.pdf`](docs/rapport/rapport_HyTE.pdf) |
| Conception (livrable 1) | [`docs/conception/HyTE_Livrable1_Analyse_Conception.pdf`](docs/conception/HyTE_Livrable1_Analyse_Conception.pdf) |
| Ce guide de déploiement | `README.md` |

---

## Sommaire

1. [Ce qu'il faut savoir avant de commencer](#1-ce-quil-faut-savoir-avant-de-commencer)
2. [Prérequis](#2-prérequis)
3. [Installation (simulation)](#3-installation-simulation)
4. [Vérifier l'installation](#4-vérifier-linstallation)
5. [Démonstration de bout en bout](#5-démonstration-de-bout-en-bout)
6. [Entraîner la politique](#6-entraîner-la-politique)
7. [Reproduire les résultats du rapport](#7-reproduire-les-résultats-du-rapport)
8. [Faire tourner l'agent](#8-faire-tourner-lagent)
9. [Déploiement sur un réseau SDN émulé (Mininet + Ryu)](#9-déploiement-sur-un-réseau-sdn-émulé-mininet--ryu)
10. [Déploiement avec Docker](#10-déploiement-avec-docker)
11. [Dépannage](#11-dépannage)
12. [Architecture et équipe](#12-architecture-et-équipe)
13. [Résultats](#13-résultats)
14. [Limites connues](#14-limites-connues)

---

## 1. Ce qu'il faut savoir avant de commencer

HyTE se déploie de deux façons, qui partagent exactement le même code de
décision.

| Mode | Ce qui tourne | Système | Durée d'installation |
|---|---|---|---|
| **Simulation** | Agent complet + réseau simulé par un modèle fluide | Windows, Linux ou macOS | 10 minutes |
| **Émulation SDN** | Agent + contrôleur Ryu + réseau Mininet / Open vSwitch | Linux uniquement (VM Ubuntu 22.04) | 45 minutes |

**Le mode simulation suffit pour tout reproduire** : démonstration,
entraînement, campagnes d'évaluation, figures du rapport. Le mode émulation
ajoute le vrai plan de contrôle OpenFlow et des mesures iperf3 ; il exige
Linux et les droits root, car Mininet manipule les espaces de noms réseau du
noyau.

Toutes les commandes ci-dessous se lancent **depuis la racine du dépôt**.

---

## 2. Prérequis

### Pour la simulation

| Élément | Version testée | Remarque |
|---|---|---|
| Python | 3.11 ou 3.12 | 3.10 minimum |
| pip | récent | `python -m pip install --upgrade pip` |
| Git | 2.40 ou plus | pour cloner le dépôt |
| Mémoire | 4 Go | 8 Go conseillés pour l'entraînement |
| Disque | 2 Go | PyTorch CPU en occupe environ 1 |

Aucun GPU n'est nécessaire : l'entraînement et l'inférence tournent sur CPU.

### Pour l'émulation SDN, en plus

| Élément | Version | Remarque |
|---|---|---|
| Ubuntu | 22.04 LTS | en machine virtuelle (VirtualBox, VMware) ou native |
| Mininet | 2.3.0 | paquet `mininet` |
| Open vSwitch | 2.17 | installé avec Mininet |
| iperf3 | 3.9 ou plus | génération de trafic |
| Python 3.9 | 3.9.x | **uniquement pour Ryu**, qui ne fonctionne pas au-delà |

Ressources conseillées pour la VM : 4 vCPU, 8 Go de mémoire, 20 Go de disque.

---

## 3. Installation (simulation)

### Étape 3.1 — Récupérer le code

```bash
git clone https://github.com/exotic-zenith/HyTE-Agent-hybride-d-ing-nierie-de-trafic-SDN.git
cd HyTE-Agent-hybride-d-ing-nierie-de-trafic-SDN
```

### Étape 3.2 — Créer un environnement Python isolé

Linux et macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

L'invite affiche alors `(.venv)`. Toutes les commandes suivantes supposent
cet environnement activé.

### Étape 3.3 — Installer PyTorch en version CPU

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

La version CPU pèse environ 200 Mo, contre plus de 2 Go pour la version GPU.
Le téléchargement dure quelques minutes.

### Étape 3.4 — Installer les autres dépendances

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt     # tests et second solveur PL
```

`requirements.txt` épingle les versions exactes utilisées pour le rapport :
NumPy, SciPy (solveur HiGHS), NetworkX, pandas, Matplotlib, PyYAML, PyTorch.

> **Attention à PuLP.** `requirements-dev.txt` installe PuLP **2.9.0**. Un
> `pip install pulp` sans version ramène PuLP 4, dont l'API a été réécrite et
> qui casse le contrôle croisé de l'optimum. Voir [Dépannage](#11-dépannage).

---

## 4. Vérifier l'installation

### Étape 4.1 — Lancer les tests

```bash
python -m pytest tests/ -q
```

Résultat attendu, en moins de 5 secondes :

```text
85 passed in 1.74s
```

Les 85 tests couvrent les neuf modules : contrôles de validité, programmes
linéaires, garde-fou, traduction OpenFlow, boucle de contrôle, statistiques,
et la cohérence entre le contrôleur Ryu et le script Mininet (adressage,
serveurs iperf3, attente du routage).

### Étape 4.2 — Lister les topologies disponibles

```bash
python -m hyte.cli topologies
```

```text
nom                 noeuds  liens  couples  description
abilene                 11     28      110  reelle (Internet2), 11 noeuds, 14 liens
synth-ring12            12     32      132  synthetique : anneau de 12 noeuds + 4 cordes
synth-grid4x4           16     48      240  synthetique : grille 4x4 (16 noeuds)
...
```

### Étape 4.3 — Calculer l'optimum de référence avec deux solveurs

```bash
python -m hyte.cli optimum --topology abilene --cross-check
```

```text
MLU optimale : 0.406502   (7 ms, HiGHS)
controle CBC : 0.406502   (453 ms) -> concordant
```

Deux solveurs indépendants donnent le même optimum à 10⁻⁶ près : la
formulation du PL est correcte.

---

## 5. Démonstration de bout en bout

```bash
python -m hyte.cli demo
```

Durée : environ 2 minutes. La démonstration enchaîne quatre étapes.

1. **Entraînement rapide** d'une politique sur graphe, sur Abilene.
2. **Comparaison des trois bras** de l'ablation sur la même séquence de trafic :
   ```text
   classique (ECMP)   ecart moyen a l'optimum :  88.01 %
   IA seule           ecart moyen a l'optimum :  25.80 %
   hybride            ecart moyen a l'optimum :   8.82 %
   ```
3. **Injection de fautes** : des propositions contenant une valeur non finie
   sont envoyées à l'agent ; chacune déclenche un repli sur ECMP (`FALLBACK`,
   code `V1`).
4. **Panne de lien** : un lien est coupé au cycle 4, les chemins sont
   recalculés, l'écart à l'optimum revient sous 5 %.

---

## 6. Entraîner la politique

Un modèle entraîné est fourni : `data/models/gnn-s0.pt`. Cette étape est donc
facultative.

Pour reproduire exactement le modèle évalué dans le rapport :

```bash
python -m hyte.cli train --config configs/train_gnn.yaml --seed 0 --ppo-steps 0
```

| Phase | Ce qui se passe | Durée indicative (CPU) |
|---|---|---|
| Optima de référence | Un PL résolu par état d'entraînement, mis en cache | 2 min |
| Pré-entraînement | Descente de gradient sur la MLU lissée, 80 époques | 5 min |
| Affinage PPO (optionnel) | Apprentissage par renforcement, 20 000 pas | 10 min |

Sans `--ppo-steps 0`, la configuration enchaîne un affinage PPO. Il est
fourni comme option : dans nos essais, il n'a pas amélioré l'écart à
l'optimum, et les modèles du rapport n'en ont pas bénéficié.

Le modèle est écrit dans `data/models/` avec une fiche JSON (graine,
topologies d'entraînement, empreinte SHA-256). **Un modèle dont l'empreinte ne
correspond plus à sa fiche est refusé au chargement.**

Les deux modèles de l'ablation « graphe contre perceptron » :

```bash
python -m hyte.cli train --config configs/train_mlp.yaml --ppo-steps 0
python -m hyte.cli train --config configs/train_gnn_abilene.yaml --ppo-steps 0
```

---

## 7. Reproduire les résultats du rapport

Chaque campagne est déclarée dans un fichier YAML de `configs/campaigns/`.

```bash
python -m hyte.cli eval --campaign configs/campaigns/trois_bras.yaml
```

| Campagne | Question | Durée |
|---|---|---|
| `trois_bras.yaml` | L'hybride bat-il l'IA seule et la méthode classique ? | 5 min |
| `pannes.yaml` | En combien de temps le réseau se rétablit-il après une panne ? | 3 min |
| `fautes.yaml` | Le garde-fou réagit-il à chaque type de faute ? | 3 min |
| `generalisation.yaml` | Que vaut l'agent sur des topologies jamais vues ? | 10 min |
| `perceptron.yaml` | La représentation par graphe apporte-t-elle quelque chose ? | 3 min |
| `classiques.yaml` | Test rapide de la chaîne d'évaluation, sans modèle | 30 s |

Pour tout rejouer d'un coup, modèles compris (environ une heure) :

```bash
bash scripts/run_experiments.sh
```

Chaque campagne écrit dans `results/<campagne>/` :

| Fichier | Contenu |
|---|---|
| `cycles.csv` | Une ligne par cycle de contrôle : MLU, écart, décision, latences |
| `summary.json` | Moyennes, intervalles de confiance à 95 %, tests de Wilcoxon |
| `report.txt` | Le même résumé, lisible en console |
| `campaign.json` | La déclaration exacte de la campagne, pour la rejouer |
| `fig_*.png` | Les figures du rapport |

Les figures se régénèrent depuis le CSV, sans relancer la campagne :

```bash
python -m hyte.cli figures --results results/trois_bras
```

---

## 8. Faire tourner l'agent

```bash
python -m hyte.cli run --mode hybride --topology abilene --cycles 20
```

| Option | Valeurs | Défaut |
|---|---|---|
| `--mode` | `hybride`, `ia_seule`, `ecmp`, `spf`, `oracle` | `hybride` |
| `--backend` | `sim` (simulation), `ryu` (contrôleur réel) | `sim` |
| `--topology` | nom embarqué ou fichier `.graphml` / `.xml` | `abilene` |
| `--model-id` | modèle de `data/models/` | `gnn-s0` |
| `--load` | charge cible du trafic, entre 0 et 1 | `0.7` |
| `--period` | période de la boucle de contrôle, en secondes | `5.0` |

Chaque ligne affichée est un cycle de la boucle MAPE-K :

```text
cycle action     raisons        MLU   churn  conf   latence
    1 APPLY      S3,A0        0.520   0.200  1.00     82 ms
    2 HOLD       G1           0.505   0.131  0.96     42 ms
```

Les codes de raison expliquent chaque décision du garde-fou : `A0` gain
suffisant, `G1` gain sous le seuil de 5 %, `S1` à `S3` règles de stabilité,
`V1` proposition rejetée, `E1` urgence. La liste complète est dans
`hyte/m5_shield/shield.py`.

---

## 9. Déploiement sur un réseau SDN émulé (Mininet + Ryu)

Cette partie exige **Linux et les droits root**. Trois terminaux sont
nécessaires : un pour le contrôleur, un pour Mininet, un pour l'agent.

> **État de validation.** Les étapes 9.1 à 9.8 ont été exécutées de bout en
> bout sur Ubuntu 24.04 (Mininet 2.3.0, Open vSwitch 3.3, Ryu 4.34), dont une
> fois à partir d'un contrôleur neuf, comme dans la vidéo : les 11
> commutateurs se connectent, les 28 liens sont découverts, et l'agent hybride
> fait passer la MLU de 0,606 (ECMP) à 0,375 sous 114 flux iperf3, sans repli.
> Ce premier passage a révélé quatre défauts, corrigés et couverts par
> `tests/test_sdn_consistency.py`. Seule l'étape 9.9 (panne) n'a pas encore
> été rejouée sur le banc.

### Étape 9.1 — Préparer la machine

```bash
sudo apt update
sudo apt install -y mininet openvswitch-switch iperf3 python3-venv git
sudo systemctl enable --now openvswitch-switch
sudo mn --test pingall          # vérifie Mininet : doit afficher 0% dropped
sudo mn -c                      # nettoie après le test
```

### Étape 9.2 — Installer l'agent

Suivre les étapes 3.1 à 3.4 sur la machine Linux, **avec une différence à l'étape 3.2** :
l'environnement doit voir le module `mininet` installé par `apt` dans le
Python du système. On le crée donc ainsi :

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -c "import mininet; print('mininet visible')"
```

### Étape 9.3 — Installer le contrôleur Ryu (Python 3.9)

Ryu 4.34 ne fonctionne pas au-delà de Python 3.9 : il lui faut son propre
environnement. Ubuntu 24.04 ne fournit plus Python 3.9 ; `uv` le télécharge
dans le dossier de l'utilisateur, sans droits root ni dépôt supplémentaire :

```bash
.venv/bin/pip install uv
.venv/bin/uv python install 3.9
.venv/bin/uv venv -p 3.9 --seed .venv-ryu
```

Sous Ubuntu 22.04, on peut aussi passer par le dépôt deadsnakes
(`sudo add-apt-repository -y ppa:deadsnakes/ppa`, puis
`sudo apt install -y python3.9 python3.9-venv` et `python3.9 -m venv .venv-ryu`).

Puis, dans les deux cas :

```bash
source .venv-ryu/bin/activate
pip install "setuptools<58" wheel "pbr<6"
pip install --no-build-isolation eventlet==0.30.2 dnspython==1.16.0 ryu==4.34
ryu-manager --version                  # ryu-manager 4.34
deactivate
```

Les trois précautions sont nécessaires : sans `--no-build-isolation`, pip
compile Ryu avec un setuptools récent (`AttributeError: ... get_script_args`) ;
sans `pbr<6`, la version calculée est `0.0.0` et pip rejette le paquet.

### Étape 9.4 — Terminal 1 : démarrer le contrôleur

```bash
source .venv-ryu/bin/activate
export HYTE_API_TOKEN=$(openssl rand -hex 16)
export HYTE_LINK_MBPS=10               # doit valoir capacité x --scale (voir 9.5)
export HYTE_STATE_FILE=$PWD/results/mininet/last_config.json   # /data n'existe que sous Docker
echo "$HYTE_API_TOKEN" > .hyte_token   # pour l'agent, au terminal 3
ryu-manager --observe-links \
  --ofp-tcp-listen-port 6653 --wsapi-host 127.0.0.1 --wsapi-port 8080 \
  hyte/m6_execution/controller/hyte_controller.py
```

Attendre la ligne `HyTE : controleur demarre`.

### Étape 9.5 — Terminal 2 : démarrer le réseau émulé

```bash
source .venv/bin/activate
sudo -E env "PATH=$PATH" python -m hyte.m1_testbed.mininet_topo \
  --topology abilene --controller 127.0.0.1:6653 --scale 0.01 --duration 300
```

`--scale 0.01` divise les capacités par 100 : un lien de 1 Gbit/s devient
10 Mbit/s, débit que Mininet tient sur un seul hôte. C'est pourquoi
`HYTE_LINK_MBPS` vaut 10 à l'étape 9.4.

Le script démarre les commutateurs, attend qu'ils soient connectés au
contrôleur (le terminal 1 affiche `HyTE : commutateur N connecte` pour les 11),
laisse 8 s à la découverte des liens et pré-remplit les tables ARP. Il affiche
alors :

```text
*** attente du routage : lancer maintenant l'agent (README, etape 9.7)
```

Les commutateurs sont en `fail-secure` : sans règles, ils jettent tout, et un
client iperf3 lancé trop tôt abandonne. Le script attend donc que l'agent ait
installé son routage ECMP de départ (jusqu'à 5 minutes, `--routing-timeout`),
puis rejoue la matrice de trafic : 110 flux UDP, un par couple, et 4 flux TCP,
chacun avec son propre serveur iperf3.

> **Ne pas lancer `sudo mn -c` pendant l'essai** : la commande tue aussi
> `ryu-manager`. La garder pour le nettoyage final (étape 9.10).

### Étape 9.6 — Vérifier le plan de contrôle

Dans un autre terminal :

```bash
curl -s http://127.0.0.1:8080/hyte/v1/health
# {"ok": true, "switches": 11, "links_up": 28, ...}
```

### Étape 9.7 — Terminal 3 : lancer l'agent sur le vrai réseau

```bash
source .venv/bin/activate
export HYTE_API_TOKEN=$(cat .hyte_token)
python -m hyte.cli run --backend ryu --mode hybride --cycles 20
```

L'agent installe d'abord le routage ECMP, ce qui débloque le trafic du
terminal 2, puis lit les compteurs et décide à chaque cycle. Sortie obtenue sur
Abilene sous 114 flux :

```text
cycle action     raisons          MLU   churn  conf   latence
    1 HOLD       D1             0.606   0.297  0.97    4188 ms
    3 APPLY      E1             0.380   0.277  0.97    3542 ms
    6 HOLD       G1             0.412   0.126  0.95    3660 ms
   17 APPLY      A0             0.385   0.092  0.97    3786 ms
```

Les premiers cycles voient la MLU d'ECMP (0,606) ; l'agent applique une
reconfiguration d'urgence (`E1`), puis conserve la configuration tant que le
gain reste sous 5 % (`G1`). Les latences de plusieurs secondes et les codes
`D1` (échéance dépassée) viennent de la charge : les quelque 250 processus iperf3
occupent tous les cœurs de la machine. Le contrôleur, lui, répond en quelques
millisecondes. La charge tient au nombre de processus (un client et un
serveur par flux), pas au débit : le réseau ne porte que 20 Mbit/s.

### Étape 9.8 — Observer les règles installées

```bash
sudo ovs-ofctl -O OpenFlow13 dump-groups s1    # groupes SELECT : un seau par chemin
sudo ovs-ofctl -O OpenFlow13 dump-flows s1     # règles d'entrée et de transit MPLS
```

Chaque groupe SELECT porte un seau par chemin candidat, avec un poids
proportionnel à la part de trafic. Extrait obtenu sur s1 :

```text
 group_id=6,type=select,bucket=weight:500,actions=push_mpls:0x8847,set_field:101->mpls_label,output:2,bucket=weight:500,actions=push_mpls:0x8847,set_field:109->mpls_label,output:3
 ... priority=200,mpls,mpls_label=115 actions=pop_mpls:0x0800,output:1
```

Le groupe 6 répartit son trafic à parts égales sur deux chemins ; la dernière
règle retire l'étiquette des paquets arrivés à destination et les livre à
l'hôte, sur le port 1. Les commutateurs de cœur commutent sur
l'étiquette MPLS du chemin.

### Étape 9.9 — Provoquer une panne

Dans la console Mininet (lancer l'étape 9.5 avec `--cli`) :

```text
mininet> link s1 s2 down
```

Le contrôleur retire aussitôt les seaux concernés (réaction réflexe), puis
l'agent lance un cycle d'urgence (code `E1`).

Attention : avec `--cli`, la console ne s'ouvre qu'après le trafic. Pour
couper un lien pendant que l'agent tourne, passer par Open vSwitch depuis un
autre terminal, par exemple `sudo ovs-ofctl mod-port s1 s1-eth2 down` (non encore testé sur le banc).

### Étape 9.10 — Nettoyer

```bash
sudo mn -c
```

---

## 10. Déploiement avec Docker

Le contrôleur et l'agent ont chacun leur image ; Mininet reste sur l'hôte,
car il a besoin du noyau.

```bash
docker compose build
echo "HYTE_API_TOKEN=$(openssl rand -hex 16)" > .env
echo "HYTE_LINK_MBPS=10" >> .env

docker compose up -d controller               # plan de contrôle
docker compose run --rm agent demo            # démonstration en simulation
docker compose run --rm agent run --backend ryu --mode hybride
```

Pour le journal explicatif par modèle de langage local (optionnel) :

```bash
docker compose --profile llm up -d llm
docker compose exec llm ollama pull llama3.2:3b
```

---

## 11. Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `TypeError: LpVariable.__init__() got an unexpected keyword argument 'lowBound'` | PuLP 4 installé | `pip install "pulp==2.9.0"` |
| `controle CBC : ignore` | PuLP absent : le contrôle croisé est sauté | `pip install -r requirements-dev.txt` |
| `ModuleNotFoundError: No module named 'torch'` | PyTorch non installé | étape 3.3 |
| `ModuleNotFoundError: No module named 'hyte'` | commande lancée hors de la racine du dépôt | `cd` à la racine, puis relancer |
| `make: command not found` sous Windows | `make` n'existe pas sous Windows | utiliser les commandes `python -m hyte.cli ...` de ce guide |
| Ryu : `AttributeError` dans eventlet | Python 3.10 ou plus pour Ryu | environnement Python 3.9 dédié (étape 9.3) |
| Mininet : `Exception: Error creating interface pair` | reste d'une exécution précédente | `sudo mn -c` |
| Contrôleur : `switches: 0` | commutateurs non connectés au port 6653 | vérifier `--controller 127.0.0.1:6653` et que Ryu écoute |
| Ryu : `AttributeError: ... get_script_args` à l'installation | pip compile Ryu avec un setuptools récent | `pip install "setuptools<58"`, puis `--no-build-isolation` (étape 9.3) |
| Ryu : `inconsistent version: expected '4.34', but metadata has '0.0.0'` | `pbr` absent ou trop récent | `pip install "pbr<6"` (étape 9.3) |
| Mininet : `aucun routage installe apres 300 s` | l'agent n'a pas été lancé | lancer l'étape 9.7 pendant l'attente |
| Contrôleur : `ryu-manager` disparu en cours d'essai | `sudo mn -c` lancé pendant l'essai | relancer l'étape 9.4 ; garder `mn -c` pour la fin |
| Agent : beaucoup de `D1` (échéance dépassée) | machine saturée par iperf3 (un client et un serveur par flux) | fermer les autres applications ; les décisions restent valides, seule la cadence souffre |
| Agent : `HTTP 401` | jeton absent ou différent | même `HYTE_API_TOKEN` pour le contrôleur et l'agent |
| Agent : `HTTP 422` | configuration référençant un lien inactif | normal juste après une panne : le cycle suivant recalcule |
| Utilisations toutes proches de 0 ou supérieures à 1 | `HYTE_LINK_MBPS` incohérent avec `--scale` | `HYTE_LINK_MBPS` = capacité réelle × `--scale` |

---

## 12. Architecture et équipe

```text
                     M1 banc d'essai (topologies, trafic, Mininet)
                                  |
   +----------------------------- v ------------------------------+
   |              M8 orchestrateur : boucle MAPE-K                |
   |                                                              |
   |   M2 perception -> M3 décision -> M4 vérification -> M5      |
   |   (tomogravité)    (GNN + PPO)    (PL, contrôles)    garde-  |
   |                                                      fou     |
   +----------------------------- | ------------------------------+
                                  | configuration / événements
                                  v
              M6 exécution SDN -- contrôleur Ryu -- Mininet / Open vSwitch

   M7 journal explicatif (asynchrone)        M9 évaluation (campagnes)
```

Les huit interfaces entre modules sont toutes définies dans
`hyte/contracts.py` : c'est le contrat gelé en semaine 2 du projet.

| Rôle | Membre | Module | Dossier |
|---|---|---|---|
| T1 chef de projet, intégrateur | Rebah Idriss | M8 orchestrateur | `hyte/m8_orchestrator/`, `hyte/contracts.py`, `hyte/cli.py` |
| T2 banc d'essai, reproductibilité | Frikha Mohamed Mehdi | M1 banc d'essai | `hyte/m1_testbed/`, `Dockerfile`, `docker-compose.yml` |
| T3+T4 évaluation, rédaction | Jebali Fares | M9 évaluation, M7 | `hyte/m9_evaluation/`, `hyte/m7_explain/`, `docs/` |
| T5 optimum et vérificateur | Chikhaoui Khalil | M4 vérification | `hyte/m4_verification/` |
| T6 agent RL sur graphe | Bouzidi Ala | M3 décision | `hyte/m3_decision/` |
| T7 déploiement SDN | Lakhdhar Dhiya | M6 exécution | `hyte/m6_execution/` |
| T8 trafic, pannes, garde-fous | Guedri Rayen | M2 perception, M5 garde-fou | `hyte/m2_perception/`, `hyte/m5_shield/` |

```text
.
├── hyte/                   code de l'agent (9 modules)
├── tests/                  85 tests
├── configs/                entraînement et campagnes (YAML)
├── data/models/            modèles entraînés et leurs fiches
├── scripts/                expériences, données, fixtures
├── contracts/fixtures/     exemples JSON des interfaces
├── docker/                 image du contrôleur Ryu
└── docs/                   rapport, conception, scripts des vidéos
```

---

## 13. Résultats

Campagne `trois_bras.yaml` : 3 topologies × 5 graines × 3 charges × 20 cycles,
soit 900 cycles par méthode (45 exécutions appariées), intervalles de confiance à 95 %.

![Écart à l'optimum par méthode](docs/figures/fig_ecart_optimum.png)

| Méthode | Écart à l'optimum | IC 95 % | Victoires contre ECMP | Reconfigurations / exécution |
|---|---|---|---|---|
| Plus court chemin | 72,8 % | [69,8 ; 75,8] | 31,7 % | 20,0 |
| ECMP (classique) | 55,6 % | [53,9 ; 57,3] | — | 20,0 |
| IA seule | 27,0 % | [25,7 ; 28,4] | 93,2 % | 20,0 |
| **HyTE (hybride)** | **8,9 %** | **[8,5 ; 9,4]** | **100 %** | **3,4** |
| HyTE sans garde-fou (ablation) | 7,0 % | [6,6 ; 7,4] | 100 % | 15,4 |
| Oracle PL (borne) | 5,4 % | [5,2 ; 5,7] | 100 % | 20,0 |

- HyTE est **6 fois plus proche de l'optimum qu'ECMP** et **3 fois plus que
  l'agent RL seul** (test de Wilcoxon apparié, p < 10⁻⁴).
- L'oracle PL est meilleur sur la MLU mais déplace jusqu'à **83 %** du trafic
  d'un cycle à l'autre ; HyTE ne dépasse pas 28,2 %.
- **Le garde-fou a un prix, assumé.** Sans lui, l'écart descend à 7,0 %, mais
  le réseau est reconfiguré 4,5 fois plus souvent (15,4 fois par exécution au
  lieu de 3,4) et le churn maximal passe de 28 à 40 %. Le garde-fou échange
  donc 1,9 point d'écart contre la stabilité ; le compromis se règle par le
  seuil d'hystérésis (voir le rapport, section « Le prix de la stabilité »).
- Le surcoût de la vérification et du garde-fou est de **16 ms par cycle**,
  pour une période de contrôle de 5 s.

Autres campagnes (détail et analyse dans le [rapport](docs/rapport/rapport_HyTE.pdf)) :

| Campagne | Résultat principal |
|---|---|
| `generalisation.yaml` (3 topologies jamais vues) | IA seule 36,0 %, **HyTE 11,5 %**, ECMP 64,2 % ; HyTE bat ECMP dans 100 % des cycles |
| `pannes.yaml` (lien coupé au cycle 8) | HyTE 9,2 % contre 22,6 % (IA seule) et 46,3 % (ECMP) |
| `fautes.yaml` (7 types de fautes) | **105 fautes sur 105** arrêtées avant le plan de données |
| `perceptron.yaml` (Abilene seule) | Sur sa topologie, le perceptron seul (9,1 %) bat le GNN seul (23,9 %) ; avec vérification, 8,6 % contre 7,0 %. L'atout du GNN est de servir toute topologie. |

---

## 14. Limites connues

- **Émulation SDN validée sur une seule machine** : les étapes 9.1 à 9.8 ont
  tourné de bout en bout, mais la panne (9.9) n'a pas été rejouée, et 114 flux
  iperf3 saturent un poste de 16 cœurs.
  Le contrôleur ne recharge pas sa dernière configuration à son redémarrage.
- **Généralisation partielle** : sur des topologies jamais vues, la politique
  seule reste loin de l'optimum ; c'est le vérificateur PL qui rattrape
  l'écart. Le rapport le chiffre.
- **Topologies synthétiques** : seule Abilene est une topologie réelle
  embarquée. `scripts/fetch_data.py` télécharge les topologies Topology Zoo et
  explique comment obtenir les matrices SNDlib.
- **Estimation de la matrice de trafic** : 12 à 15 % d'erreur relative, au-dessus
  de la cible de 10 % ; elle coûte environ 1 point d'écart à l'optimum.

---

## Licence et citation

Projet académique réalisé à l'INSAT (Université de Carthage) dans le cadre du
module Réseaux haut débit, 2026–2027.
