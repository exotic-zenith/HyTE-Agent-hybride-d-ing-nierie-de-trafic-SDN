# Vidéo 1 : installation et tests de HyTE (durée cible : 9 min 30)

Script de tournage pour la vidéo d'installation et de test demandée dans le
livrable final (10 minutes au maximum). Chaque bloc donne le minutage, ce qui
s'affiche à l'écran et le texte à dire. Les durées de commande indiquées ont
été mesurées sur un portable sans GPU.

## Préparation (avant d'enregistrer)

- Écran en 1920×1080, terminal en police 16 pt minimum, thème clair.
- Un dossier vide pour le clonage, **sans** environnement virtuel existant.
- Faire une première fois `pip install` hors caméra pour remplir le cache :
  l'installation filmée prend alors moins d'une minute. Sinon, couper au
  montage pendant le téléchargement et l'indiquer à l'écran (« accéléré ×8 »).
- Ouvrir à l'avance, dans des onglets : le dépôt GitHub, le README, le PDF du
  rapport, et le fichier `results/fautes/report.txt` (déjà généré).
- Répartition proposée des voix : **T1** (introduction, conclusion), **T2**
  (installation), **T3** (tests et campagnes), **T7** (partie Mininet + Ryu).

## Déroulé

| Temps | À l'écran | Texte à dire |
|---|---|---|
| 0:00 – 0:30 | Page d'accueil du dépôt GitHub, puis le schéma du README | « Bonjour, nous sommes le groupe du projet 3 de Réseaux haut débit. Cette vidéo montre comment installer HyTE, notre agent hybride d'ingénierie de trafic SDN, et comment vérifier qu'il fonctionne. Tout ce que nous faisons ici est écrit pas à pas dans le README du dépôt. » |
| 0:30 – 1:00 | Section 2 du README (prérequis) | « Il faut Python 3.11 ou plus récent et Git. Aucune carte graphique n'est nécessaire. Pour la partie réseau émulé, il faudra en plus une machine Linux avec Mininet ; nous y viendrons à la fin. » |
| 1:00 – 1:30 | Terminal : `git clone https://github.com/exotic-zenith/HyTE-Agent-hybride-d-ing-nierie-de-trafic-SDN.git` puis `cd` dans le dossier | « On clone le dépôt et on entre dans le dossier. » |
| 1:30 – 2:00 | `python -m venv .venv` puis `.venv\Scripts\Activate.ps1` (Windows) ou `source .venv/bin/activate` (Linux) | « On crée un environnement virtuel pour ne rien installer dans le Python du système. L'invite affiche maintenant `(.venv)`. » |
| 2:00 – 3:00 | `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`, puis `pip install -r requirements.txt` et `pip install -r requirements-dev.txt` (montage accéléré si besoin) | « On installe d'abord PyTorch en version processeur, beaucoup plus légère, puis les autres dépendances. Leurs versions sont figées dans `requirements.txt` : ce sont exactement celles qui ont produit les résultats du rapport. Le second fichier ajoute les outils de test et un second solveur linéaire. » |
| 3:00 – 3:45 | `python -m pytest tests/ -q` → **80 passed** (environ 3 s) | « Première vérification : la suite de tests. Quatre-vingts tests couvrent les deux programmes linéaires, chacune des dix règles du garde-fou, l'injection de fautes, la traduction en règles OpenFlow et la cohérence entre le script Mininet et le contrôleur Ryu. Les 80 passent. » |
| 3:45 – 4:15 | `python -m hyte.cli topologies` | « Voici les topologies disponibles : Abilene, un réseau réel de 11 nœuds, et des topologies synthétiques de 12 à 50 nœuds. Celles du bas n'ont jamais été vues pendant l'entraînement : elles servent à tester la généralisation. » |
| 4:15 – 4:50 | `python -m hyte.cli optimum --topology abilene --cross-check` | « Ici on calcule l'optimum théorique de la MLU sur Abilene. C'est la référence à laquelle toutes les méthodes sont comparées. Le même problème est résolu par deux solveurs différents, HiGHS et CBC, et ils donnent la même valeur : 0,4065. On peut donc faire confiance à cette borne. » |
| 4:50 – 6:00 | `python -m hyte.cli demo` (environ 15 s), puis remonter dans la sortie et pointer chaque partie | « La démonstration fait tout le parcours en quinze secondes. Elle entraîne rapidement une petite politique, puis compare les trois bras sur le même trafic : ECMP, l'IA seule et l'hybride. L'hybride est le plus proche de l'optimum. Partie 3 : on injecte volontairement une proposition corrompue. À chaque faute, le garde-fou répond FALLBACK, code V1 : la proposition est rejetée et le réseau repasse sur ECMP. Partie 4 : on coupe un lien. L'agent le détecte, recalcule, et le nombre de liens actifs passe de 28 à 26. » |
| 6:00 – 7:00 | `python -m hyte.cli run --mode hybride --topology abilene --cycles 20` (environ 5 s) ; montrer les colonnes action, raison, MLU, latence | « Voici l'agent en fonctionnement normal, cycle par cycle. Chaque ligne donne la décision et sa raison. G1 veut dire : le gain attendu est inférieur à 5 %, donc on ne touche pas au réseau. C'est voulu : sur 20 cycles, l'agent n'a reconfiguré que 2 fois. La dernière colonne montre qu'un cycle complet prend moins de 20 millisecondes, pour une période de 5 secondes. » |
| 7:00 – 8:00 | `python -m hyte.cli eval --campaign configs/campaigns/fautes.yaml` (environ 15 s), puis ouvrir `results/fautes/report.txt` et une figure de `results/fautes/` | « Pour reproduire les résultats du rapport, chaque expérience est un fichier YAML. Ici la campagne d'injection de fautes : sept types de fautes, trois graines. Résultat : 105 fautes injectées, 105 réactions conformes. Les figures du rapport sont générées dans le même dossier. La campagne principale se lance de la même façon avec `trois_bras.yaml` ; elle prend environ cinq minutes, et `scripts/run_experiments.sh` relance tout. » |
| 8:00 – 9:00 | Section 9 du README (Mininet + Ryu), faire défiler les étapes 9.1 à 9.10 ; montrer l'encadré sur l'état de validation | « Pour le déploiement sur un réseau SDN émulé, la section 9 du README détaille chaque étape sous Linux : installer Mininet et Open vSwitch, créer un environnement Python 3.9 pour Ryu, lancer le contrôleur, puis la topologie Mininet, et enfin l'agent avec l'option `--backend ryu`. Les commandes `ovs-ofctl` permettent de voir les groupes SELECT et les règles MPLS installés par l'agent. Nous le disons clairement, comme dans le rapport : faute de machine Linux, cette partie a été testée module par module mais pas encore de bout en bout. » |
| 9:00 – 9:30 | Retour sur la page GitHub, puis la première page du rapport PDF | « En résumé : un clonage, trois commandes d'installation, et 80 tests pour vérifier. Le rapport, le dossier de conception et ce guide sont tous dans le dépôt. Merci de nous avoir suivis. » |

## Points de contrôle au montage

- La sortie `80 passed` doit rester lisible au moins 3 secondes.
- Zoomer (ou surligner) sur les lignes `FALLBACK (V1) <- faute injectee` de la
  démo et sur la ligne `105 controles` / `100.0 %` de la campagne de fautes.
- Ne pas montrer de jeton ni de mot de passe à l'écran (par exemple
  `HYTE_API_TOKEN` dans la partie Ryu).
- Durée totale à vérifier avant export : 10:00 au maximum.
