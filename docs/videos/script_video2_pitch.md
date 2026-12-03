# Vidéo 2 : pitch de HyTE (durée cible : 2 min 50)

Script du pitch demandé dans le livrable final (3 minutes au maximum). Le
texte à dire fait environ 400 mots, soit 2 min 45 à un débit posé. Chaque
plan indique ce qu'on voit et qui parle.

## Préparation

- Quatre intervenants, chacun filmé en plan fixe, ou une voix off sur des
  diapositives. Proposition : **T1** ouvre et conclut, **T6** présente l'idée,
  **T3** les résultats, **T5** les garanties.
- Visuels nécessaires (tous dans le dépôt) : la figure 1 du rapport
  (pipeline), `docs/figures/fig_ecart_optimum.png`,
  `docs/figures/fig_decisions.png`, et un court extrait d'écran de
  `python -m hyte.cli demo` (partie « test du garde-fou »).
- Un titre en surimpression par plan, cinq mots au plus.

## Déroulé

| Temps | À l'écran | Qui | Texte à dire |
|---|---|---|---|
| 0:00 – 0:20 | Titre « HyTE », puis animation d'un réseau dont un lien passe au rouge | T1 | « Dans un réseau, il suffit d'un seul lien saturé pour que tout le trafic qui le traverse ralentisse ou se perde, même si le reste du réseau est à moitié vide. Répartir le trafic pour éviter ça, c'est l'ingénierie de trafic. » |
| 0:20 – 0:45 | Deux colonnes : « Optimisation » / « IA » avec leurs défauts | T1 | « Aujourd'hui, on a deux options. Un solveur mathématique trouve la meilleure répartition, mais il la recalcule de zéro à chaque fois et déplace beaucoup de trafic pour rien. Une IA décide en quelques millisecondes, mais personne ne garantit que sa décision est valide. » |
| 0:45 – 1:20 | Figure 1 du rapport (pipeline), avec surlignage successif de M3, M4, M5 | T6 | « HyTE combine les deux. Un réseau de neurones sur graphe observe le réseau et **propose** un routage. Un programme linéaire le **vérifie** : s'il est invalide, il le corrige en restant le plus proche possible de la proposition. Enfin, un garde-fou de dix règles décide : appliquer, attendre, ou revenir à un routage sûr. L'IA apporte la vitesse, l'optimisation apporte les garanties. » |
| 1:20 – 1:55 | `fig_ecart_optimum.png`, barres de l'IA seule, d'ECMP et de HyTE surlignées | T3 | « Nous l'avons évalué sur 900 cycles de contrôle par méthode, sur trois topologies et trois niveaux de charge. HyTE se place à 9 % de l'optimum théorique, contre 27 % pour l'IA seule et 56 % pour le routage classique ECMP. Il fait mieux que l'IA seule dans les 45 exécutions sur 45. » |
| 1:55 – 2:20 | `fig_decisions.png`, puis extrait de la démo avec `FALLBACK (V1)` en surbrillance | T5 | « Et il est stable : il ne reconfigure le réseau que dans 17 % des cycles, six fois moins que l'IA seule, et ne déplace jamais plus de 28 % du trafic. Nous avons injecté 105 fautes dans les propositions de l'IA : les 105 ont été arrêtées avant d'atteindre le réseau. Le tout pour 16 millisecondes de calcul en plus par cycle. » |
| 2:20 – 2:40 | Tableau de généralisation du rapport (topologies non vues) | T3 | « Sur des réseaux jamais vus pendant l'entraînement, l'IA seule se dégrade. Mais HyTE reste à 11 % de l'optimum, parce que c'est le vérificateur qui rattrape l'écart. » |
| 2:40 – 2:55 | Photo du groupe ou liste des sept noms, puis l'adresse du dépôt GitHub | T1 | « HyTE, c'est l'apprentissage qui propose et l'optimisation qui vérifie. Le code, le rapport et le guide d'installation sont en ligne. Merci. » |

## Conseils de tournage

- Lire le texte à voix haute une fois avec un chronomètre avant de filmer :
  si la lecture dépasse 2 min 50, raccourcir le plan 2:20 – 2:40 en premier.
- Garder les chiffres arrondis à l'oral (9 %, 27 %, 56 %) ; les valeurs
  exactes et les intervalles de confiance sont dans le rapport.
- Sous-titrer les chiffres clés à l'écran : 9 %, 6 fois moins, 105/105, 16 ms.
