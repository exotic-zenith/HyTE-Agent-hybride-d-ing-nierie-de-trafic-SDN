"""Telechargement des topologies et matrices reelles.

Responsable : T2.

Le depot embarque Abilene (structure publique et stable) et des topologies
synthetiques, pour que tout tourne sans reseau. Les topologies reelles
supplementaires se telechargent ici.

    python scripts/fetch_data.py --source zoo
    python scripts/fetch_data.py --source sndlib

* **Internet Topology Zoo** (Knight et al., 2011) : archives GraphML en
  telechargement libre sur topology-zoo.org.
* **SNDlib** (Orlowski et al., 2010) : les fichiers sont libres mais le site
  demande une inscription. Ce script ne contourne rien : il indique quoi
  telecharger et ou le deposer, puis verifie que les fichiers se chargent.

Une fois les fichiers en place, ils s'utilisent directement :

    python -m hyte.cli optimum --topology data/topologies/Geant2012.graphml
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
import zipfile

sys.path.insert(0, ".")

DEST = "data/topologies"
ZOO_ARCHIVE = "http://topology-zoo.org/files/archive.zip"

#: Topologies du Zoo interessantes pour le projet : tailles variees, maillees.
ZOO_WANTED = [
    "Abilene.graphml", "Geant2012.graphml", "Janetbackbone.graphml",
    "Renater2010.graphml", "Uninett2011.graphml", "Cogentco.graphml",
]

SNDLIB_INSTRUCTIONS = """
SNDlib (matrices de trafic et capacites reelles)
------------------------------------------------
1. Creer un compte sur  https://sndlib.put.poznan.pl/
2. Telecharger les reseaux au format XML natif :
       abilene, geant, germany50, janos-us, nobel-eu, nobel-germany, polska
3. Deposer les fichiers .xml dans  data/topologies/sndlib/
4. Verifier :  python scripts/fetch_data.py --check

Chaque fichier SNDlib contient a la fois la topologie (avec capacites) et une
matrice de trafic statique : `load_sndlib` retourne les deux.
"""


def fetch_zoo(dest: str) -> int:
    """Telecharge l'archive Topology Zoo et extrait les fichiers retenus."""
    os.makedirs(dest, exist_ok=True)
    archive = os.path.join(dest, "zoo_archive.zip")

    if not os.path.exists(archive):
        print(f"telechargement de {ZOO_ARCHIVE} ...")
        try:
            # en-tete neutre : on ne transmet aucune donnee personnelle
            req = urllib.request.Request(
                ZOO_ARCHIVE, headers={"User-Agent": "hyte-dataset-fetcher"})
            with urllib.request.urlopen(req, timeout=60) as resp, \
                    open(archive, "wb") as f:
                f.write(resp.read())
        except (urllib.error.URLError, OSError) as exc:
            print(f"echec du telechargement : {exc}", file=sys.stderr)
            print("Telecharger manuellement http://topology-zoo.org/dataset.html "
                  f"et deposer les .graphml dans {dest}/", file=sys.stderr)
            return 1

    n = 0
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        for want in ZOO_WANTED:
            match = next((n_ for n_ in names if n_.endswith(want)), None)
            if match is None:
                print(f"  absent de l'archive : {want}")
                continue
            # extraction a plat, sans conserver les chemins de l'archive
            with z.open(match) as src, \
                    open(os.path.join(dest, want), "wb") as out:
                out.write(src.read())
            print(f"  extrait : {want}")
            n += 1
    return 0 if n else 1


def check(dest: str) -> int:
    """Verifie que les fichiers presents se chargent correctement."""
    from hyte.m1_testbed.topology import load_graphml, load_sndlib, validate

    ok = bad = 0
    for root, _dirs, files in os.walk(dest):
        for name in sorted(files):
            path = os.path.join(root, name)
            try:
                if name.endswith(".graphml"):
                    topo = load_graphml(path)
                    extra = ""
                elif name.endswith(".xml"):
                    topo, demands = load_sndlib(path)
                    extra = f", {len(demands)} demandes"
                else:
                    continue
                errs = validate(topo)
                status = "OK " if not errs else f"!! {errs[0]}"
                print(f"  {status} {name:28} {topo.n_nodes:3d} noeuds, "
                      f"{topo.n_links:4d} liens{extra}")
                ok += not errs
                bad += bool(errs)
            except Exception as exc:                        # noqa: BLE001
                print(f"  !! {name:28} illisible : {exc}")
                bad += 1
    print(f"\n{ok} fichier(s) exploitable(s), {bad} en erreur")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["zoo", "sndlib"], default="zoo")
    p.add_argument("--dest", default=DEST)
    p.add_argument("--check", action="store_true",
                   help="verifie seulement les fichiers deja presents")
    args = p.parse_args()

    if args.check:
        return check(args.dest)
    if args.source == "sndlib":
        print(SNDLIB_INSTRUCTIONS)
        os.makedirs(os.path.join(args.dest, "sndlib"), exist_ok=True)
        return 0
    rc = fetch_zoo(args.dest)
    if rc == 0:
        print()
        check(args.dest)
    return rc


if __name__ == "__main__":
    sys.exit(main())
