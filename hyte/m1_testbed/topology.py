"""M1 - Chargement et construction des topologies.

Responsable : T2 (banc d'essai, donnees, reproductibilite).

Trois sources :
  1. `load_graphml`  : fichiers Internet Topology Zoo (.graphml) ;
  2. `load_sndlib`   : fichiers SNDlib au format natif XML ;
  3. `builtin`       : topologies embarquees, pour tourner sans telechargement.

Abilene est la seule topologie reelle embarquee (11 noeuds, 14 liens
bidirectionnels) : sa structure est publique et stable. Les autres topologies
embarquees sont **synthetiques** et nommees comme telles (`synth-*`) : elles ne
pretendent pas reproduire un reseau existant. Les topologies reelles
supplementaires s'obtiennent avec `scripts/fetch_data.py`.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from ..contracts import Link, Topology

# Capacite par defaut (Mbit/s) quand la source n'en donne pas.
DEFAULT_CAPACITY_MBPS = 1000.0
#: Vitesse de propagation dans la fibre, en km/ms (environ 2/3 de c).
KM_PER_MS = 200.0


# =====================================================================
#  Construction
# =====================================================================


def make_topology(topology_id: str,
                  nodes: Sequence[str],
                  edges: Iterable[Tuple[str, str]],
                  capacity_mbps: float | Dict[Tuple[str, str], float] = DEFAULT_CAPACITY_MBPS,
                  delay_ms: float | Dict[Tuple[str, str], float] = 1.0,
                  source: str = "synthetic",
                  bidirectional: bool = True) -> Topology:
    """Construit une `Topology` a partir d'une liste d'aretes non orientees."""
    links: List[Link] = []
    seen = set()
    for u, v in edges:
        pairs = [(u, v), (v, u)] if bidirectional else [(u, v)]
        for a, b in pairs:
            if (a, b) in seen:
                continue
            seen.add((a, b))
            cap = capacity_mbps[(a, b)] if isinstance(capacity_mbps, dict) else capacity_mbps
            dly = delay_ms[(a, b)] if isinstance(delay_ms, dict) else delay_ms
            links.append(Link(src=a, dst=b, capacity_mbps=float(cap),
                              delay_ms=float(dly), up=True))
    return Topology(topology_id=topology_id, nodes=tuple(nodes),
                    links=tuple(links), source=source)


def to_networkx(topo: Topology, only_up: bool = True) -> nx.DiGraph:
    """Vue NetworkX de la topologie (utilisee par les calculs de chemins)."""
    g = nx.DiGraph()
    g.add_nodes_from(topo.nodes)
    for l in topo.links:
        if only_up and not l.up:
            continue
        g.add_edge(l.src, l.dst, capacity=l.capacity_mbps, delay=l.delay_ms,
                   weight=1.0, inv_cap=1.0 / max(l.capacity_mbps, 1e-9))
    return g


def scale_capacities(topo: Topology, factor: float) -> Topology:
    """Met les capacites a l'echelle (Mininet ne tient pas le Gbit/s reel)."""
    links = tuple(Link(l.src, l.dst, l.capacity_mbps * factor, l.delay_ms, l.up)
                  for l in topo.links)
    return Topology(topo.topology_id, topo.nodes, links, topo.source)


def is_connected(topo: Topology) -> bool:
    g = to_networkx(topo, only_up=True)
    return g.number_of_nodes() > 0 and nx.is_strongly_connected(g)


def validate(topo: Topology) -> List[str]:
    """Controles de sanite au chargement (EF-01). Retourne la liste des erreurs."""
    errs: List[str] = []
    if topo.n_nodes < 2:
        errs.append("moins de 2 noeuds")
    names = set(topo.nodes)
    for l in topo.links:
        if l.src not in names or l.dst not in names:
            errs.append(f"lien {l.name} reference un noeud inconnu")
        if l.capacity_mbps <= 0:
            errs.append(f"lien {l.name} de capacite nulle ou negative")
        if l.src == l.dst:
            errs.append(f"boucle sur {l.src}")
    if not is_connected(topo):
        errs.append("graphe non fortement connexe")
    return errs


# =====================================================================
#  Topologies embarquees
# =====================================================================

#: Abilene (Internet2), topologie reelle de reference : 11 noeuds, 14 liens.
_ABILENE_NODES = ["ATLA", "CHIN", "DNVR", "HSTN", "IPLS", "KSCY",
                  "LOSA", "NYCM", "SNVA", "STTL", "WASH"]
_ABILENE_EDGES = [
    ("ATLA", "HSTN"), ("ATLA", "IPLS"), ("ATLA", "WASH"),
    ("CHIN", "IPLS"), ("CHIN", "NYCM"),
    ("DNVR", "KSCY"), ("DNVR", "SNVA"), ("DNVR", "STTL"),
    ("HSTN", "KSCY"), ("HSTN", "LOSA"),
    ("IPLS", "KSCY"),
    ("LOSA", "SNVA"),
    ("NYCM", "WASH"),
    ("SNVA", "STTL"),
]
#: Distances approximatives en km entre villes, pour les delais de propagation.
_ABILENE_KM = {
    ("ATLA", "HSTN"): 1150, ("ATLA", "IPLS"): 780, ("ATLA", "WASH"): 870,
    ("CHIN", "IPLS"): 270, ("CHIN", "NYCM"): 1150,
    ("DNVR", "KSCY"): 900, ("DNVR", "SNVA"): 1500, ("DNVR", "STTL"): 1650,
    ("HSTN", "KSCY"): 1050, ("HSTN", "LOSA"): 2200,
    ("IPLS", "KSCY"): 720, ("LOSA", "SNVA"): 550,
    ("NYCM", "WASH"): 330, ("SNVA", "STTL"): 1300,
}


def _abilene() -> Topology:
    delays = {}
    for (u, v), km in _ABILENE_KM.items():
        d = max(0.5, km / KM_PER_MS)
        delays[(u, v)] = d
        delays[(v, u)] = d
    return make_topology("abilene", _ABILENE_NODES, _ABILENE_EDGES,
                         capacity_mbps=1000.0, delay_ms=delays,
                         source="builtin:abilene")


def _ring(n: int, chords: int = 0, seed: int = 0) -> Tuple[List[str], List[Tuple[str, str]]]:
    nodes = [f"n{i}" for i in range(n)]
    edges = [(nodes[i], nodes[(i + 1) % n]) for i in range(n)]
    if chords:
        rng = np.random.default_rng(seed)
        existing = {frozenset(e) for e in edges}
        tries = 0
        while len([e for e in edges]) < n + chords and tries < 1000:
            tries += 1
            a, b = rng.choice(n, size=2, replace=False)
            if abs(int(a) - int(b)) in (0, 1, n - 1):
                continue
            e = (nodes[int(a)], nodes[int(b)])
            if frozenset(e) in existing:
                continue
            existing.add(frozenset(e))
            edges.append(e)
    return nodes, edges


def _grid(rows: int, cols: int) -> Tuple[List[str], List[Tuple[str, str]]]:
    nodes = [f"n{r}_{c}" for r in range(rows) for c in range(cols)]
    edges: List[Tuple[str, str]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((f"n{r}_{c}", f"n{r}_{c+1}"))
            if r + 1 < rows:
                edges.append((f"n{r}_{c}", f"n{r+1}_{c}"))
    return nodes, edges


def _waxman(n: int, seed: int, alpha: float = 0.5, beta: float = 0.35) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Graphe de Waxman, puis complete pour garantir la connexite et un degre >= 2."""
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 2))
    nodes = [f"n{i}" for i in range(n)]
    maxd = math.sqrt(2.0)
    edges: List[Tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(pos[i] - pos[j]))
            if rng.random() < beta * math.exp(-d / (alpha * maxd)):
                edges.append((nodes[i], nodes[j]))
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    # connecter les composantes par le couple de noeuds le plus proche
    while nx.number_connected_components(g) > 1:
        comps = list(nx.connected_components(g))
        a, b = comps[0], comps[1]
        best, bd = None, 1e9
        for u in a:
            for v in b:
                d = float(np.linalg.norm(pos[nodes.index(u)] - pos[nodes.index(v)]))
                if d < bd:
                    bd, best = d, (u, v)
        g.add_edge(*best)  # type: ignore[misc]
    # degre minimal de 2 : un noeud feuille cree un point unique de defaillance
    for u in nodes:
        if g.degree(u) < 2:
            cand = sorted((v for v in nodes if v != u and not g.has_edge(u, v)),
                          key=lambda v: float(np.linalg.norm(
                              pos[nodes.index(u)] - pos[nodes.index(v)])))
            if cand:
                g.add_edge(u, cand[0])
    return nodes, [tuple(e) for e in g.edges()]  # type: ignore[misc]


#: Catalogue des topologies embarquees.
BUILTIN: Dict[str, str] = {
    "abilene": "reelle (Internet2), 11 noeuds, 14 liens",
    "synth-ring12": "synthetique : anneau de 12 noeuds + 4 cordes",
    "synth-grid4x4": "synthetique : grille 4x4 (16 noeuds)",
    "synth-wax20": "synthetique : Waxman 20 noeuds (graine 1)",
    "synth-wax30": "synthetique : Waxman 30 noeuds (graine 2)",
    "synth-wax50": "synthetique : Waxman 50 noeuds (graine 3)",
}


def builtin(name: str, capacity_mbps: float = DEFAULT_CAPACITY_MBPS) -> Topology:
    """Retourne une topologie embarquee.

    Noms fixes : voir `BUILTIN`. Noms parametriques, utiles pour construire des
    jeux d'entrainement et de test disjoints :

        synth-waxN-sS      Waxman a N noeuds, graine S
        synth-ringN-cC     anneau de N noeuds avec C cordes
        synth-gridRxC      grille R x C
    """
    if name == "abilene":
        t = _abilene()
        if capacity_mbps != 1000.0:
            t = scale_capacities(t, capacity_mbps / 1000.0)
        return t

    nodes = edges = None
    if name == "synth-ring12":
        nodes, edges = _ring(12, chords=4, seed=7)
    elif name == "synth-grid4x4":
        nodes, edges = _grid(4, 4)
    elif name in ("synth-wax20", "synth-wax30", "synth-wax50"):
        n = int(name.replace("synth-wax", ""))
        nodes, edges = _waxman(n, seed={20: 1, 30: 2, 50: 3}[n])
    else:
        import re
        m = re.fullmatch(r"synth-wax(\d+)-s(\d+)", name)
        if m:
            nodes, edges = _waxman(int(m.group(1)), seed=int(m.group(2)))
        else:
            m = re.fullmatch(r"synth-ring(\d+)-c(\d+)", name)
            if m:
                nodes, edges = _ring(int(m.group(1)), chords=int(m.group(2)),
                                     seed=int(m.group(1)))
            else:
                m = re.fullmatch(r"synth-grid(\d+)x(\d+)", name)
                if m:
                    nodes, edges = _grid(int(m.group(1)), int(m.group(2)))

    if nodes is None or edges is None:
        raise KeyError(f"topologie embarquee inconnue : {name!r} "
                       f"(fixes : {sorted(BUILTIN)} ; parametriques : "
                       f"synth-waxN-sS, synth-ringN-cC, synth-gridRxC)")
    return make_topology(name, nodes, edges, capacity_mbps=capacity_mbps,
                         delay_ms=2.0, source=f"builtin:{name}")


# =====================================================================
#  Chargement de fichiers
# =====================================================================


def load_graphml(path: str, topology_id: Optional[str] = None,
                 default_capacity_mbps: float = DEFAULT_CAPACITY_MBPS) -> Topology:
    """Charge un fichier Internet Topology Zoo (.graphml).

    Topology Zoo ne donne pas toujours la capacite : a defaut, la capacite par
    defaut est appliquee. Les coordonnees (Latitude/Longitude), quand elles
    existent, servent a calculer un delai de propagation realiste.
    """
    g = nx.read_graphml(path)
    tid = topology_id or os.path.splitext(os.path.basename(path))[0].lower()

    # noms de noeuds : label si present et unique, sinon identifiant graphml
    labels: Dict[str, str] = {}
    used = set()
    for n, data in g.nodes(data=True):
        raw = str(data.get("label", n)).strip() or str(n)
        name = "".join(ch if ch.isalnum() else "_" for ch in raw)
        base, k = name, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        labels[n] = name

    def coords(n) -> Optional[Tuple[float, float]]:
        d = g.nodes[n]
        if "Latitude" in d and "Longitude" in d:
            try:
                return float(d["Latitude"]), float(d["Longitude"])
            except (TypeError, ValueError):
                return None
        return None

    edges, caps, delays = [], {}, {}
    for u, v, data in g.edges(data=True):
        a, b = labels[u], labels[v]
        if a == b:
            continue
        edges.append((a, b))
        cap = default_capacity_mbps
        for key in ("LinkSpeedRaw", "capacity", "bandwidth"):
            if key in data:
                try:
                    raw = float(data[key])
                    cap = raw / 1e6 if raw > 1e6 else raw  # bit/s -> Mbit/s
                    break
                except (TypeError, ValueError):
                    pass
        cu, cv = coords(u), coords(v)
        if cu and cv:
            km = _haversine_km(cu, cv)
            dly = max(0.5, km / KM_PER_MS)
        else:
            dly = 2.0
        for x, y in ((a, b), (b, a)):
            caps[(x, y)] = cap
            delays[(x, y)] = dly

    return make_topology(tid, sorted(used), edges, capacity_mbps=caps,
                         delay_ms=delays, source=f"topology-zoo:{tid}")


def _haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1]


def load_sndlib(path: str, topology_id: Optional[str] = None,
                default_capacity_mbps: float = DEFAULT_CAPACITY_MBPS
                ) -> Tuple[Topology, Dict[Tuple[str, str], float]]:
    """Charge un reseau SNDlib (XML natif).

    Retourne la topologie et la matrice de trafic statique du fichier
    (dictionnaire couple OD -> debit). La capacite d'un lien est la somme des
    modules pre-installes et installables ; a defaut, la capacite par defaut.
    """
    tree = ET.parse(path)
    root = tree.getroot()
    tid = topology_id or os.path.splitext(os.path.basename(path))[0].lower()

    coords: Dict[str, Tuple[float, float]] = {}
    nodes: List[str] = []
    edges: List[Tuple[str, str]] = []
    caps: Dict[Tuple[str, str], float] = {}
    delays: Dict[Tuple[str, str], float] = {}
    demands: Dict[Tuple[str, str], float] = {}

    for el in root.iter():
        tag = _strip_ns(el.tag)
        if tag == "node" and el.get("id"):
            name = el.get("id")
            nodes.append(name)  # type: ignore[arg-type]
            x = y = None
            for sub in el.iter():
                if _strip_ns(sub.tag) == "x":
                    x = float(sub.text or 0)
                elif _strip_ns(sub.tag) == "y":
                    y = float(sub.text or 0)
            if x is not None and y is not None:
                coords[name] = (y, x)  # type: ignore[index]
        elif tag == "link" and el.get("id"):
            src = dst = None
            cap = 0.0
            for sub in el.iter():
                st = _strip_ns(sub.tag)
                if st == "source":
                    src = (sub.text or "").strip()
                elif st == "target":
                    dst = (sub.text or "").strip()
                elif st in ("preInstalledModule", "addModule"):
                    for c in sub.iter():
                        if _strip_ns(c.tag) == "capacity":
                            cap += float(c.text or 0)
            if src and dst:
                edges.append((src, dst))
                c = cap if cap > 0 else default_capacity_mbps
                if src in coords and dst in coords:
                    dly = max(0.5, _haversine_km(coords[src], coords[dst]) / KM_PER_MS)
                else:
                    dly = 2.0
                for a, b in ((src, dst), (dst, src)):
                    caps[(a, b)] = c
                    delays[(a, b)] = dly
        elif tag == "demand" and el.get("id"):
            src = dst = None
            val = 0.0
            for sub in el.iter():
                st = _strip_ns(sub.tag)
                if st == "source":
                    src = (sub.text or "").strip()
                elif st == "target":
                    dst = (sub.text or "").strip()
                elif st == "demandValue":
                    val = float(sub.text or 0)
            if src and dst and val > 0:
                demands[(src, dst)] = demands.get((src, dst), 0.0) + val

    topo = make_topology(tid, nodes, edges, capacity_mbps=caps,
                         delay_ms=delays, source=f"sndlib:{tid}")
    return topo, demands


def load_any(spec: str) -> Topology:
    """Charge une topologie depuis un nom embarque ou un chemin de fichier."""
    if spec in BUILTIN:
        return builtin(spec)
    if os.path.exists(spec):
        if spec.endswith(".graphml"):
            return load_graphml(spec)
        if spec.endswith(".xml"):
            return load_sndlib(spec)[0]
        raise ValueError(f"extension non geree : {spec}")
    raise KeyError(f"topologie inconnue : {spec!r}")


def save_graphml(topo: Topology, path: str) -> None:
    """Ecrit la topologie en GraphML (pour inspection ou rechargement)."""
    g = nx.Graph()
    for n in topo.nodes:
        g.add_node(n, label=n)
    for l in topo.links:
        if not g.has_edge(l.src, l.dst):
            g.add_edge(l.src, l.dst, capacity=l.capacity_mbps, delay=l.delay_ms)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    nx.write_graphml(g, path)
