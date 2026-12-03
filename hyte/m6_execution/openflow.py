"""M6 - Traduction d'une configuration en regles OpenFlow 1.3.

Responsable : T7.

Cette logique est **pure** (aucun appel a Ryu) pour pouvoir etre testee sans
controleur ni Mininet : c'est le coeur du module le plus difficile a deboguer
en ligne. L'application Ryu (`controller/hyte_controller.py`) se contente de
traduire ces structures en messages OpenFlow.

Schema d'installation (conception, tableau 3.8) :

    entree  (noeud source) : correspondance (port d'hote, IPv4 destination)
                             -> groupe SELECT, un seau par chemin, poids
                                proportionnels aux proportions, chaque seau
                                poussant l'etiquette MPLS de son chemin
    transit                : correspondance (MPLS, etiquette) -> port de sortie
    sortie  (destination)  : correspondance (MPLS, etiquette) -> pop + hote

L'entree choisit le chemin, le coeur commute sur l'etiquette. Un paquet suit
donc toujours un chemin complet d'une meme version de configuration : aucun
melange de deux versions, donc aucune boucle transitoire.

Les groupes SELECT d'Open vSwitch repartissent par hachage des champs du flux :
tous les paquets d'un meme flux suivent le meme chemin et ne sont pas
reordonnes (ENF-07).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..contracts import EPS, PathNodes, RoutingConfig, Topology, path_links

#: Les poids de seau OpenFlow sont entiers : on travaille au millieme.
WEIGHT_SCALE = 1000
#: Premiere etiquette MPLS allouee (16 premieres sont reservees).
FIRST_LABEL = 100


@dataclass(frozen=True)
class Bucket:
    """Un seau d'un groupe SELECT : un chemin et son poids."""

    weight: int
    label: int
    out_port: int
    path: PathNodes


@dataclass(frozen=True)
class GroupMod:
    """Un groupe SELECT installe sur le commutateur d'entree."""

    dpid: str
    group_id: int
    buckets: Tuple[Bucket, ...]
    command: str = "MODIFY"      # ADD, MODIFY ou DELETE

    def total_weight(self) -> int:
        return sum(b.weight for b in self.buckets)


@dataclass(frozen=True)
class FlowMod:
    """Une entree de table de flux."""

    dpid: str
    table: int
    priority: int
    match: Dict[str, object]
    actions: Tuple[str, ...]
    command: str = "ADD"


@dataclass
class InstallPlan:
    """Plan d'installation en deux phases (algorithme 3 de la conception)."""

    phase1_flows: List[FlowMod] = field(default_factory=list)   # chemins neufs
    phase2_groups: List[GroupMod] = field(default_factory=list)  # bascule
    phase3_deletes: List[FlowMod] = field(default_factory=list)  # nettoyage
    labels: Dict[PathNodes, int] = field(default_factory=dict)

    def summary(self) -> Dict[str, int]:
        return {"flows_phase1": len(self.phase1_flows),
                "groups_phase2": len(self.phase2_groups),
                "deletes_phase3": len(self.phase3_deletes)}


class LabelAllocator:
    """Attribue une etiquette MPLS unique a chaque chemin.

    Les etiquettes sont stables : un chemin deja installe garde la sienne
    d'une version a l'autre, ce qui evite de reinstaller les regles de transit
    a chaque cycle.
    """

    def __init__(self, first: int = FIRST_LABEL) -> None:
        self._next = first
        self._labels: Dict[PathNodes, int] = {}
        self._free: List[int] = []

    def label(self, path: PathNodes) -> int:
        lab = self._labels.get(path)
        if lab is None:
            lab = self._free.pop() if self._free else self._next
            if lab == self._next:
                self._next += 1
            self._labels[path] = lab
        return lab

    def release(self, path: PathNodes) -> None:
        lab = self._labels.pop(path, None)
        if lab is not None:
            self._free.append(lab)

    def known(self) -> Dict[PathNodes, int]:
        return dict(self._labels)

    def __len__(self) -> int:
        return len(self._labels)


class PortMap:
    """Correspondance (commutateur, voisin) -> numero de port.

    Dans Mininet, les ports sont attribues dans l'ordre de creation des liens.
    Le controleur reel lit cette correspondance par LLDP ; ici on la construit
    de maniere deterministe pour pouvoir tester la traduction hors ligne.
    """

    HOST_PORT = 1

    def __init__(self, topo: Topology) -> None:
        self._ports: Dict[Tuple[str, str], int] = {}
        for node in topo.nodes:
            neighbours = sorted(l.dst for l in topo.links if l.src == node)
            for i, nb in enumerate(neighbours):
                self._ports[(node, nb)] = i + 2       # le port 1 va a l'hote

    def port(self, node: str, neighbour: str) -> int:
        return self._ports.get((node, neighbour), 0)

    def host_port(self, node: str) -> int:
        return self.HOST_PORT


def host_subnet(node: str, topo: Topology) -> str:
    """Sous-reseau de l'hote attache a un commutateur (10.0.i.0/24)."""
    i = list(topo.nodes).index(node)
    return f"10.0.{i}.0/24"


def group_id(src: str, dst: str, topo: Topology) -> int:
    """Identifiant de groupe, unique par couple OD sur le commutateur source."""
    return list(topo.nodes).index(dst) + 1


# =====================================================================
#  Construction du plan
# =====================================================================


def build_install_plan(config: RoutingConfig, topo: Topology,
                       ports: PortMap, allocator: LabelAllocator,
                       previous: Optional[RoutingConfig] = None) -> InstallPlan:
    """Construit le plan en deux phases pour passer de `previous` a `config`."""
    plan = InstallPlan()

    old_paths = set()
    if previous is not None:
        for s in previous.splits:
            for p in s.paths:
                old_paths.add(p.nodes)
    new_paths = {p.nodes for s in config.splits for p in s.paths}

    # ---- phase 1 : regles de transit et de sortie des chemins neufs ----
    for path in sorted(new_paths - old_paths):
        label = allocator.label(path)
        plan.labels[path] = label
        hops = path_links(path)
        # transit : tous les noeuds intermediaires
        for i, (u, v) in enumerate(hops):
            if i == 0:
                continue          # le premier saut est gere par le groupe
            plan.phase1_flows.append(FlowMod(
                dpid=u, table=0, priority=200,
                match={"eth_type": 0x8847, "mpls_label": label},
                actions=(f"output:{ports.port(u, v)}",)))
        # sortie : depiler l'etiquette et livrer a l'hote
        last = path[-1]
        plan.phase1_flows.append(FlowMod(
            dpid=last, table=0, priority=200,
            match={"eth_type": 0x8847, "mpls_label": label},
            actions=("pop_mpls:0x0800", f"output:{ports.host_port(last)}")))

    for path in new_paths & old_paths:
        plan.labels[path] = allocator.label(path)

    # ---- phase 2 : bascule atomique des groupes d'entree ---------------
    for s in sorted(config.splits, key=lambda s: (s.src, s.dst)):
        buckets: List[Bucket] = []
        for p in s.paths:
            if p.ratio <= EPS:
                continue
            label = plan.labels.get(p.nodes) or allocator.label(p.nodes)
            first_hop = p.nodes[1] if len(p.nodes) > 1 else p.nodes[0]
            buckets.append(Bucket(
                weight=max(1, int(round(p.ratio * WEIGHT_SCALE))),
                label=label, out_port=ports.port(s.src, first_hop),
                path=p.nodes))
        if not buckets:
            continue
        plan.phase2_groups.append(GroupMod(
            dpid=s.src, group_id=group_id(s.src, s.dst, topo),
            buckets=tuple(buckets),
            command="MODIFY" if previous is not None else "ADD"))

    # ---- phase 3 : suppression des chemins qui ne servent plus ----------
    for path in sorted(old_paths - new_paths):
        label = allocator.known().get(path)
        if label is None:
            continue
        for i, (u, v) in enumerate(path_links(path)):
            if i == 0:
                continue
            plan.phase3_deletes.append(FlowMod(
                dpid=u, table=0, priority=200,
                match={"eth_type": 0x8847, "mpls_label": label},
                actions=(), command="DELETE"))
        plan.phase3_deletes.append(FlowMod(
            dpid=path[-1], table=0, priority=200,
            match={"eth_type": 0x8847, "mpls_label": label},
            actions=(), command="DELETE"))
        allocator.release(path)

    return plan


def ingress_flows(topo: Topology, ports: PortMap) -> List[FlowMod]:
    """Regles d'entree, installees une fois : (port d'hote, sous-reseau) -> groupe.

    Elles ne changent jamais : seules les tables de groupes bougent d'un cycle
    a l'autre, ce qui est la cle de la bascule atomique.
    """
    flows: List[FlowMod] = []
    for src in topo.nodes:
        for dst in topo.nodes:
            if src == dst:
                continue
            flows.append(FlowMod(
                dpid=src, table=0, priority=100,
                match={"in_port": ports.host_port(src), "eth_type": 0x0800,
                       "ipv4_dst": host_subnet(dst, topo)},
                actions=(f"group:{group_id(src, dst, topo)}",)))
        # trafic local : livraison directe
        flows.append(FlowMod(
            dpid=src, table=0, priority=150,
            match={"eth_type": 0x0800, "ipv4_dst": host_subnet(src, topo)},
            actions=(f"output:{ports.host_port(src)}",)))
    return flows


# =====================================================================
#  Reaction reflexe a une panne (sans passer par l'agent)
# =====================================================================


def reflex_on_link_down(config: RoutingConfig, topo: Topology,
                        failed: Tuple[str, str], ports: PortMap,
                        allocator: LabelAllocator) -> List[GroupMod]:
    """Retire les seaux qui empruntent le lien tombe et renormalise les poids.

    C'est la boucle reflexe : quelques millisecondes dans le controleur, sans
    attendre le prochain cycle de l'agent. Un couple qui perdrait tous ses
    chemins est laisse au recalcul de l'agent (le controleur signale la panne).
    """
    u, v = failed
    down = {(u, v), (v, u)}
    mods: List[GroupMod] = []

    for s in config.splits:
        survivors = [p for p in s.paths
                     if not (down & set(path_links(p.nodes)))]
        if len(survivors) == len(s.paths):
            continue                       # ce couple n'est pas touche
        if not survivors:
            continue                       # plus aucun chemin : a l'agent de voir
        total = sum(p.ratio for p in survivors)
        if total <= EPS:
            continue
        buckets = []
        for p in survivors:
            first_hop = p.nodes[1] if len(p.nodes) > 1 else p.nodes[0]
            buckets.append(Bucket(
                weight=max(1, int(round((p.ratio / total) * WEIGHT_SCALE))),
                label=allocator.label(p.nodes),
                out_port=ports.port(s.src, first_hop), path=p.nodes))
        mods.append(GroupMod(dpid=s.src,
                             group_id=group_id(s.src, s.dst, topo),
                             buckets=tuple(buckets), command="MODIFY"))
    return mods


def orphaned_pairs(config: RoutingConfig,
                   failed: Tuple[str, str]) -> List[Tuple[str, str]]:
    """Couples OD qui perdent tous leurs chemins a cause de la panne."""
    u, v = failed
    down = {(u, v), (v, u)}
    out = []
    for s in config.splits:
        if all(down & set(path_links(p.nodes)) for p in s.paths):
            out.append(s.key)
    return out
