"""Contrats d'interfaces entre modules (I1 a I8).

Ce module est le *contrat gele* de la semaine 2 (cf. conception, section II.2).
Toute structure echangee entre deux modules est definie ici et nulle part
ailleurs. Chaque structure porte un `schema_version` en versionnage semantique ;
un changement incompatible impose un nouveau numero majeur et l'accord de T1 et
des responsables des deux modules concernes.

Responsable : T1 (chef de projet, integrateur).

Les structures sont des dataclasses immuables (`frozen=True`) : une fois
produites, elles ne sont plus modifiees, ce qui evite qu'un module en aval
corrompe silencieusement la donnee d'un module en amont.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, replace
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

# Version du contrat. MAJEUR.MINEUR.CORRECTIF
SCHEMA_VERSION = "1.0.0"

# Tolerance numerique commune (somme des proportions, capacites, etc.).
EPS = 1e-6


# =====================================================================
#  Types de base
# =====================================================================

#: Un couple origine-destination (OD).
ODPair = Tuple[str, str]

#: Un chemin : suite ordonnee de noms de noeuds, du premier au dernier.
PathNodes = Tuple[str, ...]


def path_links(nodes: Sequence[str]) -> List[Tuple[str, str]]:
    """Retourne les liens (u, v) empruntes par un chemin donne par ses noeuds."""
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


def is_simple_path(nodes: Sequence[str]) -> bool:
    """Vrai si le chemin ne repasse par aucun noeud (contrainte RG2)."""
    return len(nodes) >= 2 and len(set(nodes)) == len(nodes)


# =====================================================================
#  Reseau : topologie (M1 -> tous)
# =====================================================================


@dataclass(frozen=True)
class Link:
    """Un lien oriente du plan de donnees."""

    src: str
    dst: str
    capacity_mbps: float
    delay_ms: float = 1.0
    up: bool = True

    @property
    def key(self) -> Tuple[str, str]:
        return (self.src, self.dst)

    @property
    def name(self) -> str:
        return f"{self.src}-{self.dst}"


@dataclass(frozen=True)
class Topology:
    """Graphe oriente avec capacites. Immuable : une panne produit une copie."""

    topology_id: str
    nodes: Tuple[str, ...]
    links: Tuple[Link, ...]
    source: str = "synthetic"

    # ---- acces -------------------------------------------------------
    def link_map(self) -> Dict[Tuple[str, str], Link]:
        return {l.key: l for l in self.links}

    def active_links(self) -> Tuple[Link, ...]:
        return tuple(l for l in self.links if l.up)

    def capacity(self, src: str, dst: str) -> float:
        return self.link_map()[(src, dst)].capacity_mbps

    def has_link(self, src: str, dst: str, require_up: bool = True) -> bool:
        l = self.link_map().get((src, dst))
        return l is not None and (l.up or not require_up)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_links(self) -> int:
        return len(self.links)

    def mean_capacity(self) -> float:
        caps = [l.capacity_mbps for l in self.links]
        return sum(caps) / len(caps) if caps else 1.0

    def max_capacity(self) -> float:
        return max((l.capacity_mbps for l in self.links), default=1.0)

    # ---- transformations --------------------------------------------
    def with_link_state(self, src: str, dst: str, up: bool,
                        both_directions: bool = True) -> "Topology":
        """Copie de la topologie ou le lien (src, dst) passe a l'etat `up`.

        Par defaut les deux sens sont modifies ensemble : une panne physique
        coupe le lien dans les deux directions.
        """
        pairs = {(src, dst)}
        if both_directions:
            pairs.add((dst, src))
        new_links = tuple(
            replace(l, up=up) if l.key in pairs else l for l in self.links
        )
        return replace(self, links=new_links)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "topology_id": self.topology_id,
            "source": self.source,
            "nodes": list(self.nodes),
            "links": [asdict(l) for l in self.links],
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Topology":
        return Topology(
            topology_id=d["topology_id"],
            source=d.get("source", "synthetic"),
            nodes=tuple(d["nodes"]),
            links=tuple(Link(**l) for l in d["links"]),
        )


# =====================================================================
#  Trafic (M1, M2)
# =====================================================================


@dataclass(frozen=True)
class TrafficMatrix:
    """Matrice de trafic : debit demande en Mbit/s par couple OD."""

    topology_id: str
    t_index: int
    demands: Mapping[ODPair, float]
    generator: str = "unknown"
    seed: Optional[int] = None

    def total(self) -> float:
        return float(sum(self.demands.values()))

    def nonzero(self) -> Dict[ODPair, float]:
        return {k: v for k, v in self.demands.items() if v > EPS}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "topology_id": self.topology_id,
            "t_index": self.t_index,
            "generator": self.generator,
            "seed": self.seed,
            "demands": {f"{s}>{t}": v for (s, t), v in self.demands.items()},
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "TrafficMatrix":
        dem = {tuple(k.split(">")): float(v) for k, v in d["demands"].items()}
        return TrafficMatrix(
            topology_id=d["topology_id"],
            t_index=int(d["t_index"]),
            demands=dem,  # type: ignore[arg-type]
            generator=d.get("generator", "unknown"),
            seed=d.get("seed"),
        )


# =====================================================================
#  I1 : M6 -> M2, compteurs releves
# =====================================================================


@dataclass(frozen=True)
class LinkStats:
    """Compteurs d'un lien sur une fenetre."""

    src: str
    dst: str
    rate_mbps: float
    utilization: float
    drops: float = 0.0


@dataclass(frozen=True)
class LinkStatsSnapshot:
    """I1 : etat des compteurs a un instant, pour tous les liens."""

    timestamp: float
    window_s: float
    links: Tuple[LinkStats, ...]
    #: volumes mesures par couple OD (compteurs de groupes), si disponibles.
    #: couteux : O(|V|^2) compteurs. Utilise par l'ablation \"matrice mesuree\".
    demand_counters: Optional[Mapping[ODPair, float]] = None
    #: volumes entrants et sortants par noeud, lus sur les ports d'hote.
    #: bon marche : O(|V|) compteurs, et c'est l'entree de la tomogravite.
    node_egress: Optional[Mapping[str, float]] = None
    node_ingress: Optional[Mapping[str, float]] = None
    schema_version: str = SCHEMA_VERSION

    def rate_map(self) -> Dict[Tuple[str, str], float]:
        return {(s.src, s.dst): s.rate_mbps for s in self.links}

    def utilization_map(self) -> Dict[Tuple[str, str], float]:
        return {(s.src, s.dst): s.utilization for s in self.links}

    def mlu(self) -> float:
        return max((s.utilization for s in self.links), default=0.0)


@dataclass(frozen=True)
class TMEstimate:
    """Sortie de l'estimateur : matrice estimee et indice de confiance."""

    demands: Mapping[ODPair, float]
    confidence: float
    method: str = "tomogravity"

    def as_matrix(self, topology_id: str, t_index: int) -> TrafficMatrix:
        return TrafficMatrix(topology_id, t_index, self.demands,
                             generator=f"estimated:{self.method}")


# =====================================================================
#  I2 : M2 -> M3, M4, M5 : etat du reseau
# =====================================================================


@dataclass(frozen=True)
class NetworkState:
    """I2 : tout ce que le decideur voit du reseau a un cycle donne."""

    cycle: int
    timestamp: float
    topology: Topology
    tm: TMEstimate
    stats: LinkStatsSnapshot
    #: configuration actuellement installee (None au tout premier cycle)
    current_config: Optional["RoutingConfig"] = None
    schema_version: str = SCHEMA_VERSION

    def demands(self) -> Dict[ODPair, float]:
        return {k: v for k, v in self.tm.demands.items() if v > EPS}


# =====================================================================
#  I3 : M3 -> M4 : la proposition de routage  (CONTRAT CRITIQUE, gele S2)
# =====================================================================


class Representation(str, Enum):
    LINK_WEIGHTS = "link_weights"
    PATHS = "paths"


@dataclass(frozen=True)
class PathSplit:
    """Part du trafic d'un couple OD affectee a un chemin."""

    nodes: PathNodes
    ratio: float

    def links(self) -> List[Tuple[str, str]]:
        return path_links(self.nodes)


@dataclass(frozen=True)
class ODSplit:
    """Repartition complete d'un couple OD sur ses chemins."""

    src: str
    dst: str
    paths: Tuple[PathSplit, ...]

    @property
    def key(self) -> ODPair:
        return (self.src, self.dst)

    def ratio_sum(self) -> float:
        return float(sum(p.ratio for p in self.paths))


@dataclass(frozen=True)
class RoutingProposal:
    """I3 : ce que l'agent propose. Format gele en semaine 2.

    `representation` dit d'ou vient la proposition :
      - `link_weights` : politique apprise (les poids sont fournis a titre
        d'explication, mais c'est `splits` qui fait foi) ;
      - `paths` : methode classique (ECMP, plus court chemin, oracle).

    `splits` est toujours renseigne : c'est la seule partie que le
    verificateur consomme.
    """

    proposal_id: str
    cycle: int
    topology_id: str
    splits: Tuple[ODSplit, ...]
    representation: Representation = Representation.PATHS
    policy_name: str = "unknown"
    model_id: Optional[str] = None
    link_weights: Optional[Mapping[Tuple[str, str], float]] = None
    predicted_mlu: Optional[float] = None
    inference_ms: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def split_map(self) -> Dict[ODPair, ODSplit]:
        return {s.key: s for s in self.splits}

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "cycle": self.cycle,
            "topology_id": self.topology_id,
            "policy": {"name": self.policy_name, "model_id": self.model_id},
            "representation": self.representation.value,
            "splits": [
                {
                    "src": s.src,
                    "dst": s.dst,
                    "paths": [{"nodes": list(p.nodes), "ratio": p.ratio}
                              for p in s.paths],
                }
                for s in self.splits
            ],
            "predicted_mlu": self.predicted_mlu,
            "inference_ms": self.inference_ms,
        }
        if self.link_weights is not None:
            d["link_weights"] = {f"{u}-{v}": w
                                 for (u, v), w in self.link_weights.items()}
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "RoutingProposal":
        splits = tuple(
            ODSplit(
                src=s["src"], dst=s["dst"],
                paths=tuple(PathSplit(tuple(p["nodes"]), float(p["ratio"]))
                            for p in s["paths"]),
            )
            for s in d["splits"]
        )
        lw = d.get("link_weights")
        weights = None
        if lw:
            weights = {tuple(k.split("-")): float(v) for k, v in lw.items()}
        pol = d.get("policy", {})
        return RoutingProposal(
            proposal_id=d["proposal_id"],
            cycle=int(d["cycle"]),
            topology_id=d["topology_id"],
            splits=splits,
            representation=Representation(d.get("representation", "paths")),
            policy_name=pol.get("name", "unknown"),
            model_id=pol.get("model_id"),
            link_weights=weights,  # type: ignore[arg-type]
            predicted_mlu=d.get("predicted_mlu"),
            inference_ms=float(d.get("inference_ms", 0.0)),
        )

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)


# =====================================================================
#  Configuration de routage (M4 -> M5 -> M6)
# =====================================================================


class ConfigOrigin(str, Enum):
    RL = "RL"
    LP = "PL"
    ECMP = "ECMP"
    SPF = "SPF"


@dataclass(frozen=True)
class RoutingConfig:
    """Configuration admissible, prete a etre installee."""

    version: int
    topology_id: str
    splits: Tuple[ODSplit, ...]
    origin: ConfigOrigin = ConfigOrigin.ECMP
    predicted_mlu: Optional[float] = None
    schema_version: str = SCHEMA_VERSION

    def split_map(self) -> Dict[ODPair, ODSplit]:
        return {s.key: s for s in self.splits}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "topology_id": self.topology_id,
            "origin": self.origin.value,
            "predicted_mlu": self.predicted_mlu,
            "splits": [
                {"src": s.src, "dst": s.dst,
                 "paths": [{"nodes": list(p.nodes), "ratio": p.ratio}
                           for p in s.paths]}
                for s in self.splits
            ],
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "RoutingConfig":
        splits = tuple(
            ODSplit(src=s["src"], dst=s["dst"],
                    paths=tuple(PathSplit(tuple(p["nodes"]), float(p["ratio"]))
                                for p in s["paths"]))
            for s in d["splits"]
        )
        return RoutingConfig(
            version=int(d["version"]),
            topology_id=d["topology_id"],
            splits=splits,
            origin=ConfigOrigin(d.get("origin", "ECMP")),
            predicted_mlu=d.get("predicted_mlu"),
        )

    def as_proposal(self, proposal_id: str, cycle: int,
                    policy_name: str) -> RoutingProposal:
        """Vue d'une configuration sous forme de proposition (methodes classiques)."""
        return RoutingProposal(
            proposal_id=proposal_id, cycle=cycle,
            topology_id=self.topology_id, splits=self.splits,
            representation=Representation.PATHS, policy_name=policy_name,
            predicted_mlu=self.predicted_mlu,
        )


# =====================================================================
#  I4 : M4 -> M5 : rapport de verification
# =====================================================================


class VerifStatus(str, Enum):
    ACCEPTED = "ACCEPTED"    # admissible, affinage sans gain significatif
    REFINED = "REFINED"      # admissible, proportions ameliorees par PL-P
    PROJECTED = "PROJECTED"  # inadmissible, projetee sur l'ensemble admissible
    REJECTED = "REJECTED"    # inutilisable, ou PL en echec


class ViolationCode(str, Enum):
    C1_SCHEMA = "C1_SCHEMA"              # structure, NaN, version
    C2_MISSING_OD = "C2_MISSING_OD"      # couple OD sans chemin
    C3_RATIO = "C3_RATIO"                # proportions hors [0,1] ou somme != 1
    C4_BAD_LINK = "C4_BAD_LINK"          # lien inexistant, inactif, chemin non simple
    C5_LOOP = "C5_LOOP"                  # boucle de transmission
    C6_TOO_MANY_BUCKETS = "C6_TOO_MANY_BUCKETS"
    C7_CAPACITY = "C7_CAPACITY"          # MLU > 1


#: Violations qui condamnent la proposition (pas de projection possible).
STRUCTURAL_VIOLATIONS = {ViolationCode.C1_SCHEMA}


@dataclass(frozen=True)
class Violation:
    code: ViolationCode
    detail: str
    where: Optional[str] = None

    def __str__(self) -> str:  # pragma: no cover - affichage
        w = f" [{self.where}]" if self.where else ""
        return f"{self.code.value}{w}: {self.detail}"


@dataclass(frozen=True)
class VerificationReport:
    """I4 : verdict du verificateur sur une proposition."""

    proposal_id: str
    status: VerifStatus
    violations: Tuple[Violation, ...] = ()
    mlu_proposed: Optional[float] = None
    mlu_final: Optional[float] = None
    l1_distance: float = 0.0
    lp_solve_ms: float = 0.0
    overload: bool = False
    schema_version: str = SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return self.status is not VerifStatus.REJECTED

    def codes(self) -> List[str]:
        return [v.code.value for v in self.violations]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "status": self.status.value,
            "violations": [str(v) for v in self.violations],
            "mlu_proposed": self.mlu_proposed,
            "mlu_final": self.mlu_final,
            "l1_distance": self.l1_distance,
            "lp_solve_ms": self.lp_solve_ms,
            "overload": self.overload,
        }


# =====================================================================
#  I5 : M5 -> M8 : decision du garde-fou
# =====================================================================


class Action(str, Enum):
    APPLY = "APPLY"
    HOLD = "HOLD"
    FALLBACK = "FALLBACK"
    ROLLBACK = "ROLLBACK"


@dataclass(frozen=True)
class ShieldContext:
    """Tout ce dont les regles R0 a R9 ont besoin pour decider."""

    cycle: int
    now: float
    elapsed_s: float              # duree du cycle jusqu'ici
    deadline_s: float
    confidence: float             # kappa de l'estimateur
    mlu_current: float
    emergency: bool = False       # panne, ou MLU courante au-dessus du seuil
    frozen: bool = False          # commande operateur : configuration gelee
    force_fallback: bool = False  # commande operateur : repli force


@dataclass(frozen=True)
class ShieldDecision:
    """I5 : ce que le garde-fou autorise."""

    action: Action
    reasons: Tuple[str, ...] = ()
    config: Optional[RoutingConfig] = None
    churn: float = 0.0
    mlu_current: Optional[float] = None
    mlu_candidate: Optional[float] = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "action": self.action.value,
            "reasons": list(self.reasons),
            "config_version": self.config.version if self.config else None,
            "churn": self.churn,
            "mlu_current": self.mlu_current,
            "mlu_candidate": self.mlu_candidate,
        }


# =====================================================================
#  I6 / I7 : M8 <-> M6 : application et evenements
# =====================================================================


@dataclass(frozen=True)
class ApplyResult:
    """Resultat de l'installation d'une configuration."""

    ok: bool
    version: int
    phase1_ms: float = 0.0
    phase2_ms: float = 0.0
    groups_modified: int = 0
    flows_installed: int = 0
    error: Optional[str] = None

    @property
    def total_ms(self) -> float:
        return self.phase1_ms + self.phase2_ms


class EventType(str, Enum):
    LINK_DOWN = "LINK_DOWN"
    LINK_UP = "LINK_UP"
    SWITCH_LEAVE = "SWITCH_LEAVE"
    SWITCH_JOIN = "SWITCH_JOIN"
    INSTALL_ERROR = "INSTALL_ERROR"


@dataclass(frozen=True)
class NetworkEvent:
    """I7 : evenement pousse par le plan de controle vers l'agent."""

    type: EventType
    timestamp: float
    link: Optional[Tuple[str, str]] = None
    detail: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION


# =====================================================================
#  I8 : M8 -> M7 : trace de decision et journal explicatif
# =====================================================================


@dataclass(frozen=True)
class DecisionRecord:
    """Trace complete d'un cycle : c'est la ligne de journal et l'entree de M7."""

    run_id: str
    cycle: int
    timestamp: float
    mode: str
    action: Action
    reasons: Tuple[str, ...]
    verif_status: Optional[VerifStatus] = None
    mlu_before: Optional[float] = None
    mlu_predicted: Optional[float] = None
    mlu_after: Optional[float] = None
    mlu_optimal: Optional[float] = None
    churn: float = 0.0
    config_version: Optional[int] = None
    confidence: Optional[float] = None
    latencies_ms: Mapping[str, float] = field(default_factory=dict)
    top_links: Tuple[Tuple[str, float], ...] = ()
    rerouted_pairs: int = 0
    schema_version: str = SCHEMA_VERSION

    def gap_to_optimum(self) -> Optional[float]:
        """Ecart relatif a l'optimum, en %, si les deux MLU sont connues."""
        if self.mlu_after is None or not self.mlu_optimal:
            return None
        return 100.0 * (self.mlu_after - self.mlu_optimal) / self.mlu_optimal

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value
        d["verif_status"] = self.verif_status.value if self.verif_status else None
        d["reasons"] = list(self.reasons)
        d["latencies_ms"] = dict(self.latencies_ms)
        d["top_links"] = [list(t) for t in self.top_links]
        return d


@dataclass(frozen=True)
class ChangelogEntry:
    """Sortie de M7 : texte lisible par l'operateur, et son controle."""

    cycle: int
    text: str
    generator: str          # "llm" ou "template"
    check_passed: bool
    rejected_reason: Optional[str] = None


# =====================================================================
#  Protocoles : ce que chaque module doit implementer
# =====================================================================


class TrafficEstimator(Protocol):
    """M2."""

    def estimate(self, stats: LinkStatsSnapshot, topology: Topology,
                 routing: Optional[RoutingConfig]) -> TMEstimate: ...


class RoutingPolicy(Protocol):
    """M3 : toute politique, apprise ou classique."""

    name: str

    def propose(self, state: NetworkState) -> RoutingProposal: ...


class Verifier(Protocol):
    """M4."""

    def verify(self, proposal: RoutingProposal, state: NetworkState,
               current: Optional[RoutingConfig]
               ) -> Tuple[VerificationReport, Optional[RoutingConfig]]: ...


class SafetyShield(Protocol):
    """M5."""

    def evaluate(self, report: VerificationReport,
                 candidate: Optional[RoutingConfig],
                 current: Optional[RoutingConfig],
                 ctx: ShieldContext) -> ShieldDecision: ...


__all__ = [
    "SCHEMA_VERSION", "EPS", "ODPair", "PathNodes", "path_links",
    "is_simple_path", "Link", "Topology", "TrafficMatrix", "LinkStats",
    "LinkStatsSnapshot", "TMEstimate", "NetworkState", "Representation",
    "PathSplit", "ODSplit", "RoutingProposal", "ConfigOrigin", "RoutingConfig",
    "VerifStatus", "ViolationCode", "STRUCTURAL_VIOLATIONS", "Violation",
    "VerificationReport", "Action", "ShieldContext", "ShieldDecision",
    "ApplyResult", "EventType", "NetworkEvent", "DecisionRecord",
    "ChangelogEntry", "TrafficEstimator", "RoutingPolicy", "Verifier",
    "SafetyShield",
]
