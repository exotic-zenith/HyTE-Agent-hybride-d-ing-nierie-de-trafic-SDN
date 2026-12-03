"""M3 - Politiques apprises exposees via le contrat commun.

Responsable : T6.

`GNNPolicy` et `MLPPolicy` enveloppent un modele entraine et exposent la meme
methode `propose(state) -> RoutingProposal` que les politiques classiques.
L'orchestrateur ne sait pas s'il parle a un reseau de neurones ou a ECMP :
c'est le patron Strategie de la conception.

Les modeles sont **immuables et horodates** : un enregistrement produit un
fichier `.pt` et une fiche JSON contenant la graine, la configuration et
l'empreinte SHA-256. Au chargement, l'empreinte est verifiee ; un modele qui
ne correspond pas au registre est refuse (ENF-14).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..contracts import NetworkState, ODPair, RoutingProposal
from .batching import single
from .decoder import ActionDecoder
from .features import encode
from .gnn import TEGNN, TEMLP
from .paths import PathCatalog


@dataclass
class ModelCard:
    """Fiche d'un modele entraine : tout ce qu'il faut pour le reproduire."""

    model_id: str
    kind: str                      # "gnn" ou "mlp"
    seed: int
    hidden: int
    layers: int
    train_topologies: List[str]
    sha256: str
    created_at: str
    n_parameters: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    n_nodes: Optional[int] = None   # pour le perceptron, dependant de la topologie
    n_links: Optional[int] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
#  Politiques
# =====================================================================


class LearnedPolicy:
    """Base commune aux politiques apprises."""

    name = "learned"

    def __init__(self, model: torch.nn.Module, catalog: PathCatalog,
                 model_id: Optional[str] = None,
                 deterministic: bool = True,
                 max_buckets: int = 8) -> None:
        self.model = model
        self.model.eval()
        self.catalog = catalog
        self.decoder = ActionDecoder(catalog, max_buckets=max_buckets)
        self.model_id = model_id
        self.deterministic = deterministic
        self._prev_weights: Optional[Dict[Tuple[str, str], float]] = None
        self._sp_cache: Dict = {}

    def set_catalog(self, catalog: PathCatalog) -> None:
        """Apres un changement de topologie : les chemins candidats changent."""
        self.catalog = catalog
        self.decoder.set_catalog(catalog)
        self._sp_cache = {}

    @torch.no_grad()
    def propose(self, state: NetworkState) -> RoutingProposal:
        t0 = time.perf_counter()
        obs = encode(state, self._prev_weights, self._sp_cache)
        action, _logp, _value = self.model.act(single(obs),
                                               deterministic=self.deterministic)
        a = action.numpy()
        pairs = [k for k in state.demands() if self.catalog.has(*k)]
        proposal = self.decoder.decode(
            a, list(obs.link_order), pairs,
            proposal_id=f"{self.name}-c{state.cycle}", cycle=state.cycle,
            topology_id=state.topology.topology_id, policy_name=self.name,
            model_id=self.model_id,
            inference_ms=(time.perf_counter() - t0) * 1000.0)
        self._prev_weights = dict(proposal.link_weights or {})
        return proposal


class GNNPolicy(LearnedPolicy):
    """Politique sur graphe : generalise aux topologies non vues."""

    name = "gnn"


class MLPPolicy(LearnedPolicy):
    """Variante perceptron : une politique par topologie (ablation)."""

    name = "mlp"


# =====================================================================
#  Enregistrement et chargement
# =====================================================================


def save_model(model: torch.nn.Module, directory: str, model_id: str,
               seed: int, train_topologies: Sequence[str],
               metrics: Optional[Dict[str, float]] = None) -> ModelCard:
    """Enregistre le modele et sa fiche, avec empreinte SHA-256."""
    os.makedirs(directory, exist_ok=True)
    pt_path = os.path.join(directory, f"{model_id}.pt")
    torch.save(model.state_dict(), pt_path)

    is_gnn = isinstance(model, TEGNN)
    card = ModelCard(
        model_id=model_id,
        kind="gnn" if is_gnn else "mlp",
        seed=seed,
        hidden=getattr(model, "hidden", 0) if is_gnn else model.body[0].out_features,
        layers=getattr(model, "n_layers", 0) if is_gnn else 2,
        train_topologies=list(train_topologies),
        sha256=sha256_file(pt_path),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        n_parameters=model.n_parameters(),
        metrics=dict(metrics or {}),
        n_nodes=None if is_gnn else model.n_nodes,
        n_links=None if is_gnn else model.n_links,
    )
    with open(os.path.join(directory, f"{model_id}.json"), "w",
              encoding="utf-8") as f:
        f.write(card.to_json())
    return card


def load_model(directory: str, model_id: str,
               verify_hash: bool = True) -> Tuple[torch.nn.Module, ModelCard]:
    """Recharge un modele apres verification de son empreinte."""
    json_path = os.path.join(directory, f"{model_id}.json")
    pt_path = os.path.join(directory, f"{model_id}.pt")
    with open(json_path, encoding="utf-8") as f:
        card = ModelCard(**json.load(f))

    if verify_hash:
        actual = sha256_file(pt_path)
        if actual != card.sha256:
            raise ValueError(
                f"empreinte du modele {model_id} differente du registre "
                f"(attendue {card.sha256[:12]}, lue {actual[:12]}) : "
                "le fichier a ete modifie, chargement refuse")

    if card.kind == "gnn":
        model: torch.nn.Module = TEGNN(hidden=card.hidden, layers=card.layers)
    else:
        model = TEMLP(n_nodes=card.n_nodes or 0, n_links=card.n_links or 0,
                      hidden=card.hidden)
    model.load_state_dict(torch.load(pt_path, map_location="cpu",
                                     weights_only=True))
    model.eval()
    return model, card


def make_policy(model: torch.nn.Module, catalog: PathCatalog,
                card: Optional[ModelCard] = None,
                deterministic: bool = True,
                max_buckets: int = 8) -> LearnedPolicy:
    """Construit la politique correspondant au type de modele."""
    cls = GNNPolicy if isinstance(model, TEGNN) else MLPPolicy
    return cls(model, catalog, model_id=card.model_id if card else None,
               deterministic=deterministic, max_buckets=max_buckets)
