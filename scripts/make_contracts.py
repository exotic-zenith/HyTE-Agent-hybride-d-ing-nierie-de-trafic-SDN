"""Genere les fixtures de contrat (dossier `contracts/`).

Responsable : T1.

Chaque module est developpe contre des simulacres de ses voisins et valide
par des tests de contrat qui rejouent ces fixtures. Les regenerer apres un
changement de `hyte/contracts.py` fait apparaitre immediatement toute rupture
de compatibilite.

    python scripts/make_contracts.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, ".")

from hyte.contracts import SCHEMA_VERSION, NetworkState, TMEstimate, LinkStatsSnapshot  # noqa: E402
from hyte.m1_testbed.topology import builtin                      # noqa: E402
from hyte.m1_testbed.traffic import gravity                       # noqa: E402
from hyte.m3_decision.baselines import ECMPPolicy, ecmp_config    # noqa: E402
from hyte.m3_decision.paths import PathCatalog                    # noqa: E402
from hyte.m4_verification.verifier import LPVerifier              # noqa: E402

OUT = "contracts/fixtures"


def write(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"  {path}")


def main() -> None:
    topo = builtin("abilene")
    tm = gravity(topo, seed=0, target_load=0.7)
    demands = dict(tm.demands)
    catalog = PathCatalog(topo, k=4)

    state = NetworkState(cycle=1, timestamp=0.0, topology=topo,
                         tm=TMEstimate(demands, 1.0, "fixture"),
                         stats=LinkStatsSnapshot(0.0, 5.0, tuple()))

    print(f"fixtures du contrat, version {SCHEMA_VERSION} :")
    write("topology.json", topo.to_dict())
    write("traffic_matrix.json", tm.to_dict())

    proposal = ECMPPolicy().propose(state)
    write("routing_proposal.json", proposal.to_dict())

    report, config = LPVerifier(catalog).verify(proposal, state, None)
    write("verification_report.json", report.to_dict())
    if config is not None:
        write("routing_config.json", config.to_dict())

    write("ecmp_fallback.json",
          ecmp_config(topo, catalog.pairs(), 0).to_dict())

    # une proposition deliberement invalide : tout verificateur doit la rejeter
    bad = proposal.to_dict()
    bad["splits"][0]["paths"][0]["ratio"] = float("nan")
    write("routing_proposal_invalide.json",
          json.loads(json.dumps(bad, default=lambda o: None)
                     .replace("NaN", "null")))
    print("\nTerminé. Les tests de contrat rejouent ces fichiers.")


if __name__ == "__main__":
    main()
