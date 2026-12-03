"""Coherence entre le banc Mininet et l'application Ryu.

Responsables : T7 et T2.

Le controleur (`hyte_controller.py`) tourne sous Python 3.9 avec Ryu et ne
peut pas etre importe ici. Ses conventions doivent pourtant rester alignees
sur celles du script Mininet : numerotation des dpid, adresses des hotes,
port d'acces. Une divergence ne se verrait qu'a l'execution sur la VM, sous la
forme d'un trafic silencieusement perdu. On extrait donc les fonctions et
constantes du controleur par analyse syntaxique, sans importer Ryu.
"""

from __future__ import annotations

import ast
import os

import pytest

from hyte.m1_testbed.mininet_topo import dpid_of, host_ip
from hyte.m1_testbed.topology import builtin
from hyte.m6_execution.openflow import PortMap

CONTROLLER = os.path.join(os.path.dirname(__file__), "..", "hyte",
                          "m6_execution", "controller", "hyte_controller.py")


@pytest.fixture(scope="module")
def controller_ast():
    with open(CONTROLLER, encoding="utf-8") as f:
        return ast.parse(f.read())


def _function(tree, name):
    """Compile une fonction de premier niveau du controleur, sans ses imports."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            module = ast.Module(body=[node], type_ignores=[])
            ns: dict = {}
            exec(compile(module, CONTROLLER, "exec"), ns)       # noqa: S102
            return ns[name]
    raise AssertionError(f"fonction {name} absente du controleur")


def _constant(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"constante {name} absente du controleur")


def test_controller_subnet_matches_mininet_hosts(controller_ast):
    """L'hote du commutateur de dpid d doit etre dans le sous-reseau route vers d."""
    host_subnet = _function(controller_ast, "host_subnet")
    for index in range(60):
        dpid = int(dpid_of(index), 16)
        ip = host_ip(index)
        subnet = host_subnet(dpid)
        assert ip.rsplit(".", 1)[0] == subnet.rsplit(".", 1)[0], (
            f"commutateur d'indice {index} (dpid {dpid}) : hote {ip}, "
            f"mais le controleur route {subnet}/24")


def test_host_port_is_first_port(controller_ast):
    """Mininet relie l'hote en premier : c'est le port 1 du commutateur."""
    assert _constant(controller_ast, "HOST_PORT") == 1
    assert PortMap(builtin("abilene")).host_port("ATLA") == 1


def test_mpls_labels_do_not_collide_with_reserved_range(controller_ast):
    """Les etiquettes MPLS 0 a 15 sont reservees par la norme (RFC 3032)."""
    assert _constant(controller_ast, "FIRST_LABEL") >= 16


def test_weight_scale_matches_offline_translation(controller_ast):
    """Le controleur et la traduction hors ligne doivent arrondir pareil."""
    from hyte.m6_execution.openflow import WEIGHT_SCALE
    assert _constant(controller_ast, "WEIGHT_SCALE") == WEIGHT_SCALE


def test_dpids_are_one_based_and_unique():
    dpids = [int(dpid_of(i), 16) for i in range(200)]
    assert dpids[0] == 1
    assert len(set(dpids)) == len(dpids)
