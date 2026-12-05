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


# Attributs que RyuApp.__init__ cree et dont sa boucle d'evenements depend.
# Les reaffecter dans le controleur casse Ryu sans erreur visible au
# chargement : `self.events = []` remplacait la file des evenements OpenFlow,
# la boucle mourait au demarrage et aucun commutateur n'etait jamais traite.
RYU_APP_INTERNALS = {"events", "_events_sem", "event_handlers", "observers",
                     "threads", "main_thread", "_event_stop", "is_active"}


def test_controller_does_not_overwrite_ryu_internals(controller_ast):
    overwritten = sorted({
        t.attr for node in ast.walk(controller_ast)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
        for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
        and t.value.id == "self" and t.attr in RYU_APP_INTERNALS})
    assert not overwritten, f"attributs internes de Ryu reaffectes : {overwritten}"


def test_hosts_reach_each_other_without_gateway():
    """Le masque de l'interface des hotes doit couvrir tous les hotes.

    Mininet ne pose pas de route par defaut : un hote en 10.0.0.1/24 n'a
    aucune route vers 10.0.1.1, et iperf3 echoue avec "Network is unreachable"
    avant meme d'emettre un paquet.
    """
    import ipaddress
    from hyte.m1_testbed.mininet_topo import HOST_PREFIX_LEN
    net = ipaddress.ip_network(f"{host_ip(0)}/{HOST_PREFIX_LEN}", strict=False)
    outside = [host_ip(i) for i in range(60)
               if ipaddress.ip_address(host_ip(i)) not in net]
    assert not outside, f"hotes hors de {net}, donc injoignables : {outside[:3]}"


def test_each_iperf_flow_has_its_own_server():
    """Un serveur iperf3 ne sert qu'un client a la fois.

    Avec un seul serveur par hote, 83 flux sur 114 etaient refuses ("the
    server is busy running a test") et l'agent voyait une matrice amputee.
    """
    from hyte.m1_testbed.mininet_topo import plan_flows
    from hyte.m1_testbed.traffic import gravity
    topo = builtin("abilene")
    nodes = list(topo.nodes)
    flows = plan_flows(nodes, dict(gravity(topo, seed=0, target_load=0.7).demands),
                       scale=0.01, tcp_flows=4)
    servers = [(f["dst"], f["port"]) for f in flows]
    assert len(servers) == len(set(servers)), "deux flux partagent un serveur"
    n = len(nodes)
    assert sum(f["proto"] == "udp" for f in flows) == n * (n - 1)
    assert sum(f["proto"] == "tcp" for f in flows) == 4
    assert len({f["log"] for f in flows}) == len(flows), "deux flux, un journal"


def test_traffic_waits_for_a_routing():
    """Le trafic ne doit pas partir avant qu'un routage soit installe.

    Le controleur ne recharge rien au demarrage : sans cette attente, les
    clients iperf3 demarrent face a des commutateurs sans regles et abandonnent.
    """
    from hyte.m1_testbed.mininet_topo import wait_for_routing
    answers = iter([{"labels": 0}, {"labels": 0}, {"labels": 138}])
    assert wait_for_routing("", timeout_s=5, poll_s=0, fetch=lambda: next(answers))

    def down():
        raise OSError("controleur injoignable")
    assert not wait_for_routing("", timeout_s=0.05, poll_s=0.01, fetch=down)
    assert not wait_for_routing("", timeout_s=0.05, poll_s=0.01,
                                fetch=lambda: {"labels": 0})


def test_collect_iperf_counts_only_iperf_reports(tmp_path):
    """summary.json et last_config.json ne sont pas des flux TCP."""
    import json
    from hyte.m1_testbed.mininet_topo import collect_iperf
    udp = {"end": {"sum": {"bits_per_second": 2e6, "lost_packets": 1,
                           "packets": 100}}}
    tcp = {"end": {"sum_sent": {"bits_per_second": 3e6, "retransmits": 4}}}
    files = {"udp_A_B.json": udp, "tcp_A_C.json": tcp,
             "summary.json": {"throughput_mbps": 99.0},
             "last_config.json": {"version": 3, "splits": []}}
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    r = collect_iperf(str(tmp_path))
    assert (r["n_udp"], r["n_tcp"]) == (1, 1)
    assert r["throughput_mbps"] == 5.0 and r["tcp_retransmits"] == 4
    assert r["loss_pct"] == 1.0
