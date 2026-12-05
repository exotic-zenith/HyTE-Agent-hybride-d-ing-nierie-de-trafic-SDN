"""M1 - Banc d'essai Mininet.

Responsable : T2, avec T7.

**Ce fichier ne tourne que sous Linux avec Mininet** (il doit etre lance en
root). Il construit le reseau emule a partir d'une topologie HyTE, rejoue une
matrice de trafic avec iperf3 et mesure delai et pertes.

    sudo python -m hyte.m1_testbed.mininet_topo --topology abilene \\
        --controller 127.0.0.1:6653 --scale 0.01 --duration 60

Mise a l'echelle : Mininet ne tient pas le gigabit sur un seul hote. Les
capacites sont divisees par `1/scale` (0,01 par defaut : un lien de 1 Gbit/s
devient 10 Mbit/s). Les comparaisons restent valides puisque la matrice de
trafic est mise a l'echelle de la meme facon.

Les adresses sont statiques (10.0.i.1, interface en /16, pour l'hote de si) et les tables ARP
sont pre-remplies : aucune inondation ARP ne vient fausser les mesures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

# Les imports Mininet sont tardifs : ce module doit rester importable sous
# Windows pour les tests unitaires de construction de commandes.
try:
    from mininet.cli import CLI
    from mininet.link import TCLink
    from mininet.log import error, info, setLogLevel
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController
    MININET_AVAILABLE = True
except ImportError:                              # pragma: no cover
    MININET_AVAILABLE = False
    Mininet = object                             # type: ignore[assignment,misc]

from ..contracts import ODPair, Topology
from .topology import builtin, load_any, scale_capacities


# Chaque hote a son /24 pour le routage du controleur (10.0.i.0/24 vers le
# commutateur i), mais son interface est en /16 : tous les hotes sont alors
# joignables sans passerelle. En /24, un hote n'a aucune route vers les autres
# (Mininet ne pose pas de route par defaut) et tout envoi echoue sur place
# avec "Network is unreachable".
HOST_PREFIX_LEN = 16


def host_ip(index: int) -> str:
    return f"10.0.{index}.1"


def host_mac(index: int) -> str:
    return f"00:00:00:00:{index // 256:02x}:{index % 256:02x}"


def dpid_of(index: int) -> str:
    return f"{index + 1:016x}"


# =====================================================================
#  Construction du reseau
# =====================================================================


def build_network(topo: Topology, controller: str = "127.0.0.1:6653",
                  scale: float = 0.01, max_queue: int = 100):
    """Construit le reseau Mininet correspondant a la topologie."""
    if not MININET_AVAILABLE:                    # pragma: no cover
        raise RuntimeError(
            "Mininet n'est pas disponible : ce module ne tourne que sur Linux, "
            "en root, avec Mininet installe.")

    host, port = controller.split(":")
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink,
                  autoSetMacs=False, build=False)
    net.addController("c0", controller=RemoteController, ip=host, port=int(port))

    nodes = list(topo.nodes)
    switches, hosts = {}, {}
    for i, name in enumerate(nodes):
        sw = net.addSwitch(f"s{i + 1}", dpid=dpid_of(i),
                           protocols="OpenFlow13", failMode="secure")
        h = net.addHost(f"h{i + 1}", ip=f"{host_ip(i)}/{HOST_PREFIX_LEN}", mac=host_mac(i))
        net.addLink(h, sw)                       # port 1 du commutateur
        switches[name] = sw
        hosts[name] = h

    seen = set()
    for l in topo.links:
        key = frozenset((l.src, l.dst))
        if key in seen:
            continue
        seen.add(key)
        net.addLink(switches[l.src], switches[l.dst],
                    bw=max(l.capacity_mbps * scale, 0.1),
                    delay=f"{l.delay_ms}ms", max_queue_size=max_queue,
                    use_htb=True)
    net.build()
    return net, hosts, nodes


def set_static_arp(net, hosts: Dict[str, object], nodes: List[str]) -> None:
    """Pre-remplit les tables ARP : pas d'inondation pendant les mesures."""
    for name, h in hosts.items():
        for j, other in enumerate(nodes):
            if other == name:
                continue
            h.cmd(f"arp -s {host_ip(j)} {host_mac(j)}")   # type: ignore[attr-defined]


# =====================================================================
#  Rejeu d'une matrice de trafic
# =====================================================================


IPERF_BASE_PORT = 5201


def plan_flows(nodes: List[str], demands: Dict[ODPair, float], scale: float,
               tcp_flows: int = 4) -> List[Dict[str, object]]:
    """Planifie les flux : un flux UDP par couple OD, plus quelques flux TCP.

    Un serveur iperf3 ne sert qu'un client a la fois ; les autres recoivent
    "the server is busy running a test". Chaque flux recoit donc son propre
    port sur l'hote destination (5201, 5202, ... par destination).
    """
    known = set(nodes)
    next_port: Dict[str, int] = {}
    flows: List[Dict[str, object]] = []

    def add(proto: str, s: str, t: str, rate: Optional[float]) -> None:
        port = next_port.get(t, IPERF_BASE_PORT)
        next_port[t] = port + 1
        flows.append({"proto": proto, "src": s, "dst": t, "port": port,
                      "rate_mbps": rate, "log": f"{proto}_{s}_{t}.json"})

    for (s, t), d in sorted(demands.items(), key=lambda kv: -kv[1]):
        if d <= 0 or s == t or s not in known or t not in known:
            continue
        add("udp", s, t, max(d * scale, 0.01))

    for k in range(tcp_flows):
        s = nodes[k % len(nodes)]
        t = nodes[(k + len(nodes) // 2) % len(nodes)]
        if s != t:
            add("tcp", s, t, None)
    return flows


def start_iperf_servers(hosts: Dict[str, object],
                        flows: List[Dict[str, object]]) -> None:
    """Un serveur iperf3 par flux, sur le port que plan_flows lui a donne."""
    for dst, port in sorted({(f["dst"], f["port"]) for f in flows}):
        hosts[dst].cmd(                                   # type: ignore[attr-defined]
            f"iperf3 -s -D -p {port} > /dev/null 2>&1")
    time.sleep(1.0)


def replay_matrix(hosts: Dict[str, object], nodes: List[str],
                  demands: Dict[ODPair, float], scale: float,
                  duration_s: int = 30, out_dir: str = "results/mininet",
                  tcp_flows: int = 4) -> List[Dict[str, object]]:
    """Rejoue une matrice : un flux UDP par couple OD, plus quelques flux TCP.

    Les flux UDP portent la matrice elle-meme (debit impose). Les flux TCP
    longs servent a mesurer les retransmissions, donc le reordonnancement
    (ENF-07).
    """
    os.makedirs(out_dir, exist_ok=True)
    # iperf3 --logfile ajoute a la fin du fichier : sans ce menage, les
    # rapports de plusieurs executions s'empilent et json.load les rejette.
    for name in os.listdir(out_dir):
        if name.startswith(("udp_", "tcp_")) and name.endswith(".json"):
            os.remove(os.path.join(out_dir, name))

    index = {n: i for i, n in enumerate(nodes)}
    flows = plan_flows([n for n in nodes if n in hosts], demands, scale,
                       tcp_flows)
    start_iperf_servers(hosts, flows)

    for f in flows:
        udp = f"-u -b {f['rate_mbps']}M " if f["proto"] == "udp" else ""
        log = os.path.join(out_dir, str(f["log"]))
        hosts[f["src"]].cmd(                              # type: ignore[attr-defined]
            f"iperf3 -c {host_ip(index[f['dst']])} -p {f['port']} {udp}"
            f"-t {duration_s} -J --logfile {log} > /dev/null 2>&1 &")

    n_udp = sum(1 for f in flows if f["proto"] == "udp")
    info(f"*** {n_udp} flux UDP et {len(flows) - n_udp} flux TCP lances\n")
    return flows


def measure_rtt(hosts: Dict[str, object], nodes: List[str],
                pairs: int = 10, count: int = 20,
                interval: float = 0.1) -> List[float]:
    """Mesure le RTT entre quelques couples : delai moyen et 95e centile."""
    index = {n: i for i, n in enumerate(nodes)}
    rtts: List[float] = []
    for k in range(min(pairs, len(nodes))):
        s = nodes[k]
        t = nodes[(k + len(nodes) // 3) % len(nodes)]
        if s == t:
            continue
        out = hosts[s].cmd(                               # type: ignore[attr-defined]
            f"ping -c {count} -i {interval} -q {host_ip(index[t])}")
        for line in out.splitlines():
            if "rtt min/avg/max" in line or "round-trip" in line:
                try:
                    rtts.append(float(line.split("=")[1].split("/")[1]))
                except (IndexError, ValueError):
                    pass
    return rtts


def collect_iperf(out_dir: str) -> Dict[str, float]:
    """Agrege les rapports iperf3 : debit, pertes, retransmissions."""
    total_mbps = lost = sent = retrans = 0.0
    n_udp = n_tcp = 0
    for name in os.listdir(out_dir) if os.path.isdir(out_dir) else []:
        # seuls les rapports iperf3 : summary.json et last_config.json vivent
        # dans le meme dossier et etaient comptes comme des flux TCP
        if not (name.startswith(("udp_", "tcp_")) and name.endswith(".json")):
            continue
        try:
            with open(os.path.join(out_dir, name), encoding="utf-8") as f:
                data = json.load(f)
            end = data.get("end", {})
            if name.startswith("udp_"):
                s = end.get("sum", {})
                total_mbps += s.get("bits_per_second", 0.0) / 1e6
                lost += s.get("lost_packets", 0)
                sent += s.get("packets", 0)
                n_udp += 1
            else:
                s = end.get("sum_sent", {})
                total_mbps += s.get("bits_per_second", 0.0) / 1e6
                retrans += s.get("retransmits", 0) or 0
                n_tcp += 1
        except (OSError, ValueError, KeyError):
            continue
    return {"throughput_mbps": total_mbps,
            "loss_pct": 100.0 * lost / sent if sent else 0.0,
            "tcp_retransmits": retrans, "n_udp": n_udp, "n_tcp": n_tcp}


def wait_for_routing(api: str, timeout_s: float, poll_s: float = 1.0,
                     fetch=None) -> bool:
    """Attend qu'une configuration de routage soit installee.

    Les commutateurs sont en failMode secure : sans regles, ils jettent tout.
    Un client iperf3 qui demarre avant le routage echoue a se connecter et
    abandonne. Le controleur ne recharge pas de configuration au demarrage :
    c'est l'agent qui installe l'ECMP de depart. On attend donc qu'il l'ait
    fait, ce que /health signale par un nombre d'etiquettes MPLS non nul.
    """
    if fetch is None:
        def fetch():
            with urllib.request.urlopen(f"{api}/health", timeout=2) as r:
                return json.load(r)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if fetch().get("labels", 0) > 0:
                return True
        except (OSError, ValueError):
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_s)


# =====================================================================
#  Point d'entree
# =====================================================================


def main(argv: Optional[List[str]] = None) -> int:    # pragma: no cover
    p = argparse.ArgumentParser(description="Banc d'essai Mininet pour HyTE")
    p.add_argument("--topology", default="abilene",
                   help="nom embarque ou chemin d'un fichier")
    p.add_argument("--controller", default="127.0.0.1:6653")
    p.add_argument("--scale", type=float, default=0.01,
                   help="facteur de mise a l'echelle des capacites")
    p.add_argument("--duration", type=int, default=60)
    p.add_argument("--load", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/mininet")
    p.add_argument("--api", default="http://127.0.0.1:8080/hyte/v1",
                   help="API REST du controleur, pour attendre le routage")
    p.add_argument("--routing-timeout", type=int, default=300,
                   help="attente maximale du routage, en s (0 : ne pas attendre)")
    p.add_argument("--cli", action="store_true",
                   help="ouvre la console Mininet a la fin")
    args = p.parse_args(argv)

    setLogLevel("info")
    from .traffic import gravity

    try:
        topo = builtin(args.topology)
    except KeyError:
        topo = load_any(args.topology)
    tm = gravity(topo, seed=args.seed, target_load=args.load)

    net, hosts, nodes = build_network(topo, args.controller, args.scale)
    try:
        # build() cree seulement les noeuds : start() lance les commutateurs
        # et les relie au controleur. Sans lui, aucun commutateur ne se
        # connecte et, en failMode secure, tout le trafic est perdu.
        net.start()
        info("*** attente de la connexion des commutateurs au controleur\n")
        if not net.waitConnected(timeout=30):
            error(f"*** ERREUR : commutateurs non connectes a {args.controller} "
                  "apres 30 s. Le controleur Ryu tourne-t-il ?\n")
            return 1
        info("*** attente de la decouverte des liens (LLDP)\n")
        time.sleep(8)
        set_static_arp(net, hosts, nodes)

        if args.routing_timeout > 0:
            info("*** attente du routage : lancer maintenant l'agent "
                 "(README, etape 9.7)\n")
            if not wait_for_routing(args.api, args.routing_timeout):
                error(f"*** ERREUR : aucun routage installe apres "
                      f"{args.routing_timeout} s. L'agent tourne-t-il ?\n")
                return 1
            info("*** routage installe\n")

        info("*** rejeu de la matrice de trafic\n")
        replay_matrix(hosts, nodes, dict(tm.demands), args.scale,
                      args.duration, args.out)
        time.sleep(args.duration + 2)

        info("*** mesure des RTT\n")
        rtts = measure_rtt(hosts, nodes)
        results = collect_iperf(args.out)
        if rtts:
            rtts.sort()
            results["rtt_mean_ms"] = sum(rtts) / len(rtts)
            results["rtt_p95_ms"] = rtts[int(0.95 * (len(rtts) - 1))]

        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        info(f"*** resultats : {json.dumps(results, indent=2)}\n")

        if args.cli:
            CLI(net)
    finally:
        net.stop()
    return 0


if __name__ == "__main__":                        # pragma: no cover
    sys.exit(main())
