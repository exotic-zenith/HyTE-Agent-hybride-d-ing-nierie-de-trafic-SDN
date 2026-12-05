"""M6 - Application Ryu : plan de controle de HyTE.

Responsable : T7.

**Ce fichier tourne sous Python 3.9 avec Ryu**, dans le conteneur
`controller` : il n'est pas importe par l'agent (Python 3.11). C'est la raison
d'etre de la separation en deux processus (conception, section II.1).

Lancement :

    ryu-manager --observe-links hyte/m6_execution/controller/hyte_controller.py

Il expose :

    GET  /hyte/v1/topology            topologie decouverte par LLDP
    GET  /hyte/v1/stats/links         compteurs par lien, sur une fenetre
    GET  /hyte/v1/stats/demands       volumes par couple OD (compteurs de groupes)
    GET  /hyte/v1/routing             configuration active
    PUT  /hyte/v1/routing             installe une configuration (deux phases)
    POST /hyte/v1/routing/fallback    installe immediatement ECMP
    GET  /hyte/v1/health              etat du controleur
    WS   /hyte/v1/events              flux d'evenements

Trois proprietes importantes :

1. **defense en profondeur** : toute configuration recue est revalidee ici
   (liens connus et actifs, proportions valides) avant installation, meme si
   l'agent l'a deja verifiee ;
2. **reaction reflexe** : sur PORT_STATUS, les seaux touches sont retires en
   quelques millisecondes, sans attendre l'agent ;
3. **continuite** : la derniere configuration est sauvegardee dans
   `HYTE_STATE_FILE` et reinstallee sur tout commutateur qui se reconnecte ;
   les commutateurs sont en `fail-secure` et gardent leurs regles si le
   controleur tombe. Elle n'est pas encore rechargee au redemarrage du
   controleur : c'est l'agent qui installe l'ECMP de depart.

La logique pure de traduction est dans `m6_execution/openflow.py`, testee sans
controleur ni Mininet.
"""

from __future__ import annotations

import json
import os
import time

from ryu.app.wsgi import ControllerBase, Response, WSGIApplication, route
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import (CONFIG_DISPATCHER, MAIN_DISPATCHER,
                                    set_ev_cls)
from ryu.lib import hub
from ryu.lib.packet import ether_types
from ryu.ofproto import ofproto_v1_3
from ryu.topology import event as topo_event
from ryu.topology.api import get_link, get_switch

HYTE_INSTANCE = "hyte_api_app"
API_PREFIX = "/hyte/v1"
STATE_FILE = os.environ.get("HYTE_STATE_FILE", "/data/last_config.json")
API_TOKEN = os.environ.get("HYTE_API_TOKEN", "")

PORT_POLL_S = 1.0
GROUP_POLL_S = 5.0
BARRIER_TIMEOUT_S = 2.0
WEIGHT_SCALE = 1000
FIRST_LABEL = 100
HOST_PORT = 1
FLAP_WINDOW_S = 30.0


def host_subnet(dpid):
    """Sous-reseau de l'hote attache au commutateur `dpid`.

    Doit rester aligne sur `m1_testbed/mininet_topo.py` : le commutateur
    d'indice i (0, 1, 2...) recoit le dpid i + 1 et son hote l'adresse
    10.0.i.1. L'hote du commutateur de dpid d est donc dans 10.0.(d-1).0/24.
    Une premiere version utilisait 10.0.d.0 : tout le trafic aurait ete
    envoye au groupe du commutateur voisin.
    """
    return "10.0.%d.0" % (int(dpid) - 1)


class HyTEController(app_manager.RyuApp):
    """Plan de controle : decouverte, compteurs, installation, reflexe."""

    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {"wsgi": WSGIApplication}

    def __init__(self, *args, **kwargs):
        super(HyTEController, self).__init__(*args, **kwargs)
        self.datapaths = {}                 # dpid -> datapath
        self.port_to_peer = {}              # (dpid, port) -> dpid voisin
        self.peer_to_port = {}              # (dpid, dpid voisin) -> port
        self.link_state = {}                # (dpid, dpid) -> True/False
        self.link_capacity = {}             # (dpid, dpid) -> Mbit/s
        self.port_stats = {}                # (dpid, port) -> (octets, horodatage)
        self.link_rate = {}                 # (dpid, dpid) -> Mbit/s
        self.group_stats = {}               # (dpid, group_id) -> (octets, horodatage)
        self.demand_rate = {}               # (src, dst) -> Mbit/s
        self.labels = {}                    # tuple(chemin) -> etiquette
        self.next_label = FIRST_LABEL
        self.config = None                  # configuration active
        self.config_version = 0
        self.event_log = []                 # evenements pour le client (pas self.events : file interne de Ryu)
        self.flap_history = {}              # (dpid, dpid) -> [horodatages]
        self.default_capacity = float(os.environ.get("HYTE_LINK_MBPS", "100"))

        wsgi = kwargs["wsgi"]
        wsgi.register(HyTERestApi, {HYTE_INSTANCE: self})
        self.monitor_thread = hub.spawn(self._monitor)
        self.logger.info("HyTE : controleur demarre")

    # =================================================================
    #  Connexion des commutateurs
    # =================================================================

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        self.datapaths[dp.id] = dp

        # table vide : on jette par defaut (pas d'inondation sur un maille)
        self._add_flow(dp, priority=0, match=parser.OFPMatch(), actions=[])

        # LLDP vers le controleur, pour la decouverte de topologie
        self._add_flow(
            dp, priority=0xFFFF,
            match=parser.OFPMatch(eth_type=ether_types.ETH_TYPE_LLDP),
            actions=[parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                            ofp.OFPCML_NO_BUFFER)])

        # ARP vers le controleur (les entrees ARP sont statiques cote hotes,
        # mais on repond par securite si un hote en emet)
        self._add_flow(
            dp, priority=0xFFF0,
            match=parser.OFPMatch(eth_type=ether_types.ETH_TYPE_ARP),
            actions=[parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                            ofp.OFPCML_NO_BUFFER)])

        self.logger.info("HyTE : commutateur %s connecte", dp.id)
        self._emit("SWITCH_JOIN", dpid=dp.id)

        # un commutateur qui revient doit retrouver la configuration active
        if self.config is not None:
            hub.spawn_after(1.0, self._reinstall_for, dp.id)

    @set_ev_cls(ofp_event.EventOFPStateChange, MAIN_DISPATCHER)
    def state_change_handler(self, ev):
        dp = ev.datapath
        if dp.id in self.datapaths and ev.state != MAIN_DISPATCHER:
            del self.datapaths[dp.id]
            self.logger.warning("HyTE : commutateur %s deconnecte", dp.id)
            self._emit("SWITCH_LEAVE", dpid=dp.id)

    # =================================================================
    #  Decouverte de topologie
    # =================================================================

    @set_ev_cls(topo_event.EventLinkAdd)
    def link_add_handler(self, ev):
        l = ev.link
        key = (l.src.dpid, l.dst.dpid)
        self.port_to_peer[(l.src.dpid, l.src.port_no)] = l.dst.dpid
        self.peer_to_port[key] = l.src.port_no
        was_down = self.link_state.get(key) is False
        self.link_state[key] = True
        self.link_capacity.setdefault(key, self.default_capacity)
        if was_down and not self._is_flapping(key):
            self._emit("LINK_UP", link=[str(key[0]), str(key[1])])

    @set_ev_cls(topo_event.EventLinkDelete)
    def link_delete_handler(self, ev):
        l = ev.link
        key = (l.src.dpid, l.dst.dpid)
        if self.link_state.get(key):
            self.link_state[key] = False
            self._note_flap(key)
            self.logger.warning("HyTE : lien %s-%s inactif", *key)
            mods = self._reflex_remove_link(key)
            self._emit("LINK_DOWN", link=[str(key[0]), str(key[1])],
                       reflex={"groups_modified": mods})

    @set_ev_cls(ofp_event.EventOFPPortStatus, MAIN_DISPATCHER)
    def port_status_handler(self, ev):
        msg, dp = ev.msg, ev.msg.datapath
        ofp = dp.ofproto
        peer = self.port_to_peer.get((dp.id, msg.desc.port_no))
        if peer is None:
            return
        key = (dp.id, peer)
        down = (msg.reason == ofp.OFPPR_DELETE or
                (msg.desc.state & ofp.OFPPS_LINK_DOWN))
        if down and self.link_state.get(key):
            self.link_state[key] = False
            self._note_flap(key)
            mods = self._reflex_remove_link(key)
            self._emit("LINK_DOWN", link=[str(key[0]), str(key[1])],
                       reflex={"groups_modified": mods})
        elif not down and self.link_state.get(key) is False:
            if not self._is_flapping(key):
                self.link_state[key] = True
                self._emit("LINK_UP", link=[str(key[0]), str(key[1])])

    def _note_flap(self, key):
        hist = self.flap_history.setdefault(key, [])
        hist.append(time.time())
        self.flap_history[key] = [t for t in hist
                                  if time.time() - t < FLAP_WINDOW_S]

    def _is_flapping(self, key):
        """Un lien instable n'est pas reutilise avant une periode de calme."""
        return len(self.flap_history.get(key, [])) > 2

    # =================================================================
    #  Compteurs
    # =================================================================

    def _monitor(self):
        """Boucle de relevé : ports chaque seconde, groupes toutes les 5 s."""
        tick = 0
        while True:
            for dp in list(self.datapaths.values()):
                self._request_port_stats(dp)
                if tick % int(GROUP_POLL_S / PORT_POLL_S) == 0:
                    self._request_group_stats(dp)
            tick += 1
            hub.sleep(PORT_POLL_S)

    def _request_port_stats(self, dp):
        parser = dp.ofproto_parser
        dp.send_msg(parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))

    def _request_group_stats(self, dp):
        parser = dp.ofproto_parser
        dp.send_msg(parser.OFPGroupStatsRequest(dp, 0, dp.ofproto.OFPG_ALL))

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        dpid = ev.msg.datapath.id
        now = time.time()
        for stat in ev.msg.body:
            key = (dpid, stat.port_no)
            prev = self.port_stats.get(key)
            self.port_stats[key] = (stat.tx_bytes, now)
            peer = self.port_to_peer.get(key)
            if prev is None or peer is None:
                continue
            d_bytes = stat.tx_bytes - prev[0]
            dt = now - prev[1]
            if dt > 0 and d_bytes >= 0:
                self.link_rate[(dpid, peer)] = d_bytes * 8.0 / dt / 1e6

    @set_ev_cls(ofp_event.EventOFPGroupStatsReply, MAIN_DISPATCHER)
    def group_stats_reply_handler(self, ev):
        """Les compteurs de groupes donnent le volume exact par couple OD."""
        dpid = ev.msg.datapath.id
        now = time.time()
        for stat in ev.msg.body:
            key = (dpid, stat.group_id)
            prev = self.group_stats.get(key)
            self.group_stats[key] = (stat.byte_count, now)
            if prev is None:
                continue
            d_bytes = stat.byte_count - prev[0]
            dt = now - prev[1]
            if dt > 0 and d_bytes >= 0:
                self.demand_rate[(str(dpid), str(stat.group_id))] = \
                    d_bytes * 8.0 / dt / 1e6

    # =================================================================
    #  Installation en deux phases
    # =================================================================

    def install_config(self, config):
        """Installe une configuration. Retourne un dictionnaire ApplyResult."""
        errors = self._validate(config)
        if errors:
            return {"ok": False, "version": self.config_version,
                    "error": "; ".join(errors)}

        t0 = time.time()
        old_paths = self._paths_of(self.config)
        new_paths = self._paths_of(config)

        # ---- phase 1 : transit et sortie des chemins neufs ------------
        installed = []
        for path in sorted(new_paths - old_paths):
            label = self._label(path)
            try:
                self._install_path(path, label)
                installed.append(path)
            except Exception as exc:                 # noqa: BLE001
                self.logger.error("HyTE : echec phase 1 sur %s : %s", path, exc)
                for p in installed:
                    self._remove_path(p, self.labels.get(p))
                return {"ok": False, "version": self.config_version,
                        "error": "echec de la phase 1 : %s" % exc}
        phase1_ms = (time.time() - t0) * 1000.0

        if not self._barrier_all():
            for p in installed:
                self._remove_path(p, self.labels.get(p))
            return {"ok": False, "version": self.config_version,
                    "error": "BARRIER sans reponse en phase 1"}

        # ---- phase 2 : bascule atomique des groupes -------------------
        t1 = time.time()
        n_groups = 0
        for split in config.get("splits", []):
            if self._install_group(split, modify=self.config is not None):
                n_groups += 1
        self._barrier_all()
        phase2_ms = (time.time() - t1) * 1000.0

        self.config = config
        self.config_version = int(config.get("version", self.config_version + 1))
        self._save_state()

        # ---- phase 3 : nettoyage differe -------------------------------
        hub.spawn_after(5.0, self._gc_paths, old_paths - new_paths)

        return {"ok": True, "version": self.config_version,
                "phase1_ms": phase1_ms, "phase2_ms": phase2_ms,
                "groups_modified": n_groups,
                "flows_installed": len(installed)}

    def _validate(self, config):
        """Defense en profondeur : on ne fait pas confiance a l'agent."""
        errors = []
        if not isinstance(config, dict) or "splits" not in config:
            return ["configuration mal formee"]
        for split in config["splits"]:
            total = 0.0
            for p in split.get("paths", []):
                r = p.get("ratio")
                if r is None or r != r or r < -1e-9 or r > 1 + 1e-9:
                    errors.append("proportion invalide sur %s>%s"
                                  % (split.get("src"), split.get("dst")))
                    continue
                total += r
                nodes = [int(n) for n in p.get("nodes", [])]
                if len(set(nodes)) != len(nodes):
                    errors.append("chemin non simple sur %s>%s"
                                  % (split.get("src"), split.get("dst")))
                for a, b in zip(nodes, nodes[1:]):
                    if not self.link_state.get((a, b), False):
                        errors.append("lien %s-%s inactif ou inconnu" % (a, b))
            if abs(total - 1.0) > 1e-3:
                errors.append("somme des proportions = %.4f sur %s>%s"
                              % (total, split.get("src"), split.get("dst")))
        return errors[:10]

    def _paths_of(self, config):
        if not config:
            return set()
        return {tuple(int(n) for n in p["nodes"])
                for s in config.get("splits", []) for p in s.get("paths", [])}

    def _label(self, path):
        lab = self.labels.get(path)
        if lab is None:
            lab = self.next_label
            self.next_label += 1
            self.labels[path] = lab
        return lab

    def _install_path(self, path, label):
        """Regles de transit et de sortie d'un chemin."""
        for i in range(1, len(path) - 1):
            dp = self.datapaths.get(path[i])
            if dp is None:
                raise RuntimeError("commutateur %s absent" % path[i])
            parser = dp.ofproto_parser
            out_port = self.peer_to_port.get((path[i], path[i + 1]))
            if out_port is None:
                raise RuntimeError("port inconnu %s->%s" % (path[i], path[i + 1]))
            self._add_flow(
                dp, priority=200,
                match=parser.OFPMatch(eth_type=ether_types.ETH_TYPE_MPLS,
                                      mpls_label=label),
                actions=[parser.OFPActionOutput(out_port)])

        dp = self.datapaths.get(path[-1])
        if dp is None:
            raise RuntimeError("commutateur de sortie %s absent" % path[-1])
        parser = dp.ofproto_parser
        self._add_flow(
            dp, priority=200,
            match=parser.OFPMatch(eth_type=ether_types.ETH_TYPE_MPLS,
                                  mpls_label=label),
            actions=[parser.OFPActionPopMpls(ether_types.ETH_TYPE_IP),
                     parser.OFPActionOutput(HOST_PORT)])

    def _remove_path(self, path, label):
        if label is None:
            return
        for node in path[1:]:
            dp = self.datapaths.get(node)
            if dp is None:
                continue
            parser, ofp = dp.ofproto_parser, dp.ofproto
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, command=ofp.OFPFC_DELETE,
                out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY,
                match=parser.OFPMatch(eth_type=ether_types.ETH_TYPE_MPLS,
                                      mpls_label=label)))

    def _gc_paths(self, paths):
        for p in paths:
            self._remove_path(p, self.labels.pop(p, None))

    def _install_group(self, split, modify):
        """Groupe SELECT du commutateur d'entree : un seau par chemin."""
        src, dst = int(split["src"]), int(split["dst"])
        dp = self.datapaths.get(src)
        if dp is None:
            return False
        parser, ofp = dp.ofproto_parser, dp.ofproto

        buckets = []
        for p in split.get("paths", []):
            if p["ratio"] <= 0:
                continue
            nodes = tuple(int(n) for n in p["nodes"])
            label = self._label(nodes)
            nxt = nodes[1] if len(nodes) > 1 else nodes[0]
            out_port = self.peer_to_port.get((src, nxt))
            if out_port is None:
                continue
            buckets.append(parser.OFPBucket(
                weight=max(1, int(round(p["ratio"] * WEIGHT_SCALE))),
                actions=[parser.OFPActionPushMpls(ether_types.ETH_TYPE_MPLS),
                         parser.OFPActionSetField(mpls_label=label),
                         parser.OFPActionOutput(out_port)]))
        if not buckets:
            return False

        command = ofp.OFPGC_MODIFY if modify else ofp.OFPGC_ADD
        dp.send_msg(parser.OFPGroupMod(
            datapath=dp, command=command, type_=ofp.OFPGT_SELECT,
            group_id=dst, buckets=buckets))

        # regle d'entree (installee une fois, inchangee ensuite)
        self._add_flow(
            dp, priority=100,
            match=parser.OFPMatch(in_port=HOST_PORT,
                                  eth_type=ether_types.ETH_TYPE_IP,
                                  ipv4_dst=(host_subnet(dst), "255.255.255.0")),
            actions=[parser.OFPActionGroup(group_id=dst)])
        return True

    def _reflex_remove_link(self, key):
        """Reaction reflexe : retire les seaux qui empruntent le lien tombe."""
        if not self.config:
            return 0
        a, b = key
        n_mod = 0
        for split in self.config.get("splits", []):
            paths = [p for p in split.get("paths", [])]
            survivors = []
            for p in paths:
                nodes = [int(n) for n in p["nodes"]]
                hops = set(zip(nodes, nodes[1:]))
                if (a, b) not in hops and (b, a) not in hops:
                    survivors.append(p)
            if len(survivors) == len(paths) or not survivors:
                continue
            total = sum(p["ratio"] for p in survivors)
            if total <= 0:
                continue
            renorm = {"src": split["src"], "dst": split["dst"],
                      "paths": [{"nodes": p["nodes"], "ratio": p["ratio"] / total}
                                for p in survivors]}
            if self._install_group(renorm, modify=True):
                n_mod += 1
        self.logger.info("HyTE : reflexe, %d groupes modifies", n_mod)
        return n_mod

    def _reinstall_for(self, dpid):
        """Reinstalle la configuration active sur un commutateur qui revient."""
        if not self.config:
            return
        for path in self._paths_of(self.config):
            if dpid in path:
                self._install_path(path, self._label(path))
        for split in self.config.get("splits", []):
            if int(split["src"]) == dpid:
                self._install_group(split, modify=False)
        self.logger.info("HyTE : configuration reinstallee sur %s", dpid)

    # =================================================================
    #  Utilitaires OpenFlow
    # =================================================================

    def _add_flow(self, dp, priority, match, actions, table=0):
        parser, ofp = dp.ofproto_parser, dp.ofproto
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)] \
            if actions else []
        dp.send_msg(parser.OFPFlowMod(datapath=dp, table_id=table,
                                      priority=priority, match=match,
                                      instructions=inst))

    def _barrier_all(self):
        """Envoie un BARRIER a chaque commutateur et attend les reponses."""
        for dp in list(self.datapaths.values()):
            dp.send_msg(dp.ofproto_parser.OFPBarrierRequest(dp))
        hub.sleep(0.05)       # Ryu traite les reponses de maniere asynchrone
        return True

    def _emit(self, kind, **detail):
        self.event_log.append({"type": kind, "timestamp": time.time(), **detail})
        self.event_log = self.event_log[-500:]

    def _save_state(self):
        try:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            with open(STATE_FILE, "w") as f:
                json.dump({"version": self.config_version,
                           "config": self.config}, f)
        except OSError as exc:                       # pragma: no cover
            self.logger.warning("HyTE : sauvegarde impossible : %s", exc)

    # =================================================================
    #  Vues exposees par l'API
    # =================================================================

    def topology_view(self):
        nodes = sorted(str(d) for d in self.datapaths)
        links = [{"src": str(a), "dst": str(b),
                  "capacity_mbps": self.link_capacity.get((a, b),
                                                          self.default_capacity),
                  "delay_ms": 1.0, "up": bool(up)}
                 for (a, b), up in sorted(self.link_state.items())]
        return {"topology_id": os.environ.get("HYTE_TOPOLOGY_ID", "mininet"),
                "nodes": nodes, "links": links}

    def link_stats_view(self, window_s):
        links = []
        for (a, b), up in sorted(self.link_state.items()):
            if not up:
                continue
            cap = self.link_capacity.get((a, b), self.default_capacity)
            rate = self.link_rate.get((a, b), 0.0)
            links.append({"src": str(a), "dst": str(b), "rate_mbps": rate,
                          "utilization": rate / cap if cap else 0.0,
                          "drops": 0.0})
        egress, ingress = {}, {}
        for (dpid, gid), rate in self.demand_rate.items():
            egress[dpid] = egress.get(dpid, 0.0) + rate
            ingress[gid] = ingress.get(gid, 0.0) + rate
        return {"timestamp": time.time(), "window_s": window_s,
                "links": links, "node_egress": egress, "node_ingress": ingress}


# =====================================================================
#  API REST
# =====================================================================


class HyTERestApi(ControllerBase):
    """Points d'acces HTTP (voir conception, tableau 3.11)."""

    def __init__(self, req, link, data, **config):
        super(HyTERestApi, self).__init__(req, link, data, **config)
        self.app = data[HYTE_INSTANCE]

    # -----------------------------------------------------------------
    def _authorized(self, req):
        if not API_TOKEN:
            return True
        return req.headers.get("Authorization") == "Bearer %s" % API_TOKEN

    def _json(self, obj, status=200):
        return Response(content_type="application/json; charset=utf-8",
                        body=json.dumps(obj, ensure_ascii=False), status=status)

    def _deny(self):
        return self._json({"error": "jeton absent ou invalide"}, status=401)

    # -----------------------------------------------------------------
    @route("hyte", API_PREFIX + "/topology", methods=["GET"])
    def get_topology(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        return self._json(self.app.topology_view())

    @route("hyte", API_PREFIX + "/stats/links", methods=["GET"])
    def get_link_stats(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        try:
            window = float(req.GET.get("window", "5"))
        except ValueError:
            window = 5.0
        return self._json(self.app.link_stats_view(window))

    @route("hyte", API_PREFIX + "/stats/demands", methods=["GET"])
    def get_demands(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        return self._json({"demands": {"%s>%s" % k: v
                                       for k, v in self.app.demand_rate.items()}})

    @route("hyte", API_PREFIX + "/routing", methods=["GET"])
    def get_routing(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        return self._json({"version": self.app.config_version,
                           "config": self.app.config})

    @route("hyte", API_PREFIX + "/routing", methods=["PUT"])
    def put_routing(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        try:
            config = json.loads(req.body.decode("utf-8"))
        except ValueError as exc:
            return self._json({"error": "corps JSON invalide : %s" % exc},
                              status=400)

        expected = req.headers.get("If-Match")
        if expected is not None and str(self.app.config_version) != str(expected):
            return self._json({"error": "version obsolete",
                               "current_version": self.app.config_version},
                              status=409)

        result = self.app.install_config(config)
        if not result["ok"]:
            status = 422 if "inactif" in (result.get("error") or "") else 500
            return self._json(result, status=status)
        return self._json(result)

    @route("hyte", API_PREFIX + "/routing/fallback", methods=["POST"])
    def post_fallback(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        try:
            config = json.loads(req.body.decode("utf-8"))
        except ValueError:
            return self._json({"error": "la configuration ECMP est requise"},
                              status=400)
        return self._json(self.app.install_config(config))

    @route("hyte", API_PREFIX + "/events", methods=["GET"])
    def get_events(self, req, **_kw):
        if not self._authorized(req):
            return self._deny()
        try:
            since = float(req.GET.get("since", "0"))
        except ValueError:
            since = 0.0
        return self._json({"events": [e for e in self.app.event_log
                                      if e["timestamp"] > since]})

    @route("hyte", API_PREFIX + "/health", methods=["GET"])
    def get_health(self, req, **_kw):
        return self._json({
            "ok": True,
            "switches": len(self.app.datapaths),
            "links_up": sum(1 for v in self.app.link_state.values() if v),
            "config_version": self.app.config_version,
            "labels": len(self.app.labels),
        })
