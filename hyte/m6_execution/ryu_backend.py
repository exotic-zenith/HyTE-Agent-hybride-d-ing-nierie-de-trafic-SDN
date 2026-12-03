"""M6 - Client du controleur Ryu (cote agent).

Responsable : T7.

C'est l'implementation de `NetworkBackend` qui parle au vrai plan de controle,
par REST et par scrutation du flux d'evenements. Le reste de l'agent ne voit
aucune difference avec `SimBackend` : c'est tout l'interet de l'adaptateur.

La correspondance entre noms de noeuds et identifiants de datapath est faite
ici : le controleur ne connait que des dpid numeriques, l'agent raisonne sur
des noms de topologie.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from ..contracts import (ApplyResult, EventType, Link, LinkStats,
                         LinkStatsSnapshot, NetworkEvent, RoutingConfig,
                         Topology)
from .backend import NetworkBackend


class ControllerError(RuntimeError):
    """Erreur renvoyee par l'API du controleur."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status} : {message}")
        self.status = status
        self.message = message


class RyuBackend(NetworkBackend):
    """Backend reel : REST vers `hyte_controller`, plus scrutation d'evenements."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080/hyte/v1",
                 token: str = "", timeout_s: float = 3.0,
                 poll_interval_s: float = 0.5,
                 topology_id: str = "mininet") -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self.topology_id = topology_id
        self._subs: List[Callable[[NetworkEvent], None]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_event_ts = 0.0
        self._version = 0
        self.degraded = False

    # -----------------------------------------------------------------
    def _request(self, method: str, path: str,
                 body: Optional[dict] = None,
                 headers: Optional[Dict[str, str]] = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        h.update(headers or {})
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                self.degraded = False
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            payload = exc.read().decode(errors="replace")
            try:
                msg = json.loads(payload).get("error", payload)
            except ValueError:
                msg = payload
            raise ControllerError(exc.code, msg) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            self.degraded = True
            raise ControllerError(503, f"controleur injoignable : {exc}") from exc

    # -----------------------------------------------------------------
    def get_topology(self) -> Topology:
        d = self._request("GET", "/topology")
        links = tuple(Link(src=l["src"], dst=l["dst"],
                           capacity_mbps=float(l["capacity_mbps"]),
                           delay_ms=float(l.get("delay_ms", 1.0)),
                           up=bool(l.get("up", True)))
                      for l in d.get("links", []))
        return Topology(topology_id=d.get("topology_id", self.topology_id),
                        nodes=tuple(d.get("nodes", [])), links=links,
                        source="ryu")

    def get_link_stats(self, window_s: float) -> LinkStatsSnapshot:
        d = self._request("GET", f"/stats/links?window={window_s}")
        links = tuple(LinkStats(src=s["src"], dst=s["dst"],
                                rate_mbps=float(s.get("rate_mbps", 0.0)),
                                utilization=float(s.get("utilization", 0.0)),
                                drops=float(s.get("drops", 0.0)))
                      for s in d.get("links", []))
        return LinkStatsSnapshot(
            timestamp=float(d.get("timestamp", time.time())),
            window_s=float(d.get("window_s", window_s)), links=links,
            node_egress=d.get("node_egress"), node_ingress=d.get("node_ingress"))

    def apply(self, config: RoutingConfig) -> ApplyResult:
        """Installe une configuration, avec controle de version optimiste."""
        try:
            d = self._request("PUT", "/routing", body=config.to_dict(),
                              headers={"If-Match": str(self._version)})
        except ControllerError as exc:
            if exc.status == 409:
                # quelqu'un d'autre a ecrit : on relit et on laisse le cycle
                # suivant recalculer, plutot que d'ecraser aveuglement
                try:
                    cur = self._request("GET", "/routing")
                    self._version = int(cur.get("version", self._version))
                except ControllerError:
                    pass
            return ApplyResult(ok=False, version=self._version,
                               error=exc.message)
        self._version = int(d.get("version", self._version + 1))
        return ApplyResult(ok=bool(d.get("ok", True)), version=self._version,
                           phase1_ms=float(d.get("phase1_ms", 0.0)),
                           phase2_ms=float(d.get("phase2_ms", 0.0)),
                           groups_modified=int(d.get("groups_modified", 0)),
                           flows_installed=int(d.get("flows_installed", 0)),
                           error=d.get("error"))

    def install_fallback(self, config: RoutingConfig) -> ApplyResult:
        """Repli immediat, sans controle de version : c'est une urgence."""
        try:
            d = self._request("POST", "/routing/fallback", body=config.to_dict())
        except ControllerError as exc:
            return ApplyResult(ok=False, version=self._version, error=exc.message)
        self._version = int(d.get("version", self._version))
        return ApplyResult(ok=bool(d.get("ok", True)), version=self._version)

    # -----------------------------------------------------------------
    def subscribe(self, callback: Callable[[NetworkEvent], None]) -> None:
        self._subs.append(callback)
        if self._thread is None:
            self._thread = threading.Thread(target=self._poll_events,
                                            daemon=True, name="hyte-events")
            self._thread.start()

    def _poll_events(self) -> None:
        """Scrute le flux d'evenements du controleur.

        Une scrutation courte plutot qu'un WebSocket : une dependance de moins,
        et la latence ajoutee (au plus `poll_interval_s`) reste tres inferieure
        a la periode de controle.
        """
        backoff = self.poll_interval_s
        while not self._stop.is_set():
            try:
                d = self._request("GET", f"/events?since={self._last_event_ts}")
                for e in d.get("events", []):
                    self._last_event_ts = max(self._last_event_ts,
                                              float(e.get("timestamp", 0.0)))
                    self._dispatch(e)
                backoff = self.poll_interval_s
            except ControllerError:
                backoff = min(backoff * 2.0, 30.0)   # attente exponentielle
            self._stop.wait(backoff)

    def _dispatch(self, e: dict) -> None:
        try:
            kind = EventType(e.get("type"))
        except ValueError:
            return
        link = e.get("link")
        event = NetworkEvent(type=kind,
                             timestamp=float(e.get("timestamp", time.time())),
                             link=tuple(link) if link else None,
                             detail={k: v for k, v in e.items()
                                     if k not in ("type", "timestamp", "link")})
        for cb in list(self._subs):
            try:
                cb(event)
            except Exception:                     # pragma: no cover
                pass

    # -----------------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health")

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
