"""M7 - Journal des changements lisible par l'operateur (optionnel).

Responsable : T4.

La fiche est explicite : le modele de langage n'est utilise que s'il apporte
une valeur mesurable, il reste local, ses sorties sont verifiees par des
controles deterministes, et il **n'est jamais dans la boucle rapide**.

Trois garde-fous ici :

1. le texte est produit **apres** la decision, dans une file asynchrone : si
   le modele est lent ou absent, la boucle de controle n'attend pas ;
2. tout nombre et tout nom de lien cite est extrait du texte par expression
   reguliere, puis compare aux faits structures. Un seul chiffre faux et le
   texte est rejete ;
3. en cas de rejet, de depassement de delai ou d'absence de modele, un
   **gabarit deterministe** prend le relais. L'operateur a toujours un texte.

La valeur du modele se mesure par le taux de textes publies sans rejet, a
comparer au gabarit seul (ablation du module).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..contracts import Action, ChangelogEntry, DecisionRecord

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"
TIMEOUT_S = 10.0

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_LINK = re.compile(r"\b([A-Za-z]\w*)-(\w+)\b")


@dataclass
class Facts:
    """Faits structures extraits d'une decision : la seule source de verite."""

    cycle: int
    action: str
    mlu_before: Optional[float]
    mlu_after: Optional[float]
    churn_pct: float
    rerouted: int
    top_links: Tuple[Tuple[str, float], ...]
    reasons: Tuple[str, ...]

    @staticmethod
    def from_record(r: DecisionRecord) -> "Facts":
        return Facts(
            cycle=r.cycle, action=r.action.value,
            mlu_before=r.mlu_before, mlu_after=r.mlu_after,
            churn_pct=100.0 * r.churn, rerouted=r.rerouted_pairs,
            top_links=r.top_links, reasons=r.reasons)

    def allowed_numbers(self) -> List[float]:
        """Nombres que le texte a le droit de citer."""
        vals: List[float] = [float(self.cycle), float(self.rerouted)]
        for v in (self.mlu_before, self.mlu_after):
            if v is not None:
                vals += [round(v, 2), round(v, 3), round(100 * v)]
        vals += [round(self.churn_pct), round(self.churn_pct, 1)]
        if self.mlu_before and self.mlu_after:
            delta = 100.0 * (self.mlu_before - self.mlu_after) / self.mlu_before
            vals += [round(abs(delta)), round(abs(delta), 1)]
        for _name, u in self.top_links:
            vals += [round(100 * u), round(u, 2), round(u, 3)]
        return vals

    def allowed_links(self) -> List[str]:
        return [name for name, _u in self.top_links]


# =====================================================================
#  Gabarit deterministe
# =====================================================================


REASON_FR = {
    "A0": "gain suffisant", "E1": "urgence", "G1": "gain insuffisant",
    "S1": "temps de sejour", "S2": "trop de reconfigurations recentes",
    "S3": "trop de trafic deplace", "V1": "proposition rejetee",
    "D1": "echeance depassee", "D2": "echeances repetees",
    "P1": "estimation peu fiable", "P2": "estimation peu fiable, repetee",
    "O1": "configuration gelee par l'operateur",
    "O2": "repli force par l'operateur",
    "M1": "degradation apres application", "M2": "retours arriere repetes",
}


def template_text(f: Facts) -> str:
    """Texte de repli, toujours exact par construction."""
    parts = [f"Cycle {f.cycle} : {f.action}"]
    if f.mlu_before is not None and f.mlu_after is not None:
        delta = (f.mlu_before - f.mlu_after) / f.mlu_before * 100.0 if f.mlu_before else 0.0
        sens = "baisse" if delta >= 0 else "hausse"
        parts.append(f"MLU {f.mlu_before:.2f} vers {f.mlu_after:.2f} "
                     f"({sens} de {abs(delta):.0f} %)")
    if f.action == Action.APPLY.value:
        parts.append(f"{f.rerouted} couples reroutes, "
                     f"{f.churn_pct:.0f} % du trafic deplace")
    if f.top_links:
        name, u = f.top_links[0]
        parts.append(f"lien le plus charge : {name} ({100 * u:.0f} %)")
    why = ", ".join(REASON_FR.get(c, c) for c in f.reasons)
    if why:
        parts.append(f"motif : {why}")
    return ". ".join(parts) + "."


# =====================================================================
#  Verification du texte produit par le modele
# =====================================================================


def _matches(value: float, fact: float) -> bool:
    """Un nombre cite correspond-il a un fait ?

    La tolerance depend de l'echelle. Un pourcentage arrondi (25 pour 25,4)
    doit passer, mais une MLU de 0,42 ne doit surtout pas passer pour 0,80 :
    une tolerance absolue unique accepterait les deux. En dessous de 1, on
    exige donc une correspondance a 0,005 pres ; au-dessus, l'arrondi a
    l'unite est tolere.
    """
    return abs(value - fact) <= (0.005 if abs(fact) < 1.0 else 0.51)


def verify_text(text: str, f: Facts) -> Tuple[bool, Optional[str]]:
    """Controle deterministe : chaque nombre et chaque lien doit etre un fait."""
    if not text.strip():
        return False, "texte vide"
    if len(text) > 600:
        return False, "texte trop long"

    allowed = f.allowed_numbers()
    for m in _NUMBER.finditer(text):
        try:
            v = float(m.group(0).replace(",", "."))
        except ValueError:
            continue
        if not any(_matches(v, a) for a in allowed):
            return False, f"nombre non justifie : {m.group(0)}"

    known = set(f.allowed_links())
    for m in _LINK.finditer(text):
        token = m.group(0)
        if "-" in token and any(ch.isdigit() for ch in token):
            if token not in known:
                return False, f"lien inconnu : {token}"
    return True, None


# =====================================================================
#  Generateur
# =====================================================================


PROMPT = """Tu es l'assistant d'un operateur reseau. Resume en deux phrases
maximum, en francais, la decision suivante d'un agent d'ingenierie de trafic.
N'utilise QUE les nombres et les noms de liens fournis. N'invente rien.

Faits :
{facts}

Resume :"""


class ChangelogWriter:
    """Produit le journal des changements, avec repli sur gabarit."""

    def __init__(self, use_llm: bool = False, model: str = DEFAULT_MODEL,
                 url: str = OLLAMA_URL, timeout_s: float = TIMEOUT_S) -> None:
        self.use_llm = use_llm
        self.model = model
        self.url = url
        self.timeout_s = timeout_s
        self.n_llm_ok = 0
        self.n_llm_rejected = 0
        self.n_template = 0

    # -----------------------------------------------------------------
    def write(self, record: DecisionRecord) -> ChangelogEntry:
        f = Facts.from_record(record)
        if self.use_llm:
            text = self._ask_llm(f)
            if text is not None:
                ok, why = verify_text(text, f)
                if ok:
                    self.n_llm_ok += 1
                    return ChangelogEntry(record.cycle, text.strip(), "llm", True)
                self.n_llm_rejected += 1
                self.n_template += 1
                return ChangelogEntry(record.cycle, template_text(f),
                                      "template", True, rejected_reason=why)
        self.n_template += 1
        return ChangelogEntry(record.cycle, template_text(f), "template", True)

    # -----------------------------------------------------------------
    def _ask_llm(self, f: Facts) -> Optional[str]:
        """Appelle le modele local. Retourne None en cas d'echec ou de delai."""
        facts_txt = json.dumps({
            "cycle": f.cycle, "action": f.action,
            "mlu_avant": None if f.mlu_before is None else round(f.mlu_before, 2),
            "mlu_apres": None if f.mlu_after is None else round(f.mlu_after, 2),
            "couples_reroutes": f.rerouted,
            "trafic_deplace_pct": round(f.churn_pct),
            "liens_les_plus_charges": [[n, round(100 * u)] for n, u in f.top_links],
            "motifs": [REASON_FR.get(c, c) for c in f.reasons],
        }, ensure_ascii=False, indent=2)

        payload = json.dumps({
            "model": self.model,
            "prompt": PROMPT.format(facts=facts_txt),
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 160},
        }).encode()

        req = urllib.request.Request(
            self.url, data=payload,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode())
            return data.get("response", "")
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            return None            # modele absent ou trop lent : gabarit

    # -----------------------------------------------------------------
    def stats(self) -> Dict[str, int]:
        total = self.n_llm_ok + self.n_llm_rejected
        return {
            "llm_acceptes": self.n_llm_ok,
            "llm_rejetes": self.n_llm_rejected,
            "gabarit": self.n_template,
            "taux_acceptation_pct": round(100 * self.n_llm_ok / total) if total else 0,
        }
