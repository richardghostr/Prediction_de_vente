"""Journal des décisions de réapprovisionnement (M05-L10-E, STK-11).

Contrat : docs/module_05/CONTRAT_SUIVI_DECISIONS.md.

Ce que le journal distingue (jamais confondus) :
- le CALCUL d'un jeu de recommandations (événement `calcul`) et sa PUBLICATION comme jeu courant (`publication`) ;
- la DÉCISION proposée, figée une seule fois par jeu publié (instantané immuable `decisions/<set_id>.json`, une
  ligne par série) : un rafraîchissement qui reproduit le même jeu ne crée aucune décision de plus ;
- la CONSULTATION d'une fiche (`consultation`, une par utilisateur, décision et jour) ;
- le RETOUR de l'utilisateur (`retour` : suivie, modifiée, refusée, reportée, commande externe) — « suivie » n'est
  jamais une commande passée ; Horizon ne transmet rien ; une correction est un NOUVEAU retour (`corrects`), jamais
  une réécriture ;
- la COMMANDE DÉCLARÉE et la RÉCEPTION, qui restent des données d'inventaire (`purchase_order_line`, `receipt`),
  rattachées à une décision seulement par un `rapprochement` explicite (identifiants de commande et de ligne).

Stockage, par espace (l'espace appartient à une organisation ; chaque enregistrement porte `organization_id`) :
`<espace>/inventory/journal/decisions/<set_id>.json` (écrit une fois, contenu déterministe) et
`<espace>/inventory/journal/events/<AAAA-MM>.jsonl` (ajout seul, sous verrou, chaque ligne porte l'empreinte de la
précédente : une altération ou une suppression est détectée). Une ligne illisible (écriture interrompue, disque plein)
est comptée, jamais interprétée ; l'ajout suivant repart sur une ligne neuve. Archivage : `archive()`, simulation par
défaut, zip mensuels vérifiés (manifeste SHA-256) avant tout retrait ; aucune purge.

Aucun apprentissage, aucun réentraînement, aucun changement de politique ni de seuil n'est déclenché d'ici.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

SCHEMA = 1
DIR = "inventory/journal"
LOCK = ".journal.lock"
EVENT_TYPES = ("calcul", "publication", "consultation", "retour", "rapprochement", "rapprochement_annule")
STATUSES = ("suivie", "modifiee", "refusee", "reportee", "commande_externe")
STATUS_TEXT = {"suivie": "Suivie (quantité proposée retenue)", "modifiee": "Modifiée", "refusee": "Refusée",
               "reportee": "Reportée", "commande_externe": "Commande passée hors proposition",
               "sans_reponse": "Sans réponse"}
MOTIFS = ("tresorerie", "place", "fournisseur", "promotion", "produit_retire", "decision_commerciale", "autre")
MOTIF_TEXT = {"tresorerie": "Trésorerie", "place": "Place en réserve", "fournisseur": "Fournisseur",
              "promotion": "Promotion", "produit_retire": "Produit retiré", "decision_commerciale":
              "Décision commerciale", "autre": "Autre"}
NOTE_SUIVIE = ("« Suivie » signifie que vous retenez la quantité proposée : ce n'est pas une commande passée. "
               "Horizon ne transmet rien au fournisseur ; déclarez la commande réelle pour la rapprocher.")
_SET = re.compile(r"^rec-\d{8}-[0-9a-f]{12}$")
_MONTH = re.compile(r"^\d{4}-\d{2}\.jsonl$")
_ARCH = re.compile(r"^\d{4}-\d{2}(-\d+)?\.zip$")
_MEMBER = re.compile(r"^(events/\d{4}-\d{2}\.jsonl|decisions/rec-\d{8}-[0-9a-f]{12}\.json)$")


class JournalError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status


class JournalBusy(JournalError):
    def __init__(self):
        super().__init__("journal_occupe", "Un autre archivage du journal est en cours : réessayez plus tard.", 409)


# ------------------------------------------------------------------------------------------------ outils
def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def root(workspace: Path) -> Path:
    return Path(workspace) / DIR


def decision_id(set_id: str, series_key: str) -> str:
    return _sha(f"{set_id}|{series_key}".encode("utf-8"))[:20]


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _lock(workspace: Path, blocking: bool = True):
    from src.workspace.jobs import _process_lock
    return _process_lock(root(workspace) / LOCK, blocking=blocking)


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ------------------------------------------------------------------------------------------------ décisions
def _decision(doc: Mapping[str, Any], r: Mapping[str, Any]) -> Dict[str, Any]:
    """Ce qui a été proposé, tel quel (aucun recalcul a posteriori)."""
    q = r.get("quantities") or {}
    prot = r.get("protection") or {}
    days = r.get("projection_days") or []
    horizon = max(prot.get("durations") or [0]) or None
    fc = [_num(d.get("consumption")) for d in days[:horizon]] if horizon else []
    return {
        "decision_id": decision_id(doc["set_id"], r["series_key"]), "set_id": doc["set_id"],
        "organization_id": doc.get("organization_id"), "series_key": r["series_key"],
        "store_id": r.get("store_id"), "product_id": r.get("product_id"), "supplier_id": r.get("supplier_id"),
        "unit": r.get("unit"), "decision_date": doc.get("decision_date"), "computed_at": doc.get("computed_at"),
        "level": r.get("level"), "situation": r.get("situation"), "executable": bool(r.get("executable")),
        "executable_quantity": r.get("executable_quantity"),
        "quantities": {k: q.get(k) for k in ("theoretical_need", "proposal", "step", "admissible_down",
                                             "admissible_up", "minimum", "maximum")},
        "stock": {k: (r.get("projection") or {}).get(k)
                  for k in ("base_measure", "base_date", "sellable_at_t", "on_order_known", "inventory_position",
                            "first_risk_date")},
        "forecast_protection": (round(sum(fc), 6) if fc and all(v is not None for v in fc) else None),
        "forecast_days": len(fc), "lead_days": prot.get("lead_days"), "expected_arrival": r.get("expected_arrival"),
        "policy": r.get("policy"), "service_level": doc.get("service_level"), "target": (r.get("chain") or {}).get(
            "target"), "constraints": r.get("constraints"),
        "reasons": [x.get("code") for x in r.get("reasons") or []],
        "hypotheses": [x.get("code") for x in r.get("reasons") or [] if x.get("level") == "B"],
        "warnings": sorted(str(w.get("code") if isinstance(w, dict) else w) for w in r.get("warnings") or []),
        "qualification": (r.get("chain") or {}).get("qualification"),
        "profile": (r.get("chain") or {}).get("profile_classes") or {},
        "promotions": [p.get("promotion_id") for p in ((r.get("promotions") or {}).get("declared") or [])],
        "versions": {k: doc.get(k) for k in ("schema", "engine_version", "dataset_version_id", "run_id",
                                             "active_model", "inventory_version", "settings_revision",
                                             "promotion_version", "fingerprint")},
        "digest": r.get("digest"),
    }


def snapshot(workspace: Path, doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Fige les décisions d'un jeu publié, une seule fois (contenu déterministe : même jeu = mêmes octets)."""
    sid = doc["set_id"]
    if not _SET.match(sid):
        raise JournalError("identifiant_invalide", "Identifiant de jeu invalide.", 404)
    path = root(workspace) / "decisions" / f"{sid}.json"
    if path.exists() or f"decisions/{sid}.json" in _archived(workspace)[0]:
        return {"set_id": sid, "written": False}
    body = {"schema": SCHEMA, "set_id": sid, "organization_id": doc.get("organization_id"),
            "decision_date": doc.get("decision_date"), "computed_at": doc.get("computed_at"),
            "decisions": [_decision(doc, r) for r in doc.get("recommendations") or []]}
    _atomic(path, json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8"))
    return {"set_id": sid, "written": True, "decisions": len(body["decisions"])}


def _load_set(workspace: Path, sid: str) -> Optional[Dict[str, Any]]:
    p = root(workspace) / "decisions" / f"{sid}.json"
    try:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        idx, _ = _archived(workspace)
        name = f"decisions/{sid}.json"
        if name in idx:
            return json.loads(_member(idx[name][0], name, idx[name][1][name]).decode("utf-8"))
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return None


def decisions(workspace: Path, organization_id: str) -> Tuple[List[Dict[str, Any]], int]:
    """Toutes les décisions figées de l'organisation (libres et archivées) et le nombre de jeux illisibles."""
    out, bad, seen = [], 0, set()
    d = root(workspace) / "decisions"
    names = sorted(p.name for p in d.glob("rec-*.json")) if d.exists() else []
    idx, bad_arch = _archived(workspace)
    bad += bad_arch
    names += sorted(n.split("/", 1)[1] for n in idx if n.startswith("decisions/"))
    for name in names:
        sid = name[:-5]
        if sid in seen:
            continue
        seen.add(sid)
        body = _load_set(workspace, sid)
        if not isinstance(body, dict) or body.get("schema") != SCHEMA or body.get("set_id") != sid:
            bad += 1
            continue
        if body.get("organization_id") != organization_id:
            continue
        out.extend(body.get("decisions") or [])
    out.sort(key=lambda d: (d.get("decision_date") or "", d.get("set_id") or "", d.get("series_key") or ""))
    return out, bad


# ------------------------------------------------------------------------------------------------ événements
def _month_file(workspace: Path, at: str) -> Path:
    return root(workspace) / "events" / f"{at[:7]}.jsonl"


def _read_lines(data: bytes) -> Tuple[List[Dict[str, Any]], int, int, Optional[str]]:
    """(événements lisibles, lignes illisibles, ruptures de chaîne, empreinte de la dernière ligne lisible)."""
    events, bad, broken, prev = [], 0, 0, None
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        try:
            e = json.loads(raw.decode("utf-8"))
            ok = isinstance(e, dict) and e.get("schema") == SCHEMA and e.get("type") in EVENT_TYPES \
                and isinstance(e.get("event_id"), str)
        except (UnicodeDecodeError, ValueError):
            ok = False
        if not ok:
            bad += 1
            continue
        if e.get("prev") != prev:
            broken += 1
        prev = _sha(raw)
        events.append(e)
    return events, bad, broken, prev


def events(workspace: Path, organization_id: Optional[str] = None) -> Dict[str, Any]:
    """Événements lisibles (libres et archivés), comptes d'illisibles et de ruptures de chaîne."""
    allv, bad, broken = {}, 0, 0
    d = root(workspace) / "events"
    sources: List[Tuple[str, bytes]] = []
    idx, bad_arch = _archived(workspace)
    bad += bad_arch
    for name, (zp, files) in sorted(idx.items()):
        if name.startswith("events/"):
            try:
                sources.append((name, _member(zp, name, files[name])))
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                bad += 1
    if d.exists():
        for p in sorted(d.glob("*.jsonl")):
            if _MONTH.match(p.name) and f"events/{p.name}" not in idx:
                try:
                    sources.append((f"events/{p.name}", p.read_bytes()))
                except OSError:
                    bad += 1
    for _, data in sources:
        ev, b, br, _ = _read_lines(data)
        bad += b
        broken += br
        for e in ev:
            allv.setdefault(e["event_id"], e)
    ev = sorted(allv.values(), key=lambda e: (e.get("at") or "", e.get("seq") or 0))
    if organization_id is not None:
        ev = [e for e in ev if e.get("organization_id") == organization_id]
    return {"events": ev, "illisibles": bad, "chaine_rompue": broken}


def append(workspace: Path, event: Dict[str, Any], *, dedupe: Optional[Mapping[str, Any]] = None,
           check=None) -> Dict[str, Any]:
    """Ajoute un événement (sous verrou). `dedupe` : champs qui, s'ils correspondent à un événement existant, le
    rendent inutile (idempotence : double clic, rafraîchissement) — l'existant est renvoyé, rien n'est écrit.
    `check(événements)` : contrôle fait SOUS LE MÊME VERROU (lève une JournalError, ou renvoie un événement existant
    à rendre tel quel) : aucune course entre la vérification et l'écriture."""
    if event.get("type") not in EVENT_TYPES:
        raise JournalError("evenement_inconnu", "Type d'événement inconnu.")
    with _lock(workspace) as _:
        if dedupe or check:
            ev_all = events(workspace, event.get("organization_id"))["events"]
            for e in ev_all if dedupe else []:
                if all(e.get(k) == v for k, v in dedupe.items()):
                    return {**e, "written": False}
            same = check(ev_all) if check else None
            if same is not None:
                return {**same, "written": False}
        at = event.get("at") or _now()
        path = _month_file(workspace, at)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes() if path.exists() else b""
        ev, _, _, prev = _read_lines(data)
        e = {"schema": SCHEMA, **event, "at": at, "seq": len(ev) + 1, "prev": prev,
             "event_id": event.get("event_id") or _sha(f"{at}|{os.getpid()}|{os.urandom(8).hex()}".encode())[:20]}
        line = json.dumps(e, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
        with path.open("ab") as fh:
            if data and not data.endswith(b"\n"):
                fh.write(b"\n")                       # ligne interrompue : comptée illisible, jamais prolongée
            fh.write(line + b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        return {**e, "written": True}


# ------------------------------------------------------------------------------------------------ cycle de vie
def on_compute(workspace: Path, doc: Mapping[str, Any], *, actor: str, previous_set: Optional[str]) -> Dict[str, Any]:
    """Après un calcul : instantané des décisions (une fois par jeu), événement `calcul`, et `publication` si le jeu
    courant a changé."""
    snap = snapshot(workspace, doc)
    org = doc.get("organization_id")
    base = {"organization_id": org, "actor": actor, "set_id": doc["set_id"]}
    data = {"decision_date": doc.get("decision_date"), "computed_at": doc.get("computed_at"),
            "new_set": bool(snap["written"])}
    append(workspace, {**base, "type": "calcul", "data": data})
    if previous_set != doc["set_id"]:
        append(workspace, {**base, "type": "publication", "data": {"previous_set": previous_set}})
    return snap


def consulted(workspace: Path, *, organization_id: str, actor: str, set_id: str, series_key: str) -> None:
    did = decision_id(set_id, series_key)
    day = _now()[:10]
    append(workspace, {"type": "consultation", "organization_id": organization_id, "actor": actor,
                       "set_id": set_id, "decision_id": did, "series_key": series_key, "day": day},
           dedupe={"type": "consultation", "actor": actor, "decision_id": did, "day": day})


def _find_decision(workspace: Path, organization_id: str, did: str) -> Dict[str, Any]:
    for d in decisions(workspace, organization_id)[0]:
        if d["decision_id"] == did:
            return d
    raise JournalError("decision_inconnue", "Décision introuvable dans le journal.", 404)


def feedback(workspace: Path, *, organization_id: str, actor: str, decision: str, status: str,
             quantity: Optional[float] = None, motif: Optional[str] = None, comment: Optional[str] = None,
             corrects: Optional[str] = None, request_id: Optional[str] = None,
             freshness: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Retour de l'utilisateur sur une décision. Aucune commande n'est passée ni transmise."""
    d = _find_decision(workspace, organization_id, decision)
    if status not in STATUSES:
        raise JournalError("statut_inconnu", "Statut inconnu : suivie, modifiee, refusee, reportee ou "
                                             "commande_externe.")
    if motif is not None and motif not in MOTIFS:
        raise JournalError("motif_inconnu", "Motif inconnu.")
    q = _num(quantity) if quantity is not None else None
    if quantity is not None and (q is None or q < 0):
        raise JournalError("quantite_invalide", "Quantité invalide (nombre positif ou nul attendu).")
    if status == "modifiee" and q is None:
        raise JournalError("quantite_requise", "Indiquez la quantité retenue pour une décision modifiée.")
    if status in ("refusee", "reportee") and q is not None:
        raise JournalError("quantite_sans_objet", "Une décision refusée ou reportée ne porte pas de quantité.")
    proposed = (d.get("quantities") or {}).get("proposal")
    if status == "suivie":
        if proposed is None:
            raise JournalError("aucune_proposition", "Aucune quantité n'a été proposée : choisissez « modifiée », "
                                                     "« refusée », « reportée » ou « commande externe ».", 409)
        if q is not None and q != proposed:
            raise JournalError("quantite_differente",
                               "La quantité diffère de la proposition : choisissez « modifiée ».")
        q = proposed

    def check(ev):
        if request_id:
            same = next((e for e in ev if e.get("request_id") == request_id and e["type"] == "retour"), None)
            if same is not None:
                return same
        mine = [e for e in ev if e["type"] == "retour" and e.get("decision_id") == decision]
        if corrects is not None:
            if not any(e["event_id"] == corrects for e in mine):
                raise JournalError("retour_inconnu", "Le retour à corriger n'existe pas pour cette décision.", 404)
            if any(e.get("corrects") == corrects for e in mine):
                raise JournalError("retour_deja_corrige", "Ce retour a déjà été corrigé : corrigez le plus récent.",
                                   409)
        elif mine:
            raise JournalError("retour_existant", "Un retour existe déjà : enregistrez une correction (il sera "
                                                  "conservé).", 409)
        return None
    return append(workspace, {
        "type": "retour", "organization_id": organization_id, "actor": actor, "set_id": d["set_id"],
        "decision_id": decision, "series_key": d["series_key"], "status": status, "quantity": q,
        "proposed": proposed, "unit": d.get("unit"), "motif": motif, "comment": (comment or None),
        "corrects": corrects, "request_id": request_id,
        "freshness": {k: (freshness or {}).get(k) for k in ("status", "actionable")} if freshness else None},
        check=check)


def effective_feedback(ev: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Retour en vigueur par décision : le dernier de la chaîne de corrections (les précédents restent publiés)."""
    by: Dict[str, List[Mapping[str, Any]]] = {}
    for e in ev:
        if e.get("type") == "retour":
            by.setdefault(e["decision_id"], []).append(e)
    out = {}
    for did, lst in by.items():
        corrected = {e.get("corrects") for e in lst if e.get("corrects")}
        live = [e for e in lst if e["event_id"] not in corrected]
        out[did] = dict(sorted(live, key=lambda e: (e["at"], e["seq"]))[-1], history=len(lst))
    return out


# ------------------------------------------------------------------------------------------------ rapprochement
def _order_lines(frames: Mapping[str, Any], t) -> Any:
    from src.inventory import temporal as T
    lines = frames.get("purchase_order_line")
    if lines is None or lines.empty:
        return None
    return T.order_lines_as_of(lines, frames.get("receipt"), t)


def active_links(ev: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """{(commande, ligne) : rapprochement en vigueur} ; une annulation retire le lien, l'historique reste."""
    links: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for e in sorted(ev, key=lambda e: (e.get("at") or "", e.get("seq") or 0)):
        k = (str(e.get("order_id")), str(e.get("line_id")))
        if e.get("type") == "rapprochement":
            links[k] = dict(e)
        elif e.get("type") == "rapprochement_annule" and k in links and \
                links[k]["event_id"] == e.get("cancels"):
            del links[k]
    return links


def link(workspace: Path, frames: Mapping[str, Any], *, organization_id: str, actor: str, decision: str,
         order_id: str, line_id: str, now=None) -> Dict[str, Any]:
    """Rapprochement EXPLICITE d'une ligne de commande déclarée avec une décision (jamais forcé, jamais deviné)."""
    import pandas as pd
    d = _find_decision(workspace, organization_id, decision)
    st = _order_lines(frames, pd.Timestamp(now or dt.date.today()) + pd.Timedelta(days=1))
    if st is None:
        raise JournalError("commande_inconnue", "Aucune commande déclarée dans cet espace.", 404)
    m = st[(st["organization_id"] == organization_id) & (st["order_id"].astype(str) == str(order_id)) &
           (st["line_id"].astype(str) == str(line_id))]
    if m.empty:
        raise JournalError("commande_inconnue", "Ligne de commande introuvable (identifiants exacts requis).", 404)
    row = m.iloc[0]
    if str(row["store_id"]) != str(d["store_id"]) or str(row["product_id"]) != str(d["product_id"]):
        raise JournalError("commande_autre_article", "Cette ligne concerne un autre magasin ou un autre produit.", 409)
    if pd.Timestamp(row["order_date"]).normalize() < pd.Timestamp(d["decision_date"]) - pd.Timedelta(days=1):
        raise JournalError("commande_anterieure", "Commande passée avant la décision : elle ne peut pas en découler.",
                           409)

    def check(ev):
        cur = active_links(ev).get((str(order_id), str(line_id)))
        if cur is None:
            return None
        if cur["decision_id"] == decision:
            return cur
        raise JournalError("commande_deja_attribuee", "Cette ligne de commande est déjà rapprochée d'une autre "
                                                      "décision : annulez d'abord ce rapprochement.", 409)
    return append(workspace, {"type": "rapprochement", "organization_id": organization_id, "actor": actor,
                              "set_id": d["set_id"], "decision_id": decision, "series_key": d["series_key"],
                              "order_id": str(order_id), "line_id": str(line_id)}, check=check)


def unlink(workspace: Path, *, organization_id: str, actor: str, event_id: str) -> Dict[str, Any]:
    cur = next((e for e in active_links(events(workspace, organization_id)["events"]).values()
                if e["event_id"] == event_id), None)
    if cur is None:
        raise JournalError("rapprochement_inconnu", "Rapprochement introuvable ou déjà annulé.", 404)

    def check(ev):
        if not any(e["event_id"] == event_id for e in active_links(ev).values()):
            raise JournalError("rapprochement_inconnu", "Rapprochement introuvable ou déjà annulé.", 404)
        return None
    return append(workspace, {"type": "rapprochement_annule", "organization_id": organization_id, "actor": actor,
                              "decision_id": cur["decision_id"], "series_key": cur["series_key"],
                              "order_id": cur["order_id"], "line_id": cur["line_id"], "cancels": event_id},
                  check=check)


def reconcile(decs: List[Mapping[str, Any]], ev: List[Mapping[str, Any]], frames: Mapping[str, Any],
              today) -> Dict[str, Dict[str, Any]]:
    """État de rapprochement par décision, lu sur les données CONNUES aujourd'hui (une correction antidatée change
    cette lecture, jamais la décision figée). Candidats proposés seulement s'ils sont uniques ; sinon « ambigu »."""
    import pandas as pd
    t = pd.Timestamp(today) + pd.Timedelta(days=1)
    st = _order_lines(frames, t)
    links = active_links(ev)
    by_dec: Dict[str, List[Tuple[str, str]]] = {}
    for k, e in links.items():
        by_dec.setdefault(e["decision_id"], []).append(k)
    taken = set(links)
    # fenêtre d'une décision : de sa date à la décision suivante de la même série (exclue), au plus 14 jours
    nxt: Dict[str, Any] = {}
    by_series: Dict[str, List[Mapping[str, Any]]] = {}
    for d in decs:
        by_series.setdefault(d["series_key"], []).append(d)
    for lst in by_series.values():
        lst = sorted(lst, key=lambda d: d["decision_date"])
        for a, b in zip(lst, lst[1:] + [None]):
            nxt[a["decision_id"]] = b["decision_date"] if b is not None else None
    out = {}
    for d in decs:
        res: Dict[str, Any] = {"status": "aucune_commande_rapprochee", "lines": [], "candidates": []}
        if st is not None and not st.empty:
            mine = st[(st["store_id"].astype(str) == str(d["store_id"])) &
                      (st["product_id"].astype(str) == str(d["product_id"]))]
            for k in by_dec.get(d["decision_id"], []):
                m = mine[(mine["order_id"].astype(str) == k[0]) & (mine["line_id"].astype(str) == k[1])]
                if m.empty:
                    res["lines"].append({"order_id": k[0], "line_id": k[1], "etat": "ligne_absente_des_donnees"})
                    continue
                res["lines"].append(_line_state(m.iloc[0], d, today))
            if res["lines"]:
                res["status"] = "rapprochee"
            else:
                lo = pd.Timestamp(d["decision_date"]) - pd.Timedelta(days=1)
                hi = min(pd.Timestamp(nxt[d["decision_id"]]) if nxt.get(d["decision_id"]) else
                         pd.Timestamp(d["decision_date"]) + pd.Timedelta(days=14),
                         pd.Timestamp(d["decision_date"]) + pd.Timedelta(days=14))
                od = pd.to_datetime(mine["order_date"]).dt.normalize()
                cand = mine[(od >= lo) & (od < hi)]
                cand = [(str(r["order_id"]), str(r["line_id"])) for _, r in cand.iterrows()
                        if (str(r["order_id"]), str(r["line_id"])) not in taken]
                res["candidates"] = [{"order_id": a, "line_id": b} for a, b in cand]
                if len(cand) == 1:
                    res["status"] = "rapprochement_propose"
                elif len(cand) > 1:
                    res["status"] = "rapprochement_ambigu"
        out[d["decision_id"]] = res
    return out


def _line_state(r, d: Mapping[str, Any], today) -> Dict[str, Any]:
    import pandas as pd
    ordered, rec = _num(r.get("ordered_quantity")), _num(r.get("received_known"))
    exp = r.get("expected_receipt_date")
    exp = pd.Timestamp(exp) if exp is not None and not pd.isna(exp) else None
    late = bool(exp is not None and exp < pd.Timestamp(today) and r.get("status") not in ("recue", "annulee")
                and (r.get("remaining_max") or 0) > 0)
    return {"order_id": str(r["order_id"]), "line_id": str(r["line_id"]), "ordered_quantity": ordered,
            "cancelled_quantity": _num(r.get("cancelled_quantity")), "received_quantity": rec,
            "unit": r.get("unit"), "order_date": str(pd.Timestamp(r["order_date"]).date()),
            "expected_receipt_date": str(exp.date()) if exp is not None else None, "status": r.get("status"),
            "partielle": bool(rec and ordered and 0 < rec < ordered), "en_retard": late,
            "annulee": r.get("status") == "annulee",
            "unite_differente": bool(r.get("unit") and d.get("unit") and str(r["unit"]) != str(d["unit"]))}


# ------------------------------------------------------------------------------------------------ archivage
def _manifest(zp: Path) -> Dict[str, Dict[str, Any]]:
    with zipfile.ZipFile(zp) as z:
        man = json.loads(z.read("manifest.json").decode("utf-8"))
        names = set(z.namelist())
    files = man.get("files") if isinstance(man, dict) else None
    if not isinstance(man, dict) or man.get("schema") != SCHEMA or not isinstance(files, dict) or not files:
        raise ValueError("manifeste invalide")
    for n, f in files.items():
        if not _MEMBER.match(n) or n not in names or not isinstance(f, dict) or not isinstance(f.get("sha256"), str):
            raise ValueError("membre non admis ou absent")
    if names - set(files) - {"manifest.json"}:
        raise ValueError("membre hors manifeste")
    return files


def _member(zp: Path, name: str, exp: Mapping[str, Any]) -> bytes:
    with zipfile.ZipFile(zp) as z:
        b = z.read(name)
    if len(b) != exp.get("size") or _sha(b) != exp.get("sha256"):
        raise ValueError(f"{zp.name}/{name} : membre altéré")
    return b


def _archived(workspace: Path) -> Tuple[Dict[str, Tuple[Path, Dict[str, Any]]], int]:
    a = root(workspace) / "archive"
    if not a.exists():
        return {}, 0
    idx, bad = {}, 0
    for zp in sorted(a.iterdir()):
        if zp.is_dir() or zp.name.endswith(".tmp"):
            continue
        try:
            if not _ARCH.match(zp.name):
                raise ValueError("nom non admis")
            files = _manifest(zp)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            bad += 1
            continue
        for n in files:
            idx.setdefault(n, (zp, files))
    return idx, bad


def archive(workspace: Path, before: str, execute: bool = False) -> Dict[str, Any]:
    """Archive les mois CLOS strictement antérieurs au mois de `before` (simulation par défaut). Un zip par mois,
    relu et vérifié avant le retrait des fichiers libres ; une seconde lecture qui diffère annule le mois."""
    if not execute:
        return _archive(workspace, before, False)
    with _lock(workspace, blocking=False) as ok:
        if not ok:
            raise JournalBusy()
        return _archive(workspace, before, True)


def _archive(workspace: Path, before: str, execute: bool) -> Dict[str, Any]:
    r = root(workspace)
    cut = str(before)[:7]
    groups: Dict[str, Dict[str, bytes]] = {}
    ev = r / "events"
    if ev.exists():
        for p in sorted(ev.glob("*.jsonl")):
            if _MONTH.match(p.name) and p.name[:7] < cut:
                groups.setdefault(p.name[:7], {})[f"events/{p.name}"] = p.read_bytes()
    dd = r / "decisions"
    if dd.exists():
        for p in sorted(dd.glob("rec-*.json")):
            m = f"{p.name[4:8]}-{p.name[8:10]}"
            if _SET.match(p.stem) and m < cut:
                groups.setdefault(m, {})[f"decisions/{p.name}"] = p.read_bytes()
    out: Dict[str, Any] = {"executed": execute, "before": cut, "months": [], "bytes_loose": 0, "bytes_archived": 0,
                           "conflicts": 0}
    for month, members in sorted(groups.items()):
        loose = sum(len(b) for b in members.values())
        out["bytes_loose"] += loose
        entry: Dict[str, Any] = {"month": month, "files": len(members), "bytes_loose": loose,
                                 "status": "simulation", "archive": None}
        if execute:
            a = r / "archive"
            a.mkdir(parents=True, exist_ok=True)
            k, target = 0, a / f"{month}.zip"
            while target.exists():
                k += 1
                target = a / f"{month}-{k}.zip"
            files = {n: {"sha256": _sha(b), "size": len(b)} for n, b in members.items()}
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                for n in sorted(members):
                    z.writestr(n, members[n])
                z.writestr("manifest.json", json.dumps({"schema": SCHEMA, "created_at": _now(), "files": files},
                                                       sort_keys=True))
            _atomic(target, buf.getvalue())
            got = _manifest(target)
            for n in members:
                _member(target, n, got[n])
            changed = []
            for n, b in members.items():
                try:
                    same = (r / n).read_bytes() == b
                except OSError:
                    same = False
                if not same:
                    changed.append(n)
            if changed:
                target.unlink()
                entry.update(status="conflit", conflict_files=sorted(changed))
                out["conflicts"] += 1
            else:
                for n in members:
                    (r / n).unlink()
                entry.update(status="archive", archive=target.name, bytes_archived=target.stat().st_size)
                out["bytes_archived"] += entry["bytes_archived"]
        out["months"].append(entry)
    return out


# ------------------------------------------------------------------------------------------------ volume
def volume_estimate(bytes_per_decision: float, references: int, decisions_per_week: float = 7.0,
                    event_bytes: float = 450.0, events_per_decision: float = 2.0) -> Dict[str, Any]:
    """Volume annuel estimé (non compressé), à partir d'une taille MESURÉE par décision."""
    per_year = references * decisions_per_week * 52
    dec = per_year * bytes_per_decision
    evb = per_year * events_per_decision * event_bytes
    return {"references": references, "decisions_par_an": int(per_year), "octets_decisions": int(dec),
            "octets_evenements": int(evb), "octets_total": int(dec + evb),
            "hypotheses": {"decisions_par_semaine": decisions_per_week, "evenements_par_decision": events_per_decision,
                           "octets_par_evenement": event_bytes}}
