"""Plan d'assemblage versionné (M03-L05).

Le plan est calculé par le SERVEUR à chaque assemblage et enregistré avec la table assemblée. Il lie :
- l'espace et l'organisation ;
- les sources (nom affiché, fichier stocké, taille, empreinte SHA-256) et les tables lues (rôle, lignes,
  colonnes utilisées, profil de lecture) ;
- les réponses de lecture et de mapping, les décisions d'assemblage et l'état de chaque conflit ;
- la version des règles ;
- le résultat : empreinte SHA-256 de la table assemblée, lignes, colonnes, bilan de conservation.

Avant publication, `verify` recalcule ce qui peut l'être (empreintes des sources et du résultat, empreinte du
plan) : un rapport absent, illisible, incohérent ou périmé BLOQUE la publication — jamais ignoré. Le navigateur
ne transmet que des réponses ; le plan n'est jamais lu depuis le navigateur.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

PLAN_VERSION = "1.0"
RULES_VERSION = "m03-l05.1"


class AssemblyPlanError(ValueError):
    """Plan d'assemblage absent, illisible, incohérent, périmé ou incomplet : publication refusée."""

    def __init__(self, code: str, message: str, questions: Optional[List[Dict[str, Any]]] = None):
        super().__init__(message)
        self.code = code
        self.questions = questions or []


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strict(obj: Any) -> Any:
    """Copie JSON stricte : valeurs non finies → None, types numpy → Python, clés en texte."""
    if isinstance(obj, dict):
        return {str(k): strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict(v) for v in obj]
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if hasattr(obj, "item") and not isinstance(obj, (bytes, bytearray)):
        try:
            obj = obj.item()
        except (ValueError, AttributeError):
            return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int):
        return obj
    return str(obj)


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
                      allow_nan=False).encode("utf-8")


def source_files(bundle: Path) -> List[Dict[str, Any]]:
    """Fichiers déposés (manifeste du dépôt) avec leur empreinte, dans l'ordre du manifeste."""
    manifest = json.loads((bundle / "sources.json").read_text(encoding="utf-8"))
    out = []
    for m in manifest:
        p = bundle / "originaux" / m["stored"]
        out.append({"name": m["name"], "stored": m["stored"], "size": p.stat().st_size, "sha256": sha256_file(p)})
    return out


def build(*, bundle: Path, report: Dict[str, Any], output: Path, overrides: Dict[str, Any],
          workspace: Optional[str], organization_id: Optional[str]) -> Dict[str, Any]:
    tables = [{k: t.get(k) for k in ("id", "name", "role", "rows", "used", "pending")}
              | {"reading": (t.get("reading") or {}).get("fingerprint") if isinstance(t.get("reading"), dict)
                 else None}
              for t in report.get("tables", [])]
    body = {
        "plan_version": PLAN_VERSION, "rules_version": RULES_VERSION,
        "workspace": workspace or "", "organization_id": organization_id or "",
        "sources": source_files(bundle),
        "tables": tables,
        "answers": {"roles": dict(sorted((overrides.get("roles") or {}).items())),
                    "columns": overrides.get("columns") or {},
                    "confirm": dict(sorted((overrides.get("confirm") or {}).items()))},
        "decisions": report.get("decisions_applied", {}),
        "conflicts": [{"id": c["id"], "kind": c["kind"], "blocking": c["blocking"], "effective": c["effective"],
                       "decided": c["decided"]} for c in report.get("conflicts", [])],
        "pending": sorted(report.get("blocking", [])),
        "output": {"sha256": sha256_file(output), "rows": report.get("rows"),
                   "columns": report.get("columns", [])},
        "conservation_complete": bool((report.get("conservation") or {}).get("complete")),
    }
    body = strict(body)
    body["fingerprint"] = hashlib.sha256(canonical(body)).hexdigest()
    return body


def verify(*, bundle: Path, output: Path, workspace: str, organization_id: Optional[str]) -> Dict[str, Any]:
    """Contrôle complet avant publication d'un assemblage. Renvoie le rapport ; lève `AssemblyPlanError`."""
    path = bundle / "report.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AssemblyPlanError("assembly_report_missing", "Le rapport d'assemblage est introuvable : "
                                "redéposez vos fichiers.") from exc
    except (OSError, ValueError) as exc:
        raise AssemblyPlanError("assembly_report_invalid", "Le rapport d'assemblage est illisible : "
                                "redéposez vos fichiers.") from exc
    plan = report.get("plan") if isinstance(report, dict) else None
    if not isinstance(plan, dict) or plan.get("plan_version") != PLAN_VERSION:
        raise AssemblyPlanError("assembly_report_invalid", "Le rapport d'assemblage ne contient pas de plan "
                                "valide (version inconnue ou absente) : relancez l'assemblage.")
    body = {k: v for k, v in plan.items() if k != "fingerprint"}
    if hashlib.sha256(canonical(body)).hexdigest() != plan.get("fingerprint"):
        raise AssemblyPlanError("assembly_report_invalid", "Le plan d'assemblage a été modifié depuis son "
                                "calcul : relancez l'assemblage.")
    if plan.get("rules_version") != RULES_VERSION:
        raise AssemblyPlanError("assembly_stale", "Ce plan d'assemblage a été calculé avec d'autres règles : "
                                "relancez l'assemblage.")
    if plan.get("workspace") != workspace or (plan.get("organization_id") or "") != (organization_id or ""):
        raise AssemblyPlanError("assembly_report_invalid", "Ce plan d'assemblage appartient à un autre espace.")
    try:
        current = source_files(bundle)
    except (OSError, ValueError, KeyError) as exc:
        raise AssemblyPlanError("assembly_stale", "Les fichiers déposés ont changé ou ont disparu depuis "
                                "l'assemblage : redéposez-les.") from exc
    if current != plan.get("sources"):
        raise AssemblyPlanError("assembly_stale", "Les fichiers déposés ont changé depuis l'assemblage : "
                                "relancez l'assemblage.")
    try:
        out_sha = sha256_file(output)
    except OSError as exc:
        raise AssemblyPlanError("assembly_report_invalid", "La table assemblée est introuvable : relancez "
                                "l'assemblage.") from exc
    if out_sha != (plan.get("output") or {}).get("sha256"):
        raise AssemblyPlanError("assembly_report_invalid", "La table assemblée ne correspond pas à son plan "
                                "(assemblage concurrent ou interrompu) : relancez l'assemblage.")
    if not plan.get("conservation_complete"):
        raise AssemblyPlanError("assembly_report_invalid", "Le bilan de conservation de l'assemblage est "
                                "incomplet : rien n'est publié.")
    pending = [q for q in report.get("questions", []) if q.get("blocking") and q.get("value") is None]
    if pending or plan.get("pending"):
        raise AssemblyPlanError("confirmation_required", "Votre assemblage demande encore une réponse : "
                                + " ".join(q.get("title", "") + " — " + q.get("text", "") for q in pending),
                                pending)
    return report
