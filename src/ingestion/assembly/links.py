"""Rapprochements d'identifiants entre fichiers (M03-L05, ING-20) : PROPOSÉS, jamais appliqués d'office.

`00042` (catalogue CSV) et `42` (cellule Excel numérique), `ABC-001` et `abc001`, `ÉTÉ` et `ETE` peuvent
désigner le même article… ou deux articles distincts. Le rapprochement est donc une proposition :
- seuls les couples NON AMBIGUS sont proposés (une clé de référence ↔ un seul identifiant de ventes, et
  réciproquement) ; les autres sont signalés et laissés distincts ;
- un identifiant déjà présent tel quel des deux côtés n'est jamais rapproché d'un autre ;
- appliquer le rapprochement relie la ligne du référentiel à l'identifiant DES VENTES : les ventes gardent
  leur identifiant, rien n'est fusionné entre produits vendus.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from src.ingestion.quality.rules.identifiers import match_key


def propose(fact_ids: Iterable[str], ref_ids: Iterable[str]) -> Tuple[Dict[str, str], List[Tuple[str, ...]]]:
    """(correspondances proposées {clé référentiel → identifiant des ventes}, groupes ambigus)."""
    facts = {str(v) for v in fact_ids if v is not None}
    refs = {str(v) for v in ref_ids if v is not None}
    lonely_facts = facts - refs
    lonely_refs = refs - facts
    by_key_f: Dict[str, List[str]] = {}
    for v in lonely_facts:
        by_key_f.setdefault(match_key(v), []).append(v)
    by_key_r: Dict[str, List[str]] = {}
    for v in lonely_refs:
        by_key_r.setdefault(match_key(v), []).append(v)
    links: Dict[str, str] = {}
    ambiguous: List[Tuple[str, ...]] = []
    # une clé déjà appariée exactement ne doit pas absorber une autre écriture
    exact_keys = {match_key(v) for v in facts & refs}
    for k, rs in sorted(by_key_r.items()):
        fs = by_key_f.get(k)
        if not fs:
            continue
        if len(fs) == 1 and len(rs) == 1 and k not in exact_keys:
            links[rs[0]] = fs[0]
        else:
            ambiguous.append(tuple(sorted(fs)) + tuple(sorted(rs)))
    return dict(sorted(links.items())), ambiguous
