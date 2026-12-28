"""Clôture M05 (D-M05-116) : les messages produit reflètent les verdicts de L11, L11-BIS et L11-TRANSFERT.

Aucun texte ne peut dire que la validation indépendante n'a pas eu lieu (elle a eu lieu, non concluante) ni
présenter le transfert des prévisions comme vérifié sans préciser qu'il n'est pas démontré sur graines finales.
"""
import re

from src.inventory import recommend as R
from tests.module05.test_m05_l10_ux import INTERNAL

FORBIDDEN = re.compile(r"non réalisée|validée? commercialement|optimale?|garantie? de résultat"
                       r"|qualifiée? commercialement", re.I)


def test_expert_qualification_states_final_transfer_verdict():
    t = R.QUALIFICATION["supermarche_experimental"]
    assert "non démontré" in t and "L11-TRANSFERT" in t and "L11-BIS" in t and "expérimental" in t
    assert not FORBIDDEN.search(t)


def test_simple_qualification_is_business_language_and_not_a_validation():
    t = R.QUALIFICATION_SIMPLE
    assert "aucune commande" in t and "expérimentales" in t and "n'a pas démontré" in t
    assert not FORBIDDEN.search(t) and not INTERNAL.search(t)


def test_recommendation_warning_no_longer_claims_validation_not_run():
    import inspect
    src = inspect.getsource(R)
    assert "indépendante non \"\n                         \"concluante" in src
    assert "non \"\n                         \"réalisée" not in src
