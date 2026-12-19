"""Moteur qualité de l'ingestion (M03-L04).

Étapes séparées :
1. observation : lecture des lignes (profil L02), correspondance validée (`MappingSpec`, L03) ;
2. diagnostic : détecteurs purs (`rules/`) ;
3. proposition : anomalies avec options et option par défaut (jamais une suppression silencieuse) ;
4. décision : `QualityPolicy` (décisions validées par le serveur, liées au contenu exact) ;
5. transformation : appliquée dans `src.workspace.ingest.normalize`, chaque transformation tracée ;
6. vérification : invariants de comptage et de conservation (`report.Counts.check`, `conservation`) ;
7. publication : transaction ING-05 (`src.workspace.publish`), mémoire apprise seulement après succès.
"""
from src.ingestion.quality.policy import QualityPolicy, check_decisions  # noqa: F401
from src.ingestion.quality.quarantine import Quarantine, safe_cell  # noqa: F401
from src.ingestion.quality.report import (  # noqa: F401
    BLOCKER, ERROR, INFO, WARNING, Anomaly, Counts, QualityError, QualityReport, Transformation)
