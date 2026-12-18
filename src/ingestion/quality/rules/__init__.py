"""Détecteurs de la qualité (M03-L04) : fonctions pures qui OBSERVENT et décrivent, sans rien modifier.

Chaque module couvre une catégorie du rapport : identifiants, valeurs manquantes, temporalité, retours,
prix, doublons, valeurs extrêmes. L'orchestration (décisions, transformations, vérifications) est faite par
`src.workspace.ingest.normalize`, qui trace chaque transformation dans le `QualityReport`.
"""
RULE_VERSION = "1.0"
