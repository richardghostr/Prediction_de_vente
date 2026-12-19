"""Assemblage multi-fichiers contrôlé (M03-L05).

- `conflicts`   : registre des conflits et décisions explicites (aucun choix implicite du premier ou du dernier) ;
- `cardinality` : clés, doublons, cardinalités attendues et observées, refus des jointures n-n avant toute
  matérialisation ;
- `links`       : rapprochements d'identifiants proposés (zéros initiaux, casse, accents…), jamais appliqués
  sans décision ;
- `conservation`: bilan avant/après chaque étape (lignes, clés, quantités par unité, montants par devise) ;
- `plan`        : plan d'assemblage versionné, lié aux sources, au mapping, aux décisions et au résultat.

Le moteur fonctionne sans interface graphique : `src.workspace.assemble.assemble` l'utilise, l'API web ne fait
que transmettre les décisions et contrôler le plan avant publication.
"""
