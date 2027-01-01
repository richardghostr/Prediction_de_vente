"""M06-L09 : matrice des droits, source unique et testée.

Chaque fonction métier de l'interface est rattachée à l'action d'autorisation M02 (`auth.ACTION_ROLES`) que ses
routes exigent réellement, ou à l'administration d'organisation (`auth.require_organization_admin`). Les rôles
autorisés sont DÉRIVÉS de `auth.ACTION_ROLES` : aucune table parallèle à maintenir. Le test
`tests/unit/test_m06_l09_admin_api.py` vérifie, route par route, que la dépendance FastAPI déclarée correspond à
l'action annoncée ici, puis interroge le serveur avec chaque rôle.

Cette matrice décrit ; elle n'autorise rien. Le serveur reste la seule autorité (403 / 404).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.security import auth

ORG_ADMIN = "org_admin_only"            # administration d'organisation (require_organization_admin)
PLATFORM = "platform_admin_only"        # administration de la plateforme (console ou administrateur plateforme)
NONE = "no_user_action"                 # aucune commande utilisateur séparée

ROLE_LABELS = {"viewer": "Lecteur", "analyst": "Analyste", "org_admin": "Administrateur"}

# (id, groupe, libellé, action, routes [(méthode, chemin)], précision facultative)
FUNCTIONS: List[Dict[str, Any]] = [
    {"id": "sales_read", "group": "Ventes et analyses", "label": "Consulter les ventes et la synthèse", "action": "read",
     "routes": [("GET", "/api/spaces/{space}"), ("GET", "/api/spaces/{space}/dashboard")]},
    {"id": "analytics", "group": "Ventes et analyses", "label": "Analyses commerciales", "action": "read",
     "routes": [("GET", "/api/spaces/{space}/analytics/sales")]},
    {"id": "saved_views", "group": "Ventes et analyses", "label": "Vues d'analyse personnelles", "action": "read",
     "routes": [("GET", "/api/spaces/{space}/analytics/views"), ("POST", "/api/spaces/{space}/analytics/views")],
     "note": "Chaque vue n'appartient qu'à son auteur, dans une organisation et un espace."},
    {"id": "export", "group": "Ventes et analyses", "label": "Exporter (CSV)", "action": "export",
     "routes": [("GET", "/api/spaces/{space}/forecasts.csv"), ("GET", "/api/spaces/{space}/analytics/sales/export.csv"),
                ("GET", "/api/spaces/{space}/inventory/export.csv"), ("GET", "/api/spaces/{space}/catalog/export.csv")]},
    {"id": "import", "group": "Données", "label": "Déposer un fichier de ventes", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/imports"), ("POST", "/api/spaces/{space}/imports/{iid}/mapping")]},
    {"id": "anomalies", "group": "Données", "label": "Décider des anomalies d'un import", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/imports/{iid}/check")]},
    {"id": "publish", "group": "Données", "label": "Publier une version de données", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/imports/{iid}/publish"),
                ("POST", "/api/spaces/{space}/versions/{vid}/activate")]},
    {"id": "catalog_read", "group": "Données", "label": "Consulter le référentiel produits", "action": "read",
     "routes": [("GET", "/api/spaces/{space}/catalog"), ("GET", "/api/spaces/{space}/catalog/product"),
                ("GET", "/api/spaces/{space}/catalog/history")]},
    {"id": "catalog_write", "group": "Données", "label": "Importer, publier ou réactiver le référentiel produits",
     "action": "write",
     "routes": [("POST", "/api/spaces/{space}/catalog/imports"),
                ("POST", "/api/spaces/{space}/catalog/imports/{uid}/publish"),
                ("POST", "/api/spaces/{space}/catalog/versions/{vid}/reactivate")],
     "note": "Chaque publication crée une version ; l'historique n'est jamais réécrit."},
    {"id": "consent", "group": "Prévisions", "label": "Autoriser l'entraînement sur une version", "action": "train",
     "routes": [("POST", "/api/spaces/{space}/training-consent")]},
    {"id": "train", "group": "Prévisions", "label": "Lancer ou annuler un entraînement", "action": "train",
     "routes": [("POST", "/api/spaces/{space}/train"), ("POST", "/api/spaces/{space}/job/cancel")]},
    {"id": "model_activation", "group": "Prévisions", "label": "Mise en service d'un modèle", "action": NONE, "routes": [],
     "note": "Aucune commande séparée : le modèle retenu par l'entraînement est mis en service à sa publication."},
    {"id": "forecasts_read", "group": "Prévisions", "label": "Consulter les prévisions", "action": "read",
     "routes": [("GET", "/api/spaces/{space}/forecasts"), ("GET", "/api/spaces/{space}/explain")]},
    {"id": "promotions", "group": "Prévisions", "label": "Gérer le plan de promotions", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/plan"), ("DELETE", "/api/spaces/{space}/plan/{source_id}")]},
    {"id": "calendar", "group": "Paramètres métier", "label": "Déclarer les jours de fermeture", "action": "write",
     "routes": [("PUT", "/api/spaces/{space}/calendar")]},
    {"id": "inventory_settings", "group": "Paramètres métier", "label": "Régler le cycle de commande des stocks", "action": "write",
     "routes": [("PUT", "/api/spaces/{space}/inventory/settings")]},
    {"id": "stocks_read", "group": "Stocks", "label": "Consulter les stocks et recommandations", "action": "read",
     "routes": [("GET", "/api/spaces/{space}/inventory/items"), ("GET", "/api/spaces/{space}/inventory/recommendations")]},
    {"id": "inventory_write", "group": "Stocks", "label": "Saisir ou importer des données d'inventaire", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/inventory/entries"), ("POST", "/api/spaces/{space}/inventory/imports/publish")]},
    {"id": "recommendations_compute", "group": "Stocks", "label": "Recalculer les recommandations", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/inventory/recommendations/compute")]},
    {"id": "simulate", "group": "Stocks", "label": "Simuler (prix, promotion, stock)", "action": "simulate",
     "routes": [("POST", "/api/spaces/{space}/simulate"), ("POST", "/api/spaces/{space}/inventory/simulate")]},
    {"id": "decision", "group": "Stocks", "label": "Déclarer une décision prise", "action": "write",
     "routes": [("POST", "/api/spaces/{space}/inventory/journal/feedback")]},
    {"id": "members", "group": "Administration", "label": "Gérer les membres et les invitations", "action": ORG_ADMIN,
     "routes": [("GET", "/api/security/organizations/{organization_id}/members"),
                ("POST", "/api/security/organizations/{organization_id}/invitations"),
                ("POST", "/api/security/organizations/{organization_id}/invitations/{invitation_id}/revoke"),
                ("PATCH", "/api/security/organizations/{organization_id}/members/{user_id}"),
                ("DELETE", "/api/security/organizations/{organization_id}/members/{user_id}")]},
    {"id": "activity", "group": "Administration", "label": "Consulter l'activité administrative", "action": ORG_ADMIN,
     "routes": [("GET", "/api/security/organizations/{organization_id}/audit")]},
    {"id": "space_create", "group": "Administration", "label": "Créer un espace", "action": ORG_ADMIN,
     "routes": [("POST", "/api/spaces")]},
    {"id": "space_delete", "group": "Administration", "label": "Supprimer un espace", "action": "delete",
     "routes": [("DELETE", "/api/spaces/{space}")]},
    {"id": "organization_create", "group": "Administration", "label": "Créer une organisation", "action": PLATFORM,
     "routes": [("POST", "/api/security/organizations")],
     "note": "Réservé à l'administrateur de la plateforme."},
]


def roles_for(action: str) -> List[str]:
    if action == ORG_ADMIN:
        return ["org_admin"]
    if action in (PLATFORM, NONE):
        return []
    return [r for r in auth.ROLES if r in auth.ACTION_ROLES[action]]


def matrix() -> Dict[str, Any]:
    """Matrice publique (identique pour tous) : aucun renseignement sur un tiers."""
    return {
        "schema": "droits/1",
        "roles": [{"id": r, "label": ROLE_LABELS[r]} for r in auth.ROLES],
        "functions": [{"id": f["id"], "group": f["group"], "label": f["label"],
                       "kind": "none" if f["action"] == NONE else "platform" if f["action"] == PLATFORM else "role",
                       "roles": roles_for(f["action"]), "note": f.get("note")} for f in FUNCTIONS],
        "notes": [
            "Le serveur vérifie chaque action ; un bouton masqué ou désactivé n'est pas une protection.",
            "Un rôle s'applique à tous les espaces de l'organisation : il n'existe pas de droit propre à un seul espace.",
            "L'espace de démonstration est en lecture seule pour tous.",
        ],
    }


def allowed(role: Optional[str], function_id: str) -> bool:
    f = next((x for x in FUNCTIONS if x["id"] == function_id), None)
    return bool(f and role in roles_for(f["action"]))
