"""Registre des défauts d'ingestion connus (module 03, lot L00).

Chaque test qui exprime le comportement *attendu* d'un défaut encore présent est marqué par
`known_defect("ING-XX", "précision")`. Le marqueur est un `xfail` **strict**, limité aux
`AssertionError` :

- tant que le défaut existe, le test échoue sur son assertion → XFAIL ;
- si le défaut disparaît (correction volontaire ou effet de bord), le test passe → XPASS(strict) →
  **échec de la suite**, qui oblige à retirer le marqueur et à mettre à jour la matrice de traçabilité ;
- si le code plante autrement (autre exception), le test échoue normalement : un xfail ne masque
  jamais une panne différente de celle documentée.

Aucun xfail générique : `test_m03_traceability.py` échoue si un fichier `test_m03_*.py` emploie directement
`xfail`, `skip` ou `skipif`, ou cite un identifiant absent de ce registre.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pytest


@dataclass(frozen=True)
class KnownDefect:
    ident: str
    severity: str          # P0 … P3, après réévaluation L00
    title: str
    cause: str             # cause précise dans le code audité (commit 3006a97)
    removal: str           # condition de suppression du xfail
    lot: str               # lot responsable de la correction


# M03-L07 : registre actif vide. Le dernier défaut (ING-06) est corrigé ; un futur défaut connu s'y ajoute.
KNOWN_DEFECTS: Dict[str, KnownDefect] = {}


# Défauts corrigés : retirés du registre actif (plus aucun `known_defect`), gardés ici pour la traçabilité.
# Leurs anciens tests C sont devenus des non-régressions ; `test_m03_traceability.py` vérifie que chacun est
# marqué « RÉSOLU » dans la matrice et qu'aucun test ne l'emploie encore comme défaut connu.
RESOLVED_DEFECTS: Dict[str, KnownDefect] = {d.ident: d for d in (
    KnownDefect("ING-03", "P1", "Aperçu et import lisent un CSV cp1252 différemment",
                "web._read_csv force utf-8-sig + replace ; assemble.read_csv_path détecte cp1252 "
                "(web.py l. 211-217)",
                "l'aperçu rend exactement les colonnes de l'import et l'import aboutit", "L02"),
    KnownDefect("ING-04", "P1", "Encodage choisi sur 64 Kio puis remplacement silencieux",
                "read_csv_path décide sur un échantillon et relit avec encoding_errors='replace' "
                "(assemble.py l. 212-227)",
                "décodage strict du fichier entier : valeur exacte ou refus explicite", "L02"),
    KnownDefect("ING-09", "P2", "Séparateurs de milliers mal lus",
                "_to_number remplace « , » par « . » : « 1.234 » → 1,234 ; « 1.234,56 » et « 1,234.56 » "
                "→ illisibles (ingest.py l. 79-83, clean.py l. 47-52, assemble.py l. 655-659)",
                "convention numérique profilée sur la colonne entière ou ambiguïté signalée", "L02"),
    KnownDefect("ING-22", "P2", "UTF-16 non reconnu",
                "assemble._decode ne teste pas les BOM UTF-16/32 (assemble.py l. 154-160)",
                "fichier UTF-16 lu avec ses vrais en-têtes", "L02"),
    KnownDefect("ING-30", "P2", "Valeurs non finies acceptées comme quantités",
                "pd.to_numeric accepte « inf »/« Infinity » ; aucune règle ne les rejette "
                "(ingest._to_number, clean.to_number, assemble._num)",
                "valeur non finie rejetée et signalée", "L02"),
    KnownDefect("ING-31", "P2", "Ligne CSV trop longue : colonnes décalées en silence",
                "pandas.read_csv utilise les champs excédentaires comme index (assemble.read_csv_path)",
                "ligne mal formée refusée ou signalée, jamais décalée", "L02"),
    KnownDefect("ING-32", "P3", "Fichier vide : message technique en anglais",
                "pandas.errors.EmptyDataError « No columns to parse from file » remonte tel quel",
                "message français explicite (DataValidationError)", "L02"),
    KnownDefect("ING-02", "P1", "Un montant en devise peut devenir la quantité vendue",
                "aucun concept de chiffre d'affaires ; « sales »/« ventes » orientent vers quantity "
                "(colmatch.py l. 52, 81, 202-204 ; ingest.FIELDS)",
                "un montant seul n'est jamais proposé comme quantité sans question", "L03"),
    KnownDefect("ING-13", "P2", "Mémoire de colonnes prioritaire sans contrôle du contenu",
                "colmatch utilise la mémoire avant le profil de contenu (colmatch.py l. 302-306)",
                "une colonne de dates n'est jamais proposée comme quantité, même mémorisée", "L03"),
    KnownDefect("ING-21", "P2", "Dates MM/JJ lues JJ/MM quand aucun jour ne dépasse 12",
                "clean.parse_text_dates choisit jour-mois par défaut (clean.py l. 84-86)",
                "ambiguïté détectée et question posée", "L03"),
    KnownDefect("ING-33", "P1", "Fichiers de même famille aux conventions de date opposées : toutes les dates perdues",
                "assemble._per_table regroupait les fichiers sans réponse en un seul lot : JJ/MM et MM/JJ lus "
                "ensemble se contredisent, toutes les lignes sont écartées (« sans date lisible »)",
                "chaque fichier est lu avec sa propre convention, même sans réponse", "L03"),
    KnownDefect("ING-01", "P1", "Codes produit ou magasin distincts fusionnés sans décision",
                "clean._code_key retire casse, ponctuation, espaces, accents, zéros initiaux et tout caractère "
                "non ASCII ; clean.unify_codes réunit les codes de même clé (clean.py l. 108-133)",
                "les codes distincts restent distincts tant qu'aucun regroupement n'est accepté", "L04"),
    KnownDefect("ING-07", "P1", "Ventes brutes ou nettes selon un seuil de 5 %",
                "line_level = part de lignes multiples > 5 % (ingest.py l. 182) ; retours supprimés "
                "ou additionnés (clean.py l. 300-304)",
                "même cible quelle que soit la part de lignes de retour", "L04"),
    KnownDefect("ING-08", "P1", "Jours absents mis à zéro sans marqueur",
                "missing_days='zero' par défaut ; colonne _orig supprimée (ingest.py l. 234-257)",
                "chaque jour porte un statut d'observation (observé, imputé, inconnu…)", "L04"),
    KnownDefect("ING-10", "P2", "Paquet de dates isolé supprimé d'office",
                "clean.date_outliers : > 60 j et < 2 % des lignes (clean.py l. 272-283)",
                "exclusion proposée, appliquée seulement après décision", "L04"),
    KnownDefect("ING-25", "P3", "Magasin implicite « MAGASIN » indiscernable d'un vrai magasin",
                "ingest.SINGLE_STORE = « MAGASIN » écrit comme un identifiant ordinaire (ingest.py l. 52, 155-157)",
                "identifiant réservé (décision 01 : __single__) et caractère implicite tracé", "L04"),
    KnownDefect("ING-11", "P2", "Clé dupliquée dans un catalogue tranchée sans avertissement",
                "assemble._attach_catalog garde une ligne par clé (assemble.py l. 930)",
                "conflit de cardinalité rapporté", "L05"),
    KnownDefect("ING-12", "P2", "Recouvrement faible entre fichiers dédoublonné sans question",
                "assemble._combine_sales (assemble.py l. 846-893)",
                "question posée ou total conservé", "L05"),
    KnownDefect("ING-20", "P2", "Zéros initiaux perdus entre Excel et CSV",
                "cellule Excel numérique 42 contre code texte 00042 (assemble.py l. 648-652)",
                "liaison proposée et confirmée", "L05"),
    KnownDefect("ING-06", "P1", "Réimport : configuration utilisateur réinitialisée",
                "upgrade_config réécrivait models/selection depuis les défauts ; un second dépôt remplaçait le "
                "premier (entreprise H) ; une lecture illisible des réglages valait « aucun réglage »",
                "exclusions, périodes non fiables et réglages personnalisés conservés ou abandon confirmé",
                "L07"),
    KnownDefect("ING-34", "P1", "Identifiants avec caractère nul ou de contrôle invisible confondus en silence",
                "pandas.factorize/groupby coupent un texte au premier NUL (« M1\\x00 » == « M1 ») ; str.strip() "
                "retire \\x1c-\\x1f en bord (« M1\\x1f » devient « M1 ») ; \\x1f est aussi le séparateur des clés "
                "série × mois",
                "refus explicite (CSV, XLSX, identifiants) ou mise de côté notée (ZIP, multi-fichiers) ; "
                "factorisation exacte", "L08"),
    KnownDefect("ING-35", "P1", "Dépôt assemblé (ZIP, multi-fichiers, annuel) compté deux fois en lignes",
                "web._atomic_text écrivait la table assemblée en mode texte : « \\r\\n » devenait « \\r\\r\\n » "
                "sous Windows, chaque ligne était relue comme deux (refus « trop de lignes » dès 500 000 lignes)",
                "table assemblée écrite en octets, sans traduction des fins de ligne", "L08"),
)}


def known_defect(ident: str, detail: str):
    """Marqueur xfail strict et ciblé pour un défaut du registre."""
    d = KNOWN_DEFECTS[ident]          # KeyError = identifiant inconnu : erreur de collecte voulue
    return pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason=f"{d.ident} [{d.severity}, lot {d.lot}] {d.title} — {detail}. Cause : {d.cause}. "
               f"Retirer quand : {d.removal}.")
