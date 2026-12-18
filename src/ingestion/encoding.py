"""Étape 1 du lecteur : encodage d'un fichier texte, décidé et vérifié sur le fichier ENTIER (M03-L02).

Règles (ING-03, ING-04, ING-22) :

1. Un BOM déclare l'encodage (UTF-32 BE/LE, UTF-8, UTF-16 BE/LE, testés dans cet ordre : le BOM UTF-32 LE
   commence comme celui d'UTF-16 LE). Le fichier entier doit alors se décoder strictement ; sinon refus.
2. Sans BOM, des octets nuls répartis une position sur deux trahissent un UTF-16 sans BOM : accepté
   seulement si la répartition est nette (≥ 90 %) et si le décodage strict du fichier entier réussit.
   Tout autre octet nul : refus (fichier binaire ou UTF-32 sans BOM).
3. Sinon UTF-8 strict sur tout le fichier.
4. Repli Windows-1252 contrôlé, seulement si UTF-8 échoue ET que le fichier ne contient aucune séquence
   UTF-8 multi-octets valide (sinon le fichier mélange deux encodages : refus, rien n'est deviné) ET que le
   décodage cp1252 strict du fichier entier réussit (5 octets n'y sont pas définis).

Jamais `errors="ignore"` ni `errors="replace"` : une valeur est lue exactement ou le fichier est refusé avec
la position (octet, ligne), la cause et l'action proposée. Le décodage se fait par blocs de 1 Mio : la
mémoire ne dépend pas de la taille du fichier.
"""
from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ingestion.diagnostics import ERROR, INFO, WARNING, Diagnostic, ReadError

CHUNK = 1 << 20
BOMS = (
    (codecs.BOM_UTF32_BE, "utf-32-be", "UTF-32 BE"),
    (codecs.BOM_UTF32_LE, "utf-32-le", "UTF-32 LE"),
    (codecs.BOM_UTF8, "utf-8", "UTF-8"),
    (codecs.BOM_UTF16_BE, "utf-16-be", "UTF-16 BE"),
    (codecs.BOM_UTF16_LE, "utf-16-le", "UTF-16 LE"),
)
LABELS = {"utf-8": "UTF-8", "cp1252": "Windows-1252", "utf-16-le": "UTF-16 LE", "utf-16-be": "UTF-16 BE",
          "utf-32-le": "UTF-32 LE", "utf-32-be": "UTF-32 BE"}
_UTF8_MULTIBYTE = re.compile(rb"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}")
SAVE_AS_UTF8 = "Réenregistrez le fichier en « CSV UTF-8 » depuis votre tableur, puis déposez-le à nouveau."


@dataclass
class EncodingResult:
    encoding: str                         # codec Python à employer APRÈS le BOM
    bom: Optional[str] = None             # « UTF-8 », « UTF-16 LE »… ou None
    bom_length: int = 0
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: List[Diagnostic] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LABELS.get(self.encoding, self.encoding)

    @property
    def legacy_name(self) -> str:
        """Nom rendu par l'ancien `read_csv_path` (« utf-8-sig » pour tout UTF-8)."""
        return "utf-8-sig" if self.encoding == "utf-8" else self.encoding


@dataclass
class _Failure:
    byte_offset: int
    line: int
    cause: str


def _scan(path: Path, encoding: str, start: int) -> Optional[_Failure]:
    """Décodage strict de tout le fichier à partir de `start` ; None si tout est valide."""
    decoder = codecs.getincrementaldecoder(encoding)("strict")
    position, newlines = start, 0
    with path.open("rb") as handle:
        handle.seek(start)
        while True:
            chunk = handle.read(CHUNK)
            final = not chunk
            pending = decoder.getstate()[0]
            try:
                text = decoder.decode(chunk, final=final)
            except UnicodeDecodeError as exc:
                data = exc.object if isinstance(exc.object, (bytes, bytearray)) else pending + chunk
                base = position - len(pending)
                prefix = bytes(data[:exc.start])
                try:
                    newlines += codecs.decode(prefix, encoding, "strict").count("\n")
                except UnicodeDecodeError:          # préfixe coupé (impossible en pratique) : comptage brut
                    newlines += prefix.count(b"\n")
                bad = bytes(data[exc.start:exc.end])
                return _Failure(base + exc.start, newlines + 1,
                                f"{exc.reason} (octet{'s' if len(bad) > 1 else ''} {bad.hex(' ').upper()})")
            newlines += text.count("\n")
            position += len(chunk)
            if final:
                return None


def _has_utf8_multibyte(path: Path) -> bool:
    with path.open("rb") as handle:
        tail = b""
        while chunk := handle.read(CHUNK):
            if _UTF8_MULTIBYTE.search(tail + chunk):
                return True
            tail = chunk[-3:]
    return False


def _refuse(code: str, message: str, failure: Optional[_Failure], encoding: str, action: str,
            attempts: List[Dict[str, Any]]) -> ReadError:
    diag = Diagnostic(code, ERROR, message, line=failure.line if failure else None,
                      byte_offset=failure.byte_offset if failure else None,
                      cause=failure.cause if failure else None, action=action,
                      details={"encoding": LABELS.get(encoding, encoding), "attempts": attempts})
    return ReadError(diag)


def _attempt(encoding: str, failure: Optional[_Failure]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"encoding": LABELS.get(encoding, encoding), "ok": failure is None}
    if failure:
        out.update(line=failure.line, byte_offset=failure.byte_offset, cause=failure.cause)
    return out


def _nul_layout(sample: bytes) -> Optional[str]:
    """« utf-16-le » / « utf-16-be » si les octets nuls sont nettement d'un seul côté, sinon None."""
    pairs = len(sample) // 2
    if pairs < 2:
        return None
    even = sample[0:pairs * 2:2].count(0) / pairs
    odd = sample[1:pairs * 2:2].count(0) / pairs
    if odd >= 0.9 and even <= 0.1:
        return "utf-16-le"
    if even >= 0.9 and odd <= 0.1:
        return "utf-16-be"
    return None


def detect(path: Path) -> EncodingResult:
    """Encodage du fichier, vérifié sur tout son contenu ; `ReadError` si aucun ne convient."""
    with path.open("rb") as handle:
        head = handle.read(4096)
    attempts: List[Dict[str, Any]] = []
    for bom, encoding, label in BOMS:
        if head.startswith(bom):
            failure = _scan(path, encoding, len(bom))
            attempts.append(_attempt(encoding, failure))
            if failure:
                raise _refuse("encoding.invalid_after_bom",
                              f"Le fichier annonce l'encodage {label} (BOM) mais contient, ligne {failure.line}, "
                              "des octets invalides pour cet encodage.", failure, encoding, SAVE_AS_UTF8, attempts)
            result = EncodingResult(encoding, label, len(bom), attempts)
            result.diagnostics.append(Diagnostic("encoding.bom", INFO, f"Encodage {label} déclaré par un BOM.",
                                                 details={"encoding": label}))
            return result

    if b"\x00" in head:
        layout = _nul_layout(head)
        if layout is None:
            line = head[:head.index(b"\x00")].count(b"\n") + 1      # M03-L08 : diagnostic localisé (ING-34)
            raise _refuse("encoding.binary", f"Le fichier contient un caractère nul (octet 0) ligne {line} : ce "
                          "n'est pas un fichier texte lisible tel quel (caractère invisible, fichier binaire, ou "
                          "UTF-16/UTF-32 sans marque d'encodage).", None, "utf-8", SAVE_AS_UTF8, attempts)
        failure = _scan(path, layout, 0)
        attempts.append(_attempt(layout, failure))
        if failure:
            raise _refuse("encoding.invalid", f"Le fichier ressemble à de l'{LABELS[layout]} sans BOM mais ne se "
                          f"décode pas entièrement (ligne {failure.line}).", failure, layout, SAVE_AS_UTF8, attempts)
        result = EncodingResult(layout, None, 0, attempts)
        result.diagnostics.append(Diagnostic(
            "encoding.utf16_without_bom", WARNING,
            f"Encodage {LABELS[layout]} sans BOM, reconnu à la répartition des octets nuls et vérifié sur tout "
            "le fichier.", details={"encoding": LABELS[layout]}))
        return result

    failure = _scan(path, "utf-8", 0)
    attempts.append(_attempt("utf-8", failure))
    if failure is None:
        return EncodingResult("utf-8", None, 0, attempts)

    if _has_utf8_multibyte(path):
        raise _refuse("encoding.mixed",
                      f"Le fichier mélange deux encodages : il contient des accents en UTF-8, mais ligne "
                      f"{failure.line} un octet qui n'est pas de l'UTF-8. Aucune lecture n'est devinée.",
                      failure, "utf-8", SAVE_AS_UTF8, attempts)
    fallback = _scan(path, "cp1252", 0)
    attempts.append(_attempt("cp1252", fallback))
    if fallback:
        raise _refuse("encoding.invalid",
                      f"Encodage illisible : ni UTF-8 (ligne {failure.line}), ni Windows-1252 "
                      f"(ligne {fallback.line}, octet non défini).", fallback, "cp1252", SAVE_AS_UTF8, attempts)
    result = EncodingResult("cp1252", None, 0, attempts)
    result.diagnostics.append(Diagnostic(
        "encoding.cp1252", INFO,
        f"Encodage Windows-1252 (accents Windows) : le fichier n'est pas de l'UTF-8 (ligne {failure.line}) "
        "et se lit entièrement en Windows-1252.", line=failure.line, byte_offset=failure.byte_offset,
        cause=failure.cause, details={"encoding": "Windows-1252"}))
    return result


def decode_bytes(raw: bytes) -> tuple[str, str]:
    """Équivalent strict de l'ancien `assemble._decode` pour un échantillon en mémoire.

    Mêmes règles que `detect` (BOM, UTF-8 strict, repli cp1252 contrôlé) ; jamais de remplacement."""
    for bom, encoding, _label in BOMS:
        if raw.startswith(bom):
            return raw[len(bom):].decode(encoding, "strict"), ("utf-8-sig" if encoding == "utf-8" else encoding)
    try:
        return raw.decode("utf-8", "strict"), "utf-8-sig"
    except UnicodeDecodeError as exc:
        if _UTF8_MULTIBYTE.search(raw):
            raise ReadError(Diagnostic("encoding.mixed", ERROR, "Le texte mélange deux encodages.",
                                       byte_offset=exc.start, cause=exc.reason, action=SAVE_AS_UTF8)) from exc
        try:
            return raw.decode("cp1252", "strict"), "cp1252"
        except UnicodeDecodeError as exc2:
            raise ReadError(Diagnostic("encoding.invalid", ERROR, "Encodage illisible (ni UTF-8 ni Windows-1252).",
                                       byte_offset=exc2.start, cause=exc2.reason, action=SAVE_AS_UTF8)) from exc2
