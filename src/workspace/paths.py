"""Portable workspace path resolution and queue path references.

Workspace configuration files are data, not instructions: relative workspace paths
are confined to the workspace root, while external absolute paths remain explicit.
Legacy absolute paths are rebound only when they carry the unambiguous
``workspaces/<slug>/...`` marker.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional, Sequence, Tuple

WORKSPACE_REF_PREFIX = "@workspace/"


class PathResolutionError(ValueError):
    """A persisted path is ambiguous, unsafe, or belongs to another OS."""


def workspace_root_for_config(config_path: Path) -> Optional[Path]:
    """Find the owning workspace for root and historical ``runs/<id>`` configs."""
    path = Path(config_path).resolve()
    for parent in (path.parent, *path.parents):
        if (parent / "workspace.json").is_file():
            return parent.resolve()
    return None


def _foreign_absolute(value: str) -> Optional[Tuple[str, Tuple[str, ...]]]:
    windows = PureWindowsPath(value)
    if windows.is_absolute():
        return "windows", tuple(part for part in windows.parts if part not in ("\\", "/"))
    posix = PurePosixPath(value)
    if posix.is_absolute():
        return "posix", tuple(part for part in posix.parts if part != "/")
    return None


def legacy_workspace_relative(
    value: str,
    *,
    workspace_root: Optional[Path] = None,
    workspace_slug: Optional[str] = None,
    expected_tail: Optional[Sequence[str]] = None,
) -> Optional[Path]:
    """Rebase a legacy absolute path only when its workspace ownership is proven.

    Windows and POSIX path syntaxes are parsed independently of the current OS.
    A matching ``workspaces/<slug>`` segment is required; a same-named folder or
    an arbitrary suffix is never enough to reinterpret an external path.
    """
    parsed = _foreign_absolute(str(value))
    if parsed is None:
        return None
    _, parts = parsed
    wanted_slug = workspace_slug or (workspace_root.name if workspace_root is not None else None)
    if not wanted_slug:
        return None
    matches = []
    for index in range(len(parts) - 1):
        if parts[index].casefold() == "workspaces" and parts[index + 1].casefold() == wanted_slug.casefold():
            tail = parts[index + 2:]
            if any(part in (".", "..") for part in tail):
                raise PathResolutionError("Legacy workspace path contains traversal components")
            if expected_tail is not None and tuple(part.casefold() for part in tail) != tuple(
                part.casefold() for part in expected_tail
            ):
                raise PathResolutionError("Legacy workspace path does not match its configuration field")
            matches.append(tail)
    if not matches:
        return None
    if len(matches) != 1:
        raise PathResolutionError("Legacy workspace path has multiple workspace markers")
    if workspace_root is None:
        return Path(*matches[0])
    root = Path(workspace_root).resolve()
    candidate = root.joinpath(*matches[0]).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PathResolutionError("Legacy workspace path escapes the workspace root") from exc
    return candidate


def resolve_configured_path(
    value: str,
    *,
    field: str,
    config_path: Path,
    project_root: Path,
    path_base: str,
) -> Path:
    """Resolve one config path while preserving the project's legacy defaults."""
    if not isinstance(value, str) or not value.strip():
        raise PathResolutionError(f"{field} must be a non-empty path string")
    text = value
    config_path = Path(config_path).resolve()
    project_root = Path(project_root).resolve()
    workspace_root = workspace_root_for_config(config_path)
    expected = {
        "data.original_dir": ("data", "original"),
        "data.sources_dir": ("data", "sources"),
        "paths.runs_dir": ("runs",),
        "paths.reports_dir": ("reports",),
    }.get(field)

    native = Path(text)
    if native.is_absolute():
        absolute = native.resolve()
        if workspace_root is not None:
            try:
                absolute.relative_to(workspace_root)
                return absolute
            except ValueError:
                try:
                    rebound = legacy_workspace_relative(
                        text, workspace_root=workspace_root, expected_tail=expected
                    )
                except PathResolutionError:
                    rebound = legacy_workspace_relative(text, workspace_root=workspace_root)
                    if rebound is None or not rebound.exists():
                        raise
                if rebound is not None:
                    return rebound
        return absolute

    foreign = _foreign_absolute(text)
    if foreign is not None:
        if workspace_root is not None:
            try:
                rebound = legacy_workspace_relative(
                    text, workspace_root=workspace_root, expected_tail=expected
                )
            except PathResolutionError:
                rebound = legacy_workspace_relative(text, workspace_root=workspace_root)
                if rebound is None or not rebound.exists():
                    raise
            if rebound is not None:
                return rebound
        flavor = foreign[0]
        raise PathResolutionError(
            f"{field} uses a {flavor} absolute path unavailable on this host; "
            "use a workspace-relative path or an absolute path on this host"
        )

    if path_base == "workspace":
        if workspace_root is None:
            raise PathResolutionError(f"{field} requires a workspace root")
        base = workspace_root
        confine = True
    elif path_base == "config":
        base = workspace_root or config_path.parent
        confine = workspace_root is not None
    elif path_base == "project":
        base = project_root
        confine = False
    else:
        raise PathResolutionError(f"Unknown path_base: {path_base}")

    relative = PurePosixPath(text.replace("\\", "/"))
    if relative.is_absolute() or any(part in (".", "..") for part in relative.parts):
        if confine:
            raise PathResolutionError(f"{field} must not traverse outside its {path_base} root")
    candidate = base.joinpath(*relative.parts).resolve()
    if confine:
        try:
            candidate.relative_to(base.resolve())
        except ValueError as exc:
            raise PathResolutionError(f"{field} escapes its {path_base} root") from exc
    return candidate


def _safe_relative(parts: Sequence[str]) -> Tuple[str, ...]:
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise PathResolutionError("Workspace reference contains an unsafe path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", parts[0]) or parts[0].startswith("."):
        raise PathResolutionError("Workspace reference has an invalid slug")
    return tuple(parts)


def encode_workspace_ref(path: Path, workspaces_root: Path) -> str:
    """Store workspace paths under the queue root as relocatable identifiers."""
    root = Path(workspaces_root).resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        return str(resolved)
    parts = _safe_relative(relative.parts)
    if len(parts) != 1:
        raise PathResolutionError("A workspace must be a direct child of WORKSPACES_DIR")
    return WORKSPACE_REF_PREFIX + PurePosixPath(*parts).as_posix()


def encode_config_ref(path: Path, workspaces_root: Path) -> str:
    """Store an in-workspace config path relative to its workspace, not the host."""
    root = Path(workspaces_root).resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        return str(resolved)
    parts = _safe_relative(relative.parts)
    if len(parts) < 2:
        return str(resolved)
    return WORKSPACE_REF_PREFIX + PurePosixPath(*parts).as_posix()


def _legacy_workspace_parts(value: str) -> Optional[Tuple[str, ...]]:
    parsed = _foreign_absolute(str(value))
    if parsed is None:
        return None
    _, parts = parsed
    matches = []
    for index in range(len(parts) - 1):
        if parts[index].casefold() == "workspaces":
            tail = parts[index + 1:]
            if tail and not any(part in (".", "..") for part in tail):
                matches.append(tuple(tail))
    if len(matches) > 1:
        raise PathResolutionError("Legacy path has multiple workspaces markers")
    return matches[0] if matches else None


def _rebase_existing_workspace_path(value: str, root: Path) -> Optional[Path]:
    legacy = _legacy_workspace_parts(value)
    if not legacy or not (root / legacy[0]).is_dir():
        return None
    candidate = root.joinpath(*_safe_relative(legacy)).resolve()
    candidate.relative_to(root)
    return candidate


def workspace_ref_key(value: str, workspaces_root: Path) -> str:
    """Canonical identity for new relative queue refs and old absolute rows."""
    text = str(value)
    root = Path(workspaces_root).resolve()
    if text.startswith(WORKSPACE_REF_PREFIX):
        parts = _safe_relative(PurePosixPath(text[len(WORKSPACE_REF_PREFIX):]).parts)
        return WORKSPACE_REF_PREFIX + parts[0]
    native = Path(text)
    if native.is_absolute():
        try:
            relative = native.resolve().relative_to(root)
            if len(relative.parts) == 1:
                return WORKSPACE_REF_PREFIX + _safe_relative(relative.parts)[0]
        except ValueError:
            pass
    if _rebase_existing_workspace_path(text, root) is not None:
        legacy = _legacy_workspace_parts(text)
        return WORKSPACE_REF_PREFIX + _safe_relative(legacy)[0]
    return str(native.resolve()) if native.is_absolute() else text


def decode_workspace_ref(value: str, workspaces_root: Path) -> Path:
    """Resolve a queued workspace from the current root or a legacy absolute path."""
    text = str(value)
    root = Path(workspaces_root).resolve()
    if text.startswith(WORKSPACE_REF_PREFIX):
        parts = _safe_relative(PurePosixPath(text[len(WORKSPACE_REF_PREFIX):]).parts)
        if len(parts) != 1:
            raise PathResolutionError("Workspace queue reference must contain one slug")
        return root.joinpath(*parts).resolve()
    native = Path(text)
    foreign = _foreign_absolute(text)
    if foreign and not native.is_absolute():
        candidate = _rebase_existing_workspace_path(text, root)
        if candidate is not None:
            return candidate
        raise PathResolutionError("Legacy workspace path cannot be resolved on this host")
    if native.is_absolute():
        try:
            native.resolve().relative_to(root)
            return native.resolve()
        except ValueError:
            candidate = _rebase_existing_workspace_path(text, root)
            return candidate if candidate is not None else native.resolve()
    return (root / native).resolve()


def decode_config_ref(value: str, workspaces_root: Path) -> Path:
    """Resolve a queued config ref, retaining support for legacy absolute rows."""
    text = str(value)
    root = Path(workspaces_root).resolve()
    if text.startswith(WORKSPACE_REF_PREFIX):
        parts = _safe_relative(PurePosixPath(text[len(WORKSPACE_REF_PREFIX):]).parts)
        if len(parts) < 2:
            raise PathResolutionError("Config queue reference must include its workspace and file")
        candidate = root.joinpath(*parts).resolve()
        candidate.relative_to(root)
        return candidate
    native = Path(text)
    foreign = _foreign_absolute(text)
    if foreign and not native.is_absolute():
        candidate = _rebase_existing_workspace_path(text, root)
        if candidate is not None:
            return candidate
        raise PathResolutionError("Legacy config path cannot be resolved on this host")
    if native.is_absolute():
        try:
            native.resolve().relative_to(root)
            return native.resolve()
        except ValueError:
            candidate = _rebase_existing_workspace_path(text, root)
            return candidate if candidate is not None else native.resolve()
    return (root / native).resolve()
