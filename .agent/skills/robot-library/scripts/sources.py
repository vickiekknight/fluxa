"""Robot asset sources (cfg/sources.yaml) and the download manifest.

    for source in load_sources():
        missing = missing_files(source, load_manifest(source))

Stdlib + pyyaml only so both container scripts and pure-Python unit tests can
import it without Isaac Sim or GPU dependencies.
"""
import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

SKILL_ROOT = Path(__file__).resolve().parent.parent
# .agent/skills/robot-library -> repo root. Paths in sources.yaml and the
# catalogue are relative to REPO_ROOT so they work identically on the host
# (/home/vickie/fluxa) and in the container (/isaac-sim/fluxa).
REPO_ROOT = SKILL_ROOT.parent.parent.parent
DEFAULT_SOURCES = SKILL_ROOT / "cfg" / "sources.yaml"

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REVISION_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def safe_join(base_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` inside `base_dir`, rejecting traversal or absolute paths."""
    if not rel_path or Path(rel_path).is_absolute() or "\\" in rel_path:
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel_path).resolve()
    if target == base_resolved or not target.is_relative_to(base_resolved):
        raise ValueError(f"Path escapes {base_resolved}: {rel_path!r}")
    return target


@dataclass(frozen=True)
class Source:
    repo_id: str
    revision: str
    local_dir: Path               # absolute
    provider: str = "github"
    ignore_patterns: tuple = ()

    def __post_init__(self):
        if not _REPO_ID_RE.match(self.repo_id):
            raise ValueError(f"Invalid repo_id {self.repo_id!r}; expected 'owner/repo'")
        if not _REVISION_RE.match(self.revision):
            raise ValueError(f"Invalid pinned revision SHA {self.revision!r}")
        if self.provider != "github":
            raise ValueError(f"Unsupported provider {self.provider!r}; expected 'github'")

    def remote_url(self) -> str:
        return f"https://github.com/{self.repo_id}.git"

    def git_dir(self) -> Path:
        return self.local_dir / ".fluxa" / "git"

    def manifest_path(self) -> Path:
        return self.local_dir / ".fluxa" / f"manifest-{self.revision}.json"

    def is_ignored(self, path: str) -> bool:
        return any(fnmatch.fnmatch(path, pattern) for pattern in self.ignore_patterns)


def load_sources(path=DEFAULT_SOURCES) -> list[Source]:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    sources = []
    repo_resolved = REPO_ROOT.resolve()
    for entry in cfg.get("sources") or []:
        raw_local = Path(entry["local_dir"])
        local_dir = raw_local.resolve() if raw_local.is_absolute() else safe_join(repo_resolved, str(raw_local))
        sources.append(Source(
            repo_id=str(entry["repo_id"]),
            revision=str(entry["revision"]),
            local_dir=local_dir,
            provider=str(entry.get("provider", "github")),
            ignore_patterns=tuple(entry.get("ignore_patterns") or ()),
        ))
    return sources


def save_manifest(source: Source, files: dict[str, int]) -> Path:
    """Cache the repo listing {path: size}; written atomically."""
    for rel_path in files:
        safe_join(source.local_dir, rel_path)
    path = source.manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_id": source.repo_id,
        "provider": source.provider,
        "revision": source.revision,
        "files": dict(sorted(files.items())),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_manifest(source: Source) -> dict[str, int] | None:
    """The cached repo listing {path: size}, or None if none has been saved."""
    path = source.manifest_path()
    if not path.is_file():
        return None
    files = json.loads(path.read_text(encoding="utf-8"))["files"]
    for rel_path in files:
        safe_join(source.local_dir, rel_path)
    return files


def asset_of(path: str) -> str | None:
    """Top-level asset folder for a repo path, or None for repo-root files."""
    head, sep, _ = path.partition("/")
    return head if sep else None


def wanted_files(source: Source, manifest: dict[str, int], assets=None) -> dict[str, int]:
    """{path: size} wanted by config: not ignored, and inside `assets` if given."""
    asset_set = set(assets) if assets is not None else None
    return {
        path: size for path, size in manifest.items()
        if not source.is_ignored(path)
        and (asset_set is None or asset_of(path) in asset_set)
    }


def missing_files(source: Source, manifest: dict[str, int], assets=None) -> dict[str, int]:
    """Wanted files that are absent on disk or differ from their manifest size."""
    missing = {}
    for path, size in wanted_files(source, manifest, assets).items():
        target = safe_join(source.local_dir, path)
        try:
            on_disk = target.is_file() and target.stat().st_size == size
        except OSError:
            on_disk = False
        if not on_disk:
            missing[path] = size
    return missing
