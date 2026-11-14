"""Asset sources (cfg/sources.yaml) and the download manifest.

    for source in load_sources():
        missing = missing_files(source, load_manifest(source))

Shared by download_assets.py (container, has huggingface_hub) and
build_catalog.py (host, has usd-core), so it is stdlib + pyyaml only.

The manifest is the repo's full file listing at the pinned revision, as the
downloader got it from the Hub, cached at <local_dir>/.fluxa/. It is what
"downloaded" means here: an asset folder is complete only when every wanted
file under it (the listing minus ignore_patterns) is on disk at its listed
size. snapshot_download offers no such check -- see download_assets.py.
The listing is stored unfiltered, so changing ignore_patterns never needs a
new listing.
"""
import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

SKILL_ROOT = Path(__file__).resolve().parent.parent
# .agent/skills/asset-library -> repo root. local_dir in sources.yaml and the
# paths in the catalogue are relative to it, so the same files work on the
# host (/home/vickie/fluxa) and in the container (/isaac-sim/fluxa).
REPO_ROOT = SKILL_ROOT.parent.parent.parent
DEFAULT_SOURCES = SKILL_ROOT / "cfg" / "sources.yaml"


@dataclass(frozen=True)
class Source:
    repo_id: str
    revision: str
    local_dir: Path               # absolute
    repo_type: str = "dataset"
    ignore_patterns: tuple = ()

    def manifest_path(self) -> Path:
        return self.local_dir / ".fluxa" / f"manifest-{self.revision}.json"

    def is_ignored(self, path: str) -> bool:
        return any(fnmatch.fnmatch(path, pattern) for pattern in self.ignore_patterns)


def load_sources(path=DEFAULT_SOURCES):
    with open(path) as handle:
        cfg = yaml.safe_load(handle) or {}

    sources = []
    for entry in cfg.get("sources") or []:
        local_dir = Path(entry["local_dir"])
        if not local_dir.is_absolute():
            local_dir = REPO_ROOT / local_dir
        sources.append(Source(
            repo_id=entry["repo_id"],
            revision=str(entry["revision"]),
            local_dir=local_dir,
            repo_type=entry.get("repo_type", "dataset"),
            ignore_patterns=tuple(entry.get("ignore_patterns") or ()),
        ))
    return sources


def save_manifest(source, files):
    """Cache the repo listing {path: size}; written atomically."""
    path = source.manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_id": source.repo_id,
        "revision": source.revision,
        "files": dict(sorted(files.items())),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def load_manifest(source):
    """The cached repo listing {path: size}, or None if none has been made."""
    path = source.manifest_path()
    if not path.is_file():
        return None
    return json.loads(path.read_text())["files"]


def asset_of(path):
    """The asset a repo path belongs to: its top-level folder. None for files
    at the repo root, like README.md."""
    head, sep, _ = path.partition("/")
    return head if sep else None


def wanted_files(source, manifest, assets=None):
    """{path: size} the config wants: not ignored, and inside `assets` if given."""
    return {
        path: size for path, size in manifest.items()
        if not source.is_ignored(path) and (assets is None or asset_of(path) in assets)
    }


def missing_files(source, manifest, assets=None):
    """Wanted files that are absent, or present at a different size."""
    missing = {}
    for path, size in wanted_files(source, manifest, assets).items():
        try:
            on_disk = (source.local_dir / path).stat().st_size == size
        except FileNotFoundError:
            on_disk = False
        if not on_disk:
            missing[path] = size
    return missing
