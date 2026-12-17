"""Download the robot asset sources in cfg/sources.yaml into assets/newton/.

Run inside the container, from the repo root on the host:

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/scripts/download_robots.py

    ... --dry-run                             # check on-disk vs missing; downloads nothing
    ... --assets seeed_rebot_devarm ...       # fetch only specific top-level folders

Uses a bare git cache under `<local_dir>/.fluxa/git` pinned to the exact commit
SHA in `cfg/sources.yaml`:
  - avoids GitHub REST API's 60 req/hour unauthenticated limit
  - transfers compressed git packfiles with SHA verification
  - keeps `<local_dir>` clean (only asset folders + `.fluxa/manifest-<sha>.json`)
  - safe to interrupt and re-run: files already on disk at their manifest size
    are skipped without network traffic.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import (  # noqa: E402
    DEFAULT_SOURCES,
    Source,
    asset_of,
    load_manifest,
    load_sources,
    missing_files,
    safe_join,
    save_manifest,
    wanted_files,
)

GIT_BIN = shutil.which("git") or "/usr/bin/git"
CHECKOUT_BATCH = 100


def _git(source: Source, args: list[str], *, capture: bool = False) -> str:
    git_dir = source.git_dir()
    git_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [GIT_BIN, f"--git-dir={git_dir}", *args]
    res = subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    return res.stdout if capture else ""


def _ensure_commit_metadata(source: Source, *, blobless: bool) -> None:
    """Initialize `.fluxa/git` if needed and fetch the pinned commit tree."""
    git_dir = source.git_dir()
    if not (git_dir / "HEAD").is_file():
        git_dir.mkdir(parents=True, exist_ok=True)
        _git(source, ["init", "--bare", "--quiet"], capture=True)

    # Check if the commit object is already present locally.
    probe = subprocess.run(
        [GIT_BIN, f"--git-dir={git_dir}", "cat-file", "-e", f"{source.revision}^{{tree}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode == 0:
        return

    fetch_args = ["fetch", "--depth=1"]
    if blobless:
        fetch_args.append("--filter=blob:none")
    fetch_args.extend([source.remote_url(), source.revision])
    print(f"Fetching commit metadata {source.repo_id}@{source.revision[:10]} ...", flush=True)
    _git(source, fetch_args)


def list_repo_via_git(source: Source, *, blobless: bool = True) -> dict[str, int]:
    """Return `{rel_path: size_bytes}` for every blob in the pinned commit."""
    _ensure_commit_metadata(source, blobless=blobless)
    out = _git(source, ["ls-tree", "-r", "-l", "-z", source.revision], capture=True)
    files: dict[str, int] = {}
    for entry in out.split("\0"):
        if not entry:
            continue
        meta, sep, rel_path = entry.partition("\t")
        if not sep:
            continue
        parts = meta.split()
        if len(parts) < 4 or parts[1] != "blob":
            continue
        size = int(parts[3])
        safe_join(source.local_dir, rel_path)
        files[rel_path] = size
    return files


def checkout_files(source: Source, paths: list[str]) -> None:
    """Materialize `paths` from `source.revision` into `source.local_dir`."""
    if not paths:
        return
    for rel_path in paths:
        safe_join(source.local_dir, rel_path)

    # If the bare cache was fetched blobless (`--dry-run` or partial `--assets`)
    # and we now want the full repo, fetch all blobs in one packfile rather than
    # lazy-fetching hundreds of individual blobs.
    _ensure_commit_metadata(source, blobless=len(paths) < 200)
    if len(paths) >= 200:
        # Ensure full pack for the pinned commit is local in one shot.
        _git(source, ["fetch", "--depth=1", source.remote_url(), source.revision])

    work_tree = source.local_dir
    work_tree.mkdir(parents=True, exist_ok=True)
    total = len(paths)
    for start in range(0, total, CHECKOUT_BATCH):
        batch = paths[start:start + CHECKOUT_BATCH]
        subprocess.run(
            [
                GIT_BIN,
                f"--git-dir={source.git_dir()}",
                f"--work-tree={work_tree}",
                "checkout",
                "--force",
                source.revision,
                "--",
                *batch,
            ],
            check=True,
        )
        done = min(start + len(batch), total)
        print(f"  checked out {done}/{total} files", flush=True)


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def sync_source(source: Source, *, assets=None, dry_run: bool = False) -> int:
    started = time.time()
    manifest = load_manifest(source)
    if manifest is None:
        manifest = list_repo_via_git(source, blobless=dry_run or assets is not None)
        save_manifest(source, manifest)

    wanted = wanted_files(source, manifest, assets=assets)
    missing = missing_files(source, manifest, assets=assets)
    folders = sorted({asset_of(p) for p in wanted if asset_of(p)})

    print(
        f"{source.repo_id} @ {source.revision[:10]} -> {source.local_dir}\n"
        f"  folders: {len(folders)} | wanted: {len(wanted)} files ({_fmt_mb(sum(wanted.values()))}) | "
        f"missing: {len(missing)} files ({_fmt_mb(sum(missing.values()))})",
        flush=True,
    )

    if dry_run or not missing:
        return 0

    checkout_files(source, sorted(missing))
    still_missing = missing_files(source, manifest, assets=assets)
    elapsed = time.time() - started
    if still_missing:
        print(
            f"ERROR: {len(still_missing)} files still missing or size-mismatched after checkout!",
            file=sys.stderr,
        )
        return 1

    print(f"Done in {elapsed:.1f}s — all {len(wanted)} files verified on disk.", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES), help="Path to cfg/sources.yaml")
    parser.add_argument("--assets", nargs="+", default=None, help="Only fetch these top-level asset folders")
    parser.add_argument("--dry-run", action="store_true", help="Report missing files without downloading")
    args = parser.parse_args(argv)

    rc = 0
    for source in load_sources(args.sources):
        rc |= sync_source(source, assets=args.assets, dry_run=args.dry_run)
    return rc


if __name__ == "__main__":
    sys.exit(main())
