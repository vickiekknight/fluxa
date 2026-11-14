"""Download the asset sources in cfg/sources.yaml from Hugging Face, within
the free-tier rate limits.

Run inside the container, from the repo root on the host. The HF token comes
from HF_TOKEN in .env, which docker-compose.yml passes in:

    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/scripts/download_assets.py

    ... --dry-run                         # what is on disk vs. missing; downloads nothing
    ... --assets tool_hammer_a03 ...      # only these asset folders

Safe to stop and re-run at any point: files already on disk are skipped
without asking the Hub.

Why not snapshot_download. Downloading nvidia/simready-assets with it on
2026-11-05 went wrong three ways:
  1. With Xet on, every file costs an /api/ request for a Xet read token, and
     the free API quota is 1,000 requests per 5 minutes.
  2. When its first API call is rate limited, it returns the existing
     local_dir instead of raising, so the caller reports success having
     downloaded nothing.
  3. A restart checks every file with the Hub again, spending quota on files
     that are already here.
So instead: list the repo once and cache it (the manifest, see sources.py),
skip files already on disk by size, fetch the rest over /resolve/ with Xet off
(the Resolvers quota, 5,000 per 5 minutes), and on a 429 wait out the window
the RateLimit header names. Exits 0 only if every wanted file is on disk.
"""
import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Read when huggingface_hub is imported, so it must be set first. Off means
# file contents come from /resolve/ instead of a per-file Xet token from /api/.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.hf_api import RepoFile  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import (  # noqa: E402
    DEFAULT_SOURCES, asset_of, load_manifest, load_sources, missing_files,
    save_manifest, wanted_files,
)

# Used when a 429 carries no RateLimit header: the quota window is 5 minutes.
DEFAULT_WAIT_S = 300
# Files per progress line. A 429 inside a batch re-queues only the files it hit.
BATCH_SIZE = 200
# Other failures (dropped connections, timeouts) are retried this many times
# per file before the file is reported as failed.
MAX_ATTEMPTS = 3


def _now():
    return time.strftime("%H:%M:%S")


def _rate_limited_response(err):
    """The HTTP response of a 429 anywhere in err's cause chain, else None.

    hf_hub_download wraps a rate-limited metadata (HEAD) request in
    LocalEntryNotFoundError with the 429 only as its __cause__, so checking
    the outer exception alone would miss those.
    """
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        response = getattr(err, "response", None)
        if response is not None and getattr(response, "status_code", None) == 429:
            return response
        err = err.__cause__ or err.__context__
    return None


def _wait_seconds(response):
    """Seconds until the quota window resets, from `RateLimit: ...;t=<s>`."""
    match = re.search(r"\bt=(\d+)", response.headers.get("RateLimit", ""))
    return (int(match.group(1)) if match else DEFAULT_WAIT_S) + 5


def _wait(seconds, doing):
    print(f"{_now()} rate limited while {doing}; waiting {seconds}s for the "
          f"quota window to reset", flush=True)
    time.sleep(seconds)


def list_repo(api, source):
    """Every file in the repo at the pinned revision, as {path: size}.

    A 429 restarts the whole listing after the wait: the paginated iterator
    cannot resume part-way.
    """
    while True:
        try:
            return {
                entry.path: entry.size
                for entry in api.list_repo_tree(
                    source.repo_id, recursive=True, revision=source.revision,
                    repo_type=source.repo_type)
                if isinstance(entry, RepoFile)
            }
        except Exception as err:
            response = _rate_limited_response(err)
            if response is None:
                raise
            _wait(_wait_seconds(response), "listing the repo")


def _fetch(source, path):
    hf_hub_download(
        repo_id=source.repo_id, filename=path, repo_type=source.repo_type,
        revision=source.revision, local_dir=source.local_dir)


def download(source, files, workers):
    """Fetch {path: size}. Returns {path: last error} for files that failed
    MAX_ATTEMPTS times; rate-limited files are retried without limit."""
    queue = sorted(files.items())
    total, total_bytes = len(queue), sum(files.values())
    done = done_bytes = 0
    attempts, failed = {}, {}

    while queue:
        batch, queue = queue[:BATCH_SIZE], queue[BATCH_SIZE:]
        requeue, wait = [], 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_fetch, source, path): (path, size) for path, size in batch}
            for future in as_completed(futures):
                path, size = futures[future]
                try:
                    future.result()
                except Exception as err:
                    response = _rate_limited_response(err)
                    if response is not None:
                        requeue.append((path, size))
                        wait = max(wait, _wait_seconds(response))
                        continue
                    attempts[path] = attempts.get(path, 0) + 1
                    if attempts[path] < MAX_ATTEMPTS:
                        requeue.append((path, size))
                    else:
                        failed[path] = repr(err)
                    continue
                done += 1
                done_bytes += size

        print(f"{_now()} {done}/{total} files, {done_bytes / 1e9:.1f}/{total_bytes / 1e9:.1f} GB"
              + (f", {len(failed)} failed" if failed else ""), flush=True)
        queue = requeue + queue
        if wait:
            _wait(wait, "downloading")
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--assets", nargs="+", help="only these asset folders")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what is on disk and what is missing; download nothing")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refresh-listing", action="store_true",
                        help="list the repo again instead of using the cached manifest")
    args = parser.parse_args(argv)

    api = HfApi()
    complete = True
    for source in load_sources(args.sources):
        print(f"== {source.repo_id} @ {source.revision[:12]} -> {source.local_dir}", flush=True)
        manifest = None if args.refresh_listing else load_manifest(source)
        if manifest is None:
            print(f"{_now()} listing the repo (cached afterwards)", flush=True)
            manifest = list_repo(api, source)
            save_manifest(source, manifest)

        assets = set(args.assets) if args.assets else None
        if assets:
            unknown = assets - {asset_of(path) for path in manifest}
            if unknown:
                print(f"not in {source.repo_id}: {', '.join(sorted(unknown))}")
                complete = False

        wanted = wanted_files(source, manifest, assets)
        missing = missing_files(source, manifest, assets)
        incomplete_assets = {asset_of(path) for path in missing} - {None}
        print(f"{len(wanted) - len(missing)}/{len(wanted)} wanted files on disk; "
              f"{len(missing)} to fetch ({sum(missing.values()) / 1e9:.1f} GB) "
              f"across {len(incomplete_assets)} asset folders", flush=True)
        if args.dry_run or not missing:
            complete = complete and not missing
            continue

        failed = download(source, missing, args.workers)
        still_missing = missing_files(source, manifest, assets)
        if still_missing:
            complete = False
            print(f"INCOMPLETE: {len(still_missing)} files still missing")
            for path in sorted(still_missing)[:10]:
                print(f"  {path}  {failed.get(path, '')}")
        else:
            print(f"complete: all {len(wanted)} wanted files on disk")

    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
