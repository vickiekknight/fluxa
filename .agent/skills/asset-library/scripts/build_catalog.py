"""Build the asset catalogue: one line of facts per downloaded asset, in
outputs/catalog.jsonl (format: catalog.py's CatalogEntry).

Run inside the container, from the repo root on the host:

    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/scripts/build_catalog.py

    ... --limit 20                       # first 20 asset folders, to check the output
    ... --assets bin_waste_a01 ...       # only these
    ... --rebuild                        # read every asset again, not just new/changed ones

Re-runs are incremental: an asset is read again only if its package_hash, the
source revision or CRAWLER_VERSION changed. Rejects are never cached, so a
folder rejected while it was still downloading is tried again next run.

Safe to run while download_assets.py is going: with a manifest, a folder is
read only once every file listed for it is on disk. Without one (downloaded
some other way), a folder missing a layer has composition errors and is
rejected instead.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import (  # noqa: E402
    CRAWLER_VERSION, DEFAULT_CATALOG, CatalogEntry, classify, read_jsonl,
    to_row, tokens_for, write_jsonl,
)
from sources import (  # noqa: E402
    DEFAULT_SOURCES, REPO_ROOT, asset_of, load_manifest, load_sources, missing_files,
)
from usd_facts import open_asset, read_facts, simready_metadata  # noqa: E402

PACKAGE_MARKER = "com.nvidia.simready.packaging.json"
ROOT_USDS = Path(".metadata") / "com.nvidia.simready.root_usds.json"


def _repo_relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _package_hash(asset_dir):
    marker = asset_dir / PACKAGE_MARKER
    if not marker.is_file():
        return None
    return (json.loads(marker.read_text()).get("package_hash") or {}).get("sha256")


def _root_usd(asset_dir):
    """The asset's one root USD, from its root_usds listing (else the only
    USD in simready_usd/)."""
    listing = asset_dir / ROOT_USDS
    if listing.is_file():
        entries = json.loads(listing.read_text()).get("entries") or []
    else:
        entries = [str(p.relative_to(asset_dir)) for p in sorted((asset_dir / "simready_usd").glob("*.usd*"))]
    if len(entries) != 1:
        raise ValueError(f"expected one root USD, found {len(entries)}: {entries}")
    path = asset_dir / entries[0]
    if not path.is_file():
        raise FileNotFoundError(f"root USD {entries[0]} is not on disk")
    return path


def crawl(source, asset_dir):
    """Read one asset folder. Returns (row dict, None) or (None, reject reason)."""
    marker = asset_dir / PACKAGE_MARKER
    if not marker.is_file():
        return None, f"no {PACKAGE_MARKER}: not a SimReady package"
    package = json.loads(marker.read_text())

    try:
        root_usd = _root_usd(asset_dir)
        stage, variants = open_asset(root_usd)
        errors = stage.GetCompositionErrors()
        if errors:
            return None, (f"{len(errors)} composition error(s), first: {errors[0]} "
                          f"(an unfinished download looks like this)")
        facts = read_facts(stage)
        meta = simready_metadata(stage)
    except Exception as err:          # one malformed asset must not stop the crawl
        return None, f"{type(err).__name__}: {err}"

    validation = meta.get("validation")
    thumbnail = asset_dir / "simready_usd" / ".thumbs" / "256x256" / f"{root_usd.name}.png"
    entry = CatalogEntry(
        asset_id=asset_dir.name,
        source=source.repo_id,
        revision=source.revision,
        package_hash=(package.get("package_hash") or {}).get("sha256"),
        crawler_version=CRAWLER_VERSION,
        root_usd=_repo_relative(root_usd),
        variants=variants,
        kind=classify(facts["rigid_bodies"], facts["joints"]),
        tokens=tokens_for(asset_dir.name, facts["labels"]),
        license=package.get("license") or meta.get("asset_license"),
        profile=validation.get("profile") if hasattr(validation, "get") else None,
        has_textures=any((asset_dir / "simready_usd" / "Textures").glob("*.png")),
        thumbnail=_repo_relative(thumbnail) if thumbnail.is_file() else None,
        **facts,
    )
    return to_row(entry), None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--out-dir", default=str(DEFAULT_CATALOG.parent),
                        help="where catalog.jsonl and rejects.jsonl go")
    parser.add_argument("--assets", nargs="+", help="only these asset folders")
    parser.add_argument("--limit", type=int, help="only the first N asset folders")
    parser.add_argument("--rebuild", action="store_true", help="ignore cached entries")
    args = parser.parse_args(argv)

    started = time.time()
    out_dir = Path(args.out_dir)
    catalog_path, rejects_path = out_dir / "catalog.jsonl", out_dir / "rejects.jsonl"
    sources = load_sources(args.sources)
    previous = {(row["source"], row["asset_id"]): row for row in read_jsonl(catalog_path)}

    # A partial run (--assets/--limit) keeps every entry it doesn't look at. A
    # full run starts each source empty, so assets deleted from disk drop out.
    partial = bool(args.assets or args.limit)
    crawled = {source.repo_id for source in sources}
    rows = {key: row for key, row in previous.items() if partial or key[0] not in crawled}
    rejects, counts = [], Counter()

    for source in sources:
        if not source.local_dir.is_dir():
            print(f"skipping {source.repo_id}: {source.local_dir} does not exist")
            continue
        manifest = load_manifest(source)
        downloading = {asset_of(p) for p in missing_files(source, manifest)} if manifest else set()

        asset_dirs = sorted(d for d in source.local_dir.iterdir()
                            if d.is_dir() and not d.name.startswith("."))
        if args.assets:
            asset_dirs = [d for d in asset_dirs if d.name in set(args.assets)]
        if args.limit:
            asset_dirs = asset_dirs[:args.limit]

        for n, asset_dir in enumerate(asset_dirs, 1):
            key = (source.repo_id, asset_dir.name)
            old = previous.get(key)
            if asset_dir.name in downloading:
                counts["still downloading"] += 1
                if old:
                    rows[key] = old            # keep the last good read until it finishes
                continue

            package_hash = _package_hash(asset_dir)
            if (old and not args.rebuild and package_hash is not None
                    and old.get("package_hash") == package_hash
                    and old.get("revision") == source.revision
                    and old.get("crawler_version") == CRAWLER_VERSION):
                rows[key] = old
                counts["unchanged"] += 1
                continue

            row, reason = crawl(source, asset_dir)
            if row is None:
                rows.pop(key, None)
                rejects.append({"source": source.repo_id, "asset_id": asset_dir.name, "reason": reason})
                counts["rejected"] += 1
            else:
                rows[key] = row
                counts["read"] += 1
            if n % 100 == 0:
                print(f"  {n}/{len(asset_dirs)} folders ({time.time() - started:.0f}s)", flush=True)

    ordered = [rows[key] for key in sorted(rows)]
    write_jsonl(catalog_path, ordered)
    write_jsonl(rejects_path, rejects)

    kinds = Counter(row["kind"] for row in ordered)
    print(f"catalogue: {len(ordered)} assets -> {catalog_path}")
    print("  this run: " + ", ".join(f"{name} {counts[name]}" for name in
                                     ("read", "unchanged", "still downloading", "rejected")))
    print("  kinds: " + ", ".join(f"{kind} {kinds[kind]}" for kind in sorted(kinds)))
    codes = Counter(warning["code"] for row in ordered for warning in row["warnings"])
    print(f"  with warnings: {sum(bool(row['warnings']) for row in ordered)} assets"
          + (" (" + ", ".join(f"{code} {n}" for code, n in codes.most_common()) + ")" if codes else ""))
    if rejects:
        print(f"  rejects: {rejects_path}")
    print(f"  {time.time() - started:.1f}s")
    return counts


if __name__ == "__main__":
    main()
