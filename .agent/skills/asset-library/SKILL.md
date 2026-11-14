---
name: asset-library
description: Download simulation-ready USD assets (NVIDIA SimReady on Hugging Face) and keep a local catalogue of their physics facts -- kind, mass, size, joints, collision, labels -- for finding objects to build custom training environments from. Use when a task names an object that isn't in Isaac Lab's built-in tasks ("lift the hammer", "open the fridge drawer"), when asked what assets are available, or to download or refresh the asset library.
---

# asset-library

Gets 3D assets onto disk and records what each one is, so later stages can
pick objects for a custom environment without opening thousands of USD files.

```
cfg/sources.yaml --download_assets.py--> assets/simready/<asset>/   (+ .fluxa/manifest)
                 --build_catalog.py----> outputs/catalog.jsonl, outputs/rejects.jsonl
```

## Scope
- Source: `nvidia/simready-assets` (dataset), pinned in `cfg/sources.yaml`.
  The SimReady Central Space is deliberately not used: it is a hosted demo.
- The catalogue records what an asset's **files say**, read with OpenUSD
  without simulating. It shortlists assets; it does not promise one
  simulates well at 4096 envs. That is the asset probe's job (not built yet).
- Not here yet: search over the catalogue, the asset probe, the env builder.

## Setup
Everything runs **inside the container**; commands below are run from the
repo root on the host.

- Put a Hugging Face read token in `.env` as `HF_TOKEN=...` (a free account
  is enough; without one the anonymous rate limits are lower).
- The crawler needs OpenUSD's Python bindings. Isaac Sim's Python has `pxr`
  only inside Kit, so the Dockerfile installs `usd-core` to `/opt/usd-core`,
  outside site-packages where it could shadow Kit's. A container built before
  that line was added can get it without a rebuild:
  ```bash
  docker compose exec fluxa /isaac-sim/python.sh -m pip install \
    --target /opt/usd-core usd-core==26.11
  ```
- `assets/` must stay in both `.gitignore` and `.dockerignore` (the
  Dockerfile's `COPY .` would otherwise copy hundreds of GB into the image).

## Download
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/scripts/download_assets.py
```
`--dry-run` reports what's on disk vs. missing; `--assets <folder> ...` fetches
only those. Stopping and re-running is safe and cheap. Rate limits are waited
out, not fatal; the script's docstring says why it doesn't use
`snapshot_download`. A container started before `HF_TOKEN` was added to
`docker-compose.yml` doesn't have it: use `docker exec -it --env-file .env
fluxa-isaacsim-container ...` instead, or recreate the container.

## Catalogue
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/scripts/build_catalog.py
```
`--limit 20` for a quick look, `--assets <folder> ...`, `--rebuild`.
Incremental, and safe to run mid-download (unfinished folders are skipped).

Each line of `outputs/catalog.jsonl` is a `CatalogEntry` (field comments in
`scripts/catalog.py`). The fields later stages lean on:

| Field | Meaning |
|---|---|
| `kind` | `rigid` (1 body, no joints → `RigidObjectCfg`), `articulated` (a moving joint → `ArticulationCfg`), `static`, `compound` (nothing spawns it yet) |
| `variants` | variant selections the facts were read under -- pass the same to `UsdFileCfg.variants` |
| `mass_kg`, `mass_source` | authored masses summed (`scene`), else the publisher's metadata, else `null` |
| `size_m`, `bbox_min_m` | bounding box in metres; `bbox_min_m[2] == 0` means it rests on its origin |
| `joints` | type, bodies, axis, limits (`deg` / `m`), whether it has a drive |
| `colliders` | collision approximation counts -- nearly all SimReady assets use `sdf` |
| `tokens`, `labels` | search words from the name and Wikidata class; material labels |
| `warnings` | where the files disagree with themselves or look wrong |

`outputs/rejects.jsonl` lists folders that couldn't be read and why.

## Extending
- **Another publisher:** add an entry to `cfg/sources.yaml`. Each catalogue
  entry carries its `source` and `revision`.
- **A newer revision:** change `revision`, re-run both scripts.
- **A new catalogue field:** add it to `CatalogEntry` and `usd_facts.py`,
  bump `CRAWLER_VERSION` in `catalog.py`; the next build re-reads every asset.

## Tests
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_catalog.py
```
Synthetic assets in /tmp; no download, GPU or network needed.
