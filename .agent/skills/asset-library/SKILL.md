---
name: asset-library
description: Download simulation-ready USD assets (NVIDIA SimReady on Hugging Face) and keep a local catalogue of their physics facts -- kind, mass, size, joints, collision, labels -- for finding objects to build custom training environments from. Use when a task names an object that isn't in Isaac Lab's built-in tasks ("lift the hammer", "open the fridge drawer"), when asked what assets are available, to preview the scene a request would spawn ("show me a mug next to a hammer"), or to download or refresh the asset library.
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
- The asset probe measures, in Isaac Sim, the few assets a task uses
  (rigid ones for now); its task-specific checks come with the task library.
- Not here: the env builder, a separate stage that uses this skill's search
  results and asset specs.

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
| `warnings` | `{code, message}` where the files disagree with themselves or look wrong; codes in `catalog.WARNING_CODES` |

`outputs/rejects.jsonl` lists folders that couldn't be read and why.

## Search
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/scripts/search_assets.py "coffee mug" \
  --kind rigid --max-mass 3 --max-min-side 0.08
```
Or `--request "train the franka to lift a coffee mug"` to parse the request
first and search each object it names. `--no-llm` for words only.

1. **Filter** by `Requirements` (kind, mass, size, blocking warning codes).
   For now the CLI flags set them; the task library will, from a task's open
   slots.
2. **Rank** by words: the query's head noun counts double; name and
   Wikidata-class words count fully, material labels half. Gemini can add
   other names for the same kind of object ("cup" for "mug"); one can stand
   in for a missing head noun at 0.6 of its weight, and they never add up.
3. **Pick**: Gemini can reorder the top 20 against the full request, using
   only asset_ids it was shown.
4. **Pool** for domain randomization: near-best matches, split train /
   holdout by a hash of the asset_id, so the split never changes. The chosen
   asset is always in train.

`search()` in `scripts/search_assets.py` is the library entry point.

## Scene preview: a request in, a picture of its scene out
For any request naming objects, show the user the scene before anything
trains and let them confirm it:
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/scripts/preview_scene.py \
  "train the franka to lift a coffee mug next to a hammer"
```
It parses the request (Gemini), searches each object across the whole
catalogue (Gemini expands the words and picks among the near-best matches,
told which object it's choosing for), probes the chosen rigid assets, then in
a headless Isaac Sim spawns the named robot (its Isaac Lab cfg from
`ROBOT_REGISTRY` in `common/task_parser.py`) with the objects in a row about
0.5 m in front of it, and renders three stills -- the whole scene, the objects
close up, and from above -- framed from the settled scene's actual bounds.
It prints, and writes, a report:
`outputs/previews/<time>-<request>/report.html` -- the stills, each object's
pick and why, its thumbnail, the probe's verdict and its randomization pool.
Open it (or the PNGs next to it) and show the user. Nothing trains.

No table yet: the ground stands in for the table top (robot base at z = 0,
as in workspace-exploration) until the task library supplies the task's own
scene. Articulated assets appear as static props (their physics isn't probed
yet). Optional `--kind/--max-mass/--max-side/--max-min-side` narrow the
search; `--no-llm` uses words only.

## Asset probe
What Isaac Sim does with an asset, for the assets a task will use, saved as
`outputs/asset_specs/<asset_id>.json` (format and rules: `scripts/asset_spec.py`):
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/scripts/asset_probe.py dishware_mug_a01 tool_hammer_a03
# or every pool member of a search:
#   search_assets.py "coffee mug" --kind rigid --json /isaac-sim/fluxa/mugs.json
#   asset_probe.py --from-search /isaac-sim/fluxa/mugs.json
```
Pause the stream first. Each asset is dropped upright at random yaws in 16
envs on a ground plane, with the collision shape it would train with:

| Measured | Becomes |
|---|---|
| convexity: mesh volume / hull volume | the collision shape when `--collision auto`: `convex_hull` at >= 0.9, else `convex_decomposition` |
| spawns and simulates | `spawn_failed` (blocking) |
| comes to rest | `does_not_settle` (blocking) |
| through or into the ground | `falls_through`, `sinks` (blocking) |
| slides, tips | `drifts`, `tips_over` (facts a task may care about) |
| PhysX mass vs catalogue | `mass_mismatch`; the spec's `mass.physx_kg` is what the env builder uses |

`usable` is false only for blocking problems. Rigid assets only for now;
others get `not_probed`. Task-specific checks (gripper fit, does a
decomposition keep a handle open) come with the task library.

Shared Isaac code: `isaac_spawn.py` spawns catalogue assets with their
settings applied (see below); `sim_runner.py` runs one Isaac Sim process per
measurement.

## SDF speed test
Every SimReady asset uses SDF collision. `scripts/sdf_speed_test.py` measures
what that costs at training scale: Isaac Lab's Franka lift task with its cube
swapped for a catalogue asset, under `cube` / `sdf` / `convex_decomposition` /
`convex_hull` at 256, 1024 and 4096 envs, one Isaac Sim process per run.
Pause the stream first (`pkill -STOP`, never kill it):
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/scripts/sdf_speed_test.py
```
Writes `outputs/sdf_speed_test.json` and prints a table. Its docstring lists
what the numbers do and don't cover.

To change a SimReady asset's collision or rigid-body settings in Isaac Lab,
its instanced prims must be de-instanced first: Isaac Lab's schema helpers
(`apply_nested`) skip instanced prims, and SimReady puts both rigid bodies and
colliders on them. `isaac_spawn.spawn_deinstanced` does that; the probe, the
speed test and the env builder all spawn through `isaac_spawn.rigid_object_cfg`.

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
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_search.py
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_asset_probe.py
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_preview_scene.py
```
Synthetic assets in /tmp; no download, GPU or network needed.
