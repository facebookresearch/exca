# Changelog

## [Unreleased]

## 0.6.2 - 26-11-30

### Other

- `ContiguousMemmap`: faster loading and fewer open files when reading many cache files. [#360]
- `CacheDict`/`steps`: registry databases (`inflight.db`, `errors.db`) follow the process umask, so they can be group-writable. [#366]
- `ConfDict`: merging patches first gives the same result as applying them one by one, a pending move applies once its anchor arrives, a replace applies on any existing key, `setdefault` takes dotted keys, and array values no longer raise. [#376]
- `steps`: a backend can hand its claimed tasks to an external runner; failures are read back from the cache. [#356]
- `steps`: a claim whose Slurm job `sacct` does not know expires after the claim timeout instead of blocking forever. [#362]
- `Auto`: tuples are loaded and deleted recursively, like lists. [#365]
- `MapInfra`: iterator inputs no longer crash on submitit clusters, and caches without folder no longer slow down quadratically with the number of items. [#370]
- `Func`: lambdas and local functions raise at construction instead of silently sharing one cache. [#371]
- `LookupHandle.job()` returns the local job of an item while it runs. [#377]

## 0.6.1 - 26-11-16

### Breaking

- `set`/`frozenset` config fields are sorted in uids (were process-dependent); uids of such configs may change. [#343]

### Other

- `steps`: added `Step._run_context()` for execution metadata and per-item working folders. [#345]
- `steps`: `LocalProcess`, `Slurm` and `Auto` accept `workdir` to run jobs from a copied code snapshot. [#350]
- `ContiguousMemmap`: much lower memory use when reading many cache files (e.g. `DataLoader` workers). [#347]
- `workdir`: packages installed in a virtual environment are no longer mistaken for editable ones. [#357]

## 0.6.0 - 26-10-07

### Breaking

- Cache files follow the process umask instead of being forced to `0o777`; `permissions` options were removed. For shared caches, call `exca.utils.setup_shared_folder(folder)` once on the cache root; without default ACL support, also set `umask 002`. [#324, #332]
- `CacheDict`: deletions require a `write()` context (like writes). [#326]
- Removed deprecated compatibility paths: `DumperLoader`, legacy handler classes, legacy `Auto` (`optimized`/`pickled`), `torch.save` tensor entries, and implicit `Auto` pickle fallback (use `AutoPickle`). [#331]
- `DumpContext.shared_file`: content suffixes must start with `.`. [#326]
- `steps`: `Parallel` cannot be a `Chain` step; call it directly. [#328, #329]
- `steps`: submitit and pool backends return from `run_many` once jobs are submitted; results and job errors come when iterating. [#340, #341]

### Other

- `DiscriminatedModel`: optimized look-up. [#313]
- `steps`: fixed nested infra claim deadlock. [#323]
- `steps`: all backends now claim items in the inflight registry, deduplicating cached dispatches made inside workers. [#330]
- `steps`: defer item UID computation until cache/backend addressing. [#338]

## 0.5.29 - 26-07-28

- `ConfDict`: added `ConfDict` operations `ConfDict.ops.DELETE`, `ConfDict.ops.BEFORE`, and `ConfDict.ops.AFTER`; `ConfDict.ops.REPLACE` replaces `ConfDict.OVERRIDE`. [#310]
- Config YAML dumps now preserve key order; cache uid checks tolerate key-order-only `uid.yaml` changes for compatibility. [#310]
- `ConfDict`: `pop`/`del` no longer prune emptied parent mappings; an empty mapping is a value like any other. [#311]

## 0.5.28 - 26-07-20

- `steps`: reduced `run_many` overhead by reusing warm cache-backed carriers in composed chains and fusing consecutive inline per-item steps. [#306, #307]
- Improved cache/config write robustness under concurrent/shared-filesystem access. [#303, #305]

## 0.5.27 - 26-06-24

- Infra reprs now only display fields that differ from their default value. [#289]
- `steps`: `Parallel` primitive — run a fixed set of step variants over one shared item set under a single backend dispatch, each variant caching under its own identity. [#280]
- `steps`: threadpool and processpool backends now stream their output for efficient consumption [#302]
- `steps`: `Scatter` primitive — fan each input into N branches, run a body Step per branch, gather (N->NxM->N). [#282]
- `steps`: update experimental batch execution API to `step.run_many([v1, v2, ...])`. [#275]

## 0.5.26 - 26-06-03

- `steps`: experimental batch execution via `Items`. `step.run(Items([v1, v2, ...]))` processes multiple inputs sharing per-step caches. `_run_batch` hook for vectorised compute. [#248]
- `steps`: `Step.forward()` and `Step._forward()` removed (were deprecated). Use `run()` and `_run()` instead. [#252]
- `steps`: `Backend.cache_type` field removed (was deprecated in 0.5.23). Use `CACHE_TYPE` ClassVar on the Step subclass. [#256]

## 0.5.25 - 26-05-11

- `steps`: `Step.lookup()` returns a `LookupHandle` for inspecting, retrieving, or clearing cached results. `with_input()` removed; `clear_cache()` deprecated. [#245]
- `steps`: force mode propagates to downstream steps. [#246]
- `steps`: `Step.item_uid()` hook for custom cache keys; force mode is one-shot even on error (bug fix). [#247]
- `steps`: off-process dispatch without a cached upstream raises at construction. [#239]

## 0.5.23 - 26-04-28

- `steps`: `Step` cache serialization is now declared via `CACHE_TYPE` ClassVar on the subclass; setting `Backend.cache_type` is deprecated.

## 0.5.20

### Changed
- Replaced `JobChecker` with SQLite-based advisory registry for tracking inflight jobs.

### Fixed
- `ContiguousMemmap` read failure after fork due to stale file descriptors.

## 0.5.19

### Changed
- Reduced per-call overhead on cached MapInfra/TaskInfra paths by ~76% via ephemeral `_state` dataclass bypassing pydantic's `__getattr__`.

## 0.5.18

### Changed
- Python 3.11+ support only (dropped 3.10).
- `Chain` subclasses auto-register on their nearest `Step` ancestor for list/dict-to-chain coercion.

### Added
- `DiscriminatedModel` self-discriminates on instantiation: `Base(type="Child")` returns a `Child` instance.
- `steps`: dict-of-steps auto-converts to `Chain` with named steps (e.g. `step: Step = {"load": {"type": "LoadData"}, "train": {"type": "Train"}}`).
- `ContiguousMemmapArray` cache type: reads arrays via file I/O instead of memmap page faults, keeping RSS flat and reducing read overhead.
- `DumpOptions.replace`: remap handler names at dump and load time (e.g. swap in a custom handler without re-dumping).

### Fixed
- `DiscriminatedModel` crash during infra dump when `_obj` is unbound.
- Explicit error message when applying ufuncs to `ContiguousMemmap`.

## 0.5.15

### Added
- `steps`: `helpers.Func` step wrapping plain functions via `ImportString` (API in progress).
- `steps`: `_resolve_step()` for steps that decompose into chains internally.

### Changed
- `steps`: `force` mode now propagates to all downstream steps in a chain.

## 0.5.14

### Changed
- `steps`: Renamed `Step._forward()` → `Step._run()` and
  `Step.forward()` → `Step.run()` for clearer naming.

### Deprecated and backward compatible
- `Step._forward()` override: still works but emits `DeprecationWarning`;
  override `_run()` instead.
- `Step.forward()` / `Chain.forward()` calls: still work but emit
  `DeprecationWarning`; use `run()` instead.

## 0.5.0 -> 0.5.13

### Added
- `DumpContext` serialization system with `@DumpContext.register` protocol,
  replacing internal `DumperLoader` for writes (#182–#185).
  See `docs/infra/serialization.md`.
- `Auto` handler: recursive dict/list walker dispatching to type-specific
  handlers, with `Json` as the default backend. Replaces `DataDict` (#186).
- `steps` module (**experimental, API will change**): `Step` API for
  cacheable computation pipelines (#161, #170).

### Changed
- Cache data files now live in a `data/` subdirectory (#187).
- Default serialization for unregistered types is `Json` instead of `Pickle`.
- Orphaned JSONL/data files are automatically cleaned up (#176).

### Deprecated and backward compatible (removal planned for 0.6.0)
- `CacheDict.writer()` → use `CacheDict.write()`.
- `CacheDictWriter` → use `CacheDict` directly.
- `Auto` pickle fallback → use `cache_type="AutoPickle"` explicitly.
- `DumperLoader` subclassing → use `@DumpContext.register`.
- Old JSONL format (with `metadata=` header), old `DataDict` format,
  old flat file layout, and third-party `DumperLoader` subclasses are
  still supported.

