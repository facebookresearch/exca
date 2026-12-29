# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Disk, RAM caches
"""

import contextlib
import dataclasses
import logging
import os
import shutil
import threading
import time
import typing as tp
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson

from exca import utils

from .dumpcontext import DumpContext

X = tp.TypeVar("X")

logger = logging.getLogger(__name__)
LAST_USE_NAME = ".exca-last-use"


def _record_use(folder: Path) -> None:
    # fixed width: pwrite at 0 refreshes in place, never truncating
    try:
        fd = os.open(folder / LAST_USE_NAME, os.O_WRONLY | os.O_CREAT, 0o666)
        try:
            os.pwrite(fd, f"{time.time_ns():020d}\n".encode(), 0)
        finally:
            os.close(fd)
    except OSError:
        logger.debug("Failed to record use of %s", folder, exc_info=True)


@dataclasses.dataclass
class DumpInfo:
    """Structure for keeping track of metadata/how to read data.
    content always contains '#type' for dispatch."""

    jsonl: Path
    content: dict[str, tp.Any]


class _Index:
    """Entries of a cache folder, as last read from its info files.

    Each writer appends to its own info file, so concurrent writes of the same key
    produce several entries. Whichever file comes last in iterdir() order wins
    (non-deterministic).
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.entries: dict[str, DumpInfo] = {}
        self.readers: dict[str, JsonlReader] = {}
        self.modified = -1.0  # mtime of the folder when last read
        self._used: set[Path] = set()  # one per writer, not per key
        self._local = threading.local()  # per-thread freeze

    def __contains__(self, key: str) -> bool:
        if key not in self.entries:
            self.refresh()
        return key in self.entries

    def _readings(self) -> int:
        return max((r.readings for r in self.readers.values()), default=0)

    @contextlib.contextmanager
    def frozen(self) -> tp.Iterator[None]:
        """At most one more reading of the files in this thread."""
        previous = getattr(self._local, "max_readings", float("inf"))
        self._local.max_readings = min(previous, self._readings())
        try:
            yield
        finally:
            self._local.max_readings = previous

    def refresh(self) -> None:
        """Read the info files again if the folder changed."""
        if self._readings() > getattr(self._local, "max_readings", float("inf")):
            return
        try:
            modified = self.folder.lstat().st_mtime
        except FileNotFoundError:
            return
        if modified == self.modified:
            return
        self.modified = modified
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as executor:
            futures = []
            for fp in self.folder.iterdir():  # submit as files are discovered
                if fp.name.endswith(DumpContext.INFO_SUFFIX):
                    reader = self.readers.setdefault(fp.name, JsonlReader(fp))
                    futures.append(executor.submit(reader.read))
            for future in futures:
                self.entries.update(future.result())

    def remove(self, keys: set[str], opened: str | None) -> list[tp.Any]:
        """Blank all the entries of ``keys``, and return their contents. Files left
        without entries are removed with their data, except those with prefix ``opened``.

        Entries are looked up in the files: other processes may have added some, or
        replaced the files, since they were last read."""
        contents = []
        for fp in list(self.folder.iterdir()):
            if not fp.name.endswith(DumpContext.INFO_SUFFIX):
                continue
            try:
                f = fp.open("rb+")
            except FileNotFoundError:
                continue
            except PermissionError:
                logger.warning("Cannot edit %s: deleted keys may remain in it", fp)
                continue
            with f:
                end, empty = 0, True
                for line in f:
                    start, end = end, end + len(line)
                    if line[:1] == b" ":
                        continue  # already blank
                    try:
                        info = orjson.loads(line)
                    except orjson.JSONDecodeError:  # being written
                        info = {}
                    if info.get("#key") in keys:
                        # ignored by readers as soon as its first byte is blank
                        os.pwrite(f.fileno(), b" " * (len(line) - 1), start)
                        contents.append(info)
                    else:
                        empty = False
            prefix = fp.name.removesuffix(DumpContext.INFO_SUFFIX)
            if end and empty and prefix != opened:
                data = (self.folder / DumpContext.DATA_DIR).glob(f"{prefix}.*")
                for path in [*self.folder.glob(f"{prefix}.*"), *data, fp]:
                    with utils.fast_unlink(path, missing_ok=True):
                        pass
                self.readers.pop(fp.name, None)
        return contents

    def record_use(self, jsonl: Path) -> None:
        if jsonl in self._used:
            return
        if not self._used:  # record is per folder, stamps per index
            _record_use(self.folder)
        self._used.add(jsonl)  # index + payloads: one batch
        utils.best_effort_utime(jsonl, keep_mtime=True)


class CacheDict(tp.Generic[X]):
    """Dictionary-like object that caches and loads data on disk and ram.

    Parameters
    ----------
    folder: optional Path or str
        Path to directory for dumping/loading the cache on disk
    keep_in_ram: bool
        if True, adds a cache in RAM of the data once loaded (similar to LRU cache)
    cache_type: str or None
        name of the serialization handler to use. Available options include:
          - :code:`"NumpyArray"`: one .npy file for each array, loaded in ram
          - :code:`"MemmapArray"`: multiple arrays per worker file, loaded as
            memmaps. :code:`EXCA_MEMMAP_ARRAY_FILE_MAX_CACHE` limits cached files.
          - :code:`"TorchTensor"`: tensors stored through the memmap array format
          - :code:`"PandasDataFrame"`: one .csv file per pandas dataframe
          - :code:`"ParquetPandasDataFrame"`: one .parquet file per dataframe
          - :code:`"Auto"`: nested values dispatched to type-specific handlers
          - :code:`"Pickle"`: one pickle file per value
        If `None`, the type is deduced automatically, with `Json` used for
        JSON-compatible values.
        Loading is handled using the cache_type specified in info files.

    Usage
    -----
    .. code-block:: python

        mydict = CacheDict(folder, keep_in_ram=True)
        mydict.keys()  # empty if folder was empty
        with mydict.write():
            mydict["whatever"] = np.array([0, 1])
        # stored in both memory cache, and disk :)
        mydict2 = CacheDict(folder, keep_in_ram=True)
        # since mydict and mydict2 share the same folder, the
        # key "whatever" will be in mydict2
        assert "whatever" in mydict2

    Note
    ----
    - Dicts write to .jsonl files to hold keys and how to read the
      corresponding item. Different threads write to different jsonl
      files to avoid interferences.
    - checking repeatedly for content can be slow if unavailable, as
      this will repeatedly reload all jsonl files
    - ``pickle`` and ``copy.deepcopy`` return a fresh view with empty RAM cache.
    """

    def __init__(
        self,
        folder: Path | str | None,
        keep_in_ram: bool = False,
        cache_type: None | str = None,
    ) -> None:
        self.folder = None if folder is None else Path(folder)
        self.cache_type = cache_type
        self._keep_in_ram = keep_in_ram
        if self.folder is None and not keep_in_ram:
            raise ValueError("At least folder or keep_in_ram should be activated")
        self._ram_data: dict[str, X] = {}
        self._index: _Index | None = None
        self._dumper: DumpContext | None = None  # load/delete (writes: _write_ctx)
        if self.folder is not None:
            self._index = _Index(self.folder)
            self._dumper = DumpContext(self.folder)
        self._local = threading.local()  # per-thread write context

    def __repr__(self) -> str:
        name = self.__class__.__name__
        keep_in_ram = self._keep_in_ram
        return f"{name}({self.folder},{keep_in_ram=})"

    # View, not value: pickle / deepcopy give a fresh view; `_ram_data`
    # is dropped (would silently ship potentially-large data cross-process).
    def __reduce__(self) -> tp.Any:
        return (
            self.__class__,
            (self.folder, self._keep_in_ram, self.cache_type),
        )

    def clear(self) -> None:
        self._ram_data.clear()
        if self.folder is None:
            return
        self._index = _Index(self.folder)
        if not self.folder.exists():
            return
        # let's remove content but not the folder to keep same permissions
        for sub in self.folder.iterdir():
            if sub.is_dir():
                shutil.rmtree(sub)
            else:
                sub.unlink()

    def __bool__(self) -> bool:
        return len(self) > 0  # triggers key check

    def __len__(self) -> int:
        return len(list(self.keys()))  # inefficient, but correct

    def keys(self) -> tp.Iterator[str]:
        """Returns the keys in the dictionary
        (triggers a cache folder reading if folder is not None)"""
        keys = set(self._ram_data)
        if self._index is not None:
            self._index.refresh()
            keys.update(self._index.entries)
        return iter(keys - self._deleted)

    def values(self) -> tp.Iterable[X]:
        for key in self:
            yield self[key]

    def __iter__(self) -> tp.Iterator[str]:
        return self.keys()

    def items(self) -> tp.Iterator[tuple[str, X]]:
        for key in self:
            yield key, self[key]

    def __getitem__(self, key: str) -> X:
        if key not in self:
            raise KeyError(key)
        if key in self._ram_data:
            return self._ram_data[key]
        assert self._index is not None and self._dumper is not None
        info = self._index.entries[key]
        self._index.record_use(info.jsonl)
        loaded = self._dumper.load(info.content)
        if self._keep_in_ram:
            self._ram_data[key] = loaded
        return loaded  # type: ignore

    # Thread-local write context: each thread gets its own DumpContext
    # (and thus its own JSONL file), enabling concurrent writers.
    @property
    def _write_ctx(self) -> DumpContext | None:
        return getattr(self._local, "write_ctx", None)

    @_write_ctx.setter
    def _write_ctx(self, value: DumpContext | None) -> None:
        self._local.write_ctx = value

    @property
    def _deleted(self) -> set[str]:
        """Keys being deleted by the current write() block"""
        return set() if self._write_ctx is None else self._write_ctx.deleted

    @contextlib.contextmanager
    def write(self) -> tp.Iterator["CacheDict[X]"]:
        """Context manager for writing to (and deleting from) the cache.
        Deletions are applied when leaving it."""
        if self._write_ctx is not None:
            raise RuntimeError("Cannot re-open an already open writer")
        if self.folder is None:
            yield self
            return
        self._write_ctx = DumpContext(self.folder)
        try:
            with self._write_ctx:
                yield self
        finally:
            try:
                self._remove_deleted()
            except Exception as e:  # must not mask the body's exception
                logger.warning("Failed to delete from %s: %s", self.folder, e)
            self._write_ctx = None
            utils.best_effort_utime(self.folder)

    @contextlib.contextmanager
    def writer(self) -> tp.Iterator["CacheDict[X]"]:  # deprecated
        warnings.warn(
            "writer() is deprecated, use write() instead",
            DeprecationWarning,
            stacklevel=2,
        )
        with self.write():
            yield self

    def __setitem__(self, key: str, value: X) -> None:
        if not isinstance(key, str):
            raise TypeError(f"Non-string keys are not allowed (got {key!r})")
        if self._index is None:
            if key in self._ram_data:
                raise ValueError(
                    f"Overwriting a key is currently not implemented ({key=})"
                )
            self._ram_data[key] = value
            return
        ctx = self._write_ctx
        if ctx is None:
            raise RuntimeError("Cannot write outside of a write() context")
        if key in ctx.deleted:
            self._remove_deleted()
        if self._index.modified <= 0:
            self._index.refresh()
        if key in self._ram_data or key in self._index.entries:
            raise ValueError(f"Overwriting a key is currently not implemented ({key=})")
        info = ctx.dump_entry(key, value, cache_type=self.cache_type)
        info["content"].pop("#key")
        self._index.entries[key] = DumpInfo(ctx.folder / info["jsonl"], info["content"])
        utils.best_effort_utime(ctx.folder)

    def __delitem__(self, key: str) -> None:
        if self._index is None:
            del self._ram_data[key]
            return
        if self._write_ctx is None:
            raise RuntimeError("Cannot delete outside of a write() context")
        if key not in self:
            raise KeyError(key)
        self._write_ctx.deleted.add(key)

    def _remove_deleted(self) -> None:
        ctx = self._write_ctx
        if ctx is None or not ctx.deleted:
            return
        assert self._index is not None and self._dumper is not None
        try:
            for content in self._index.remove(ctx.deleted, opened=ctx.opened):
                self._dumper.delete(content)  # last: several entries may share data
        finally:
            for key in ctx.deleted:
                self._ram_data.pop(key, None)
                self._index.entries.pop(key, None)
            ctx.deleted.clear()

    def __contains__(self, key: str) -> bool:
        if key in self._deleted:
            return False
        if key in self._ram_data:
            return True
        return self._index is not None and key in self._index

    @contextlib.contextmanager
    def frozen_cache_folder(self) -> tp.Iterator[None]:
        """Considers the cache folder as frozen
        to prevents reloading key/json files more than once from now.
        This is useful to speed up __contains__ statement with many missing
        items, which could trigger thousands of file rereads
        """
        with contextlib.nullcontext() if self._index is None else self._index.frozen():
            yield


class JsonlReader:
    def __init__(self, filepath: str | Path) -> None:
        self._fp = Path(filepath)
        self.readings = 0
        # mtime catches inode-reuse rewrites (FS recycles inodes after
        # unlink+recreate, common on tmpfs/ext4), size those within its resolution
        self._stamp: tuple[int, float, int] | None = None

    def read(self) -> dict[str, DumpInfo]:
        """All the entries of the file if it changed since the last read, else none."""
        self.readings += 1
        out: dict[str, DumpInfo] = {}
        try:
            f = self._fp.open("rb")
        except FileNotFoundError:
            return out
        fail = b""
        with f:
            st = os.fstat(f.fileno())
            stamp = (st.st_ino, st.st_mtime, st.st_size)
            if stamp == self._stamp:
                return out
            self._stamp = stamp
            for line in f:
                if fail:
                    msg = f"Failed to read non-last line in {self._fp}:\n{fail!r}"
                    raise RuntimeError(msg)
                if line[:1] == b" " or not line.strip():  # deleted
                    continue
                try:
                    info = orjson.loads(line)
                except orjson.JSONDecodeError:
                    fail = line
                    continue
                out[info.pop("#key")] = DumpInfo(jsonl=self._fp, content=info)
        return out
