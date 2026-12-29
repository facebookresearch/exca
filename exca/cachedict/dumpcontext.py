# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DumpContext: central orchestrator for protocol-based serialization.

Manages write-side file lifecycle (shared files, ExitStack), read-side
cache (memmaps), and dispatches serialization through the __dump_info__ /
__load_from_info__ protocol.

Handler classes live in handlers.py and are registered at import time.
"""

import contextlib
import copy
import dataclasses
import hashlib
import inspect
import logging
import os
import socket
import sys
import threading
import typing as tp
import uuid
from pathlib import Path

import orjson

logger = logging.getLogger(__name__)

_UNSAFE_TABLE = {ord(char): "-" for char in "/\\\n\t "}
_NUM_CREATED_FILES = 0


def _get_store(tls: threading.local) -> dict[tp.Hashable, tp.Any]:
    """Return the per-thread dict from *tls*, reset after fork and whenever
    this process creates a shared file."""
    state = (os.getpid(), _NUM_CREATED_FILES)
    d = tp.cast(dict[tp.Hashable, tp.Any], tls.__dict__)
    if d.get("__state__") != state:
        d.clear()
        d["__state__"] = state
    return d


def string_uid(string: str) -> str:
    """Convert a string to a safe filename with a hash suffix."""
    out = string.translate(_UNSAFE_TABLE)
    if len(out) > 80:
        out = out[:40] + "[.]" + out[-40:]
    h = hashlib.md5(string.encode("utf8")).hexdigest()[:8]
    return f"{out}-{h}"


# Lazy default registration for optional packages.
# Maps module name → list of (type_path, handler_name) to register
# once the module is available.
_OPTIONAL_DEFAULTS: dict[str, list[tuple[str, str]]] = {
    "pandas": [("pandas.DataFrame", "PandasDataFrame")],
    "torch": [("torch.Tensor", "TorchTensor")],
    "nibabel": [
        ("nibabel.Nifti1Image", "NibabelNifti"),
        ("nibabel.Nifti2Image", "NibabelNifti"),
    ],
    "mne": [("mne.io.Raw", "MneRawFif"), ("mne.io.RawArray", "MneRawFif")],
}


def _ensure_optional_defaults() -> None:
    """Register new-style handlers as TYPE_DEFAULTS for optional packages
    that are already imported. Called lazily from dump()."""
    for mod_name, entries in list(_OPTIONAL_DEFAULTS.items()):
        if mod_name not in sys.modules:
            continue
        for type_path, handler_name in entries:
            parts = type_path.split(".")
            obj: tp.Any = sys.modules[parts[0]]
            try:
                for attr in parts[1:]:
                    obj = getattr(obj, attr)
            except AttributeError:
                continue
            if obj not in DumpContext.TYPE_DEFAULTS:
                DumpContext.TYPE_DEFAULTS[obj] = DumpContext.HANDLERS[handler_name]
        _OPTIONAL_DEFAULTS.pop(mod_name, None)  # other threads may have popped it


@dataclasses.dataclass
class DumpOptions:
    """Options that handlers can read or set on a DumpContext.

    ``replace`` remaps handler names in both dump and load paths.
    For example, ``replace={"MemmapArray": "ContiguousMemmapArray"}``
    makes all MemmapArray entries load (and dump) through the
    ContiguousMemmapArray handler instead.
    """

    replace: dict[str, str] = dataclasses.field(default_factory=dict)


class DumpContext:
    """Central orchestrator for serialization lifecycle.

    Manages shared file handles (write side), resource cache (read side),
    and dispatches to registered handlers.
    """

    HANDLERS: dict[str, tp.Any] = {}
    TYPE_DEFAULTS: dict[type, tp.Any] = {}
    DATA_DIR = "data"
    INFO_SUFFIX = "-info.jsonl"

    def __init__(self, folder: str | Path, *, key: str = "") -> None:
        self.folder = Path(folder)
        self.key = key
        self.level: int = -1
        self.options = DumpOptions()
        # write state
        self._thread_id = threading.get_native_id()
        self._thread_prefix = f"{socket.gethostname()}-{self._thread_id}"
        self._prefix = self._thread_prefix
        self._stack: contextlib.ExitStack | None = None
        self._files: dict[str, tp.IO[bytes]] = {}
        self._created_files: set[Path] = set()
        self._dump_count: int = 0
        # read-side cache (per-thread, fork-safe via _get_store)
        self._resource_cache: threading.local = threading.local()
        self._max_cache = int(os.environ.get("EXCA_MEMMAP_ARRAY_FILE_MAX_CACHE", 100_000))

    # -- Registration --

    @classmethod
    def register(
        cls,
        target: tp.Any = None,
        *,
        default_for: type | None = None,
    ) -> tp.Any:
        """Decorator to register a handler class for serialization.

        Usage::

            from exca import cachedict

            # Register a handler as the default for a type:
            @cachedict.DumpContext.register(default_for=np.ndarray)
            class MemmapArray:
                @classmethod
                def __dump_info__(cls, ctx, value): ...
                @classmethod
                def __load_from_info__(cls, ctx, **info): ...

            # Register by name only (no default type):
            @cachedict.DumpContext.register
            class ExperimentResult:
                def __dump_info__(self, ctx): ...
                @classmethod
                def __load_from_info__(cls, ctx, **info): ...
        """

        def decorator(klass: type) -> type:
            for method in ("__dump_info__", "__load_from_info__"):
                if not hasattr(klass, method):
                    raise TypeError(
                        f"@DumpContext.register requires {method} on {klass.__name__}"
                    )
                if default_for is not None:
                    if not inspect.ismethod(getattr(klass, method)):
                        raise TypeError(
                            f"@DumpContext.register(default_for=...) requires "
                            f"{method} to be a classmethod on {klass.__name__}"
                        )
            name = klass.__name__
            if name in cls.HANDLERS:
                raise ValueError(
                    f"Name collision: {name!r} is already registered "
                    f"in DumpContext.HANDLERS"
                )
            cls.HANDLERS[name] = klass
            if default_for is not None:
                cls.TYPE_DEFAULTS[default_for] = klass
            return klass

        if target is not None:
            return decorator(target)
        return decorator

    # -- Write lifecycle --

    def __enter__(self) -> tp.Self:
        self._stack = contextlib.ExitStack()
        self._stack.__enter__()
        self.folder.mkdir(parents=True, exist_ok=True)
        # append to this thread's files if any, else to new ones
        used = next(self.folder.glob(f"{self._thread_prefix}-*info.jsonl"), None)
        if used is None:
            self._set_new_prefix()
        else:
            self._prefix = used.name.removesuffix(self.INFO_SUFFIX)
        return self

    def _set_new_prefix(self) -> None:
        """Never used before: processes may still refer to files since removed."""
        self._prefix = f"{self._thread_prefix}-{uuid.uuid4().hex[:8]}"

    def __exit__(self, *exc: tp.Any) -> None:
        if self._stack is None:
            raise RuntimeError("DumpContext.__exit__ called without __enter__")
        try:
            self._stack.__exit__(*exc)
        finally:
            self._files.clear()
            self._created_files.clear()

    def shared_file(self, suffix: str) -> tuple[tp.IO[bytes], str]:
        """Open a shared file for appending. Returns (handle, relative_name).
        Content files go under DATA_DIR/; info files (-info.jsonl)
        stay in the root folder. Reused across calls with the same suffix."""
        global _NUM_CREATED_FILES
        is_info = suffix == self.INFO_SUFFIX
        if not is_info and not suffix.startswith("."):
            msg = f"suffix must start with '.' to be reclaimable, got {suffix!r}"
            raise ValueError(msg)
        if self._stack is None:
            raise RuntimeError("DumpContext must be used as a context manager for writes")
        if threading.get_native_id() != self._thread_id:
            raise RuntimeError("DumpContext must not be shared across threads")
        basename = f"{self._prefix}{suffix}"
        name = basename if is_info else f"{self.DATA_DIR}/{basename}"
        if name not in self._files:
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            f = path.open("ab")
            if f.tell() == 0:
                _NUM_CREATED_FILES += 1
            self._stack.enter_context(f)
            self._files[name] = f
            self._created_files.add(path)
        return self._files[name], name

    def key_path(self, suffix: str = "") -> str:
        """Create a unique path from ctx.key for one-file-per-entry handlers.
        Returns the relative name (e.g. "data/key-hash.pkl"); use
        ctx.folder / name for the full path."""
        if not self.key:
            raise RuntimeError("ctx.key must be set for one-file-per-entry handlers")
        basename = string_uid(self.key) + suffix
        name = f"{self.DATA_DIR}/{basename}"
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path in self._created_files:
            # Same dump context tried to create this path twice: user error
            raise RuntimeError(
                f"{basename} already exists. If dumping multiple "
                f"sub-values of the same type, set ctx.key to a unique "
                f"sub-key for each."
            )
        if path.exists():
            # File written by a concurrent worker; handlers use
            # temporary_save_path (atomic rename) so this is safe.
            logger.debug("Concurrent write detected for %s, proceeding", basename)
        self._created_files.add(path)
        return name

    # -- Dispatch --

    @classmethod
    def _find_handler(cls, type_: type) -> tp.Any | None:
        _ensure_optional_defaults()
        try:
            # copy: other threads may register defaults during the loop
            for supported, handler in list(cls.TYPE_DEFAULTS.items()):
                if issubclass(type_, supported):
                    return handler
        except TypeError:
            pass
        return None

    def dump_entry(
        self, key: str, value: tp.Any, *, cache_type: str | None = None
    ) -> dict[str, tp.Any]:
        """Top-level entry: serialize value, write JSONL line with #key.
        Returns index info (jsonl filename, byte range, content).
        Creates a shallow copy so ctx.key is isolated per entry."""
        while True:
            ctx = copy.copy(self)
            ctx.key = key
            info = ctx.dump(value, cache_type=cache_type)
            info["#key"] = key
            for fh in self._files.values():
                fh.flush()
            f, name = self.shared_file(self.INFO_SUFFIX)
            line = orjson.dumps(info)
            offset = f.tell()
            f.write(line + b"\n")
            f.flush()
            with contextlib.suppress(FileNotFoundError):
                if os.path.samestat((self.folder / name).stat(), os.fstat(f.fileno())):
                    break
            # removed by another process, which deleted all its entries: write new files
            self._files.clear()
            self._created_files.clear()
            self._set_new_prefix()
        return {
            "jsonl": name,
            "byte_range": (offset, offset + len(line) + 1),
            "content": info,
        }

    @staticmethod
    def _lookup(name: str) -> tp.Any:
        return DumpContext.HANDLERS[name]

    def dump(self, value: tp.Any, *, cache_type: str | None = None) -> dict[str, tp.Any]:
        """Serialize a sub-value. Returns an info dict tagged with #type.
        Creates a shallow copy so nested dumps don't clobber ctx.key.

        Handlers may return #type to delegate to another handler
        (e.g. Auto delegates non-container values). The returned
        #type must be a registered handler name.
        """
        self._dump_count += 1
        ctx = copy.copy(self)
        ctx.level = self.level + 1
        if cache_type is not None:
            cls: tp.Any = self._lookup(cache_type)
            info = cls.__dump_info__(ctx, value)
            type_name = cls.__name__
        elif hasattr(value, "__dump_info__"):
            info = value.__dump_info__(ctx)
            type_name = type(value).__name__
        else:
            cls = self._find_handler(type(value))
            if cls is None:
                cls = self.HANDLERS["Auto"]
            replacement = self.options.replace.get(cls.__name__)
            if replacement is not None:
                cls = self._lookup(replacement)
            info = cls.__dump_info__(ctx, value)
            type_name = cls.__name__
        if "#key" in info:
            raise ValueError(
                "__dump_info__ must not return '#key'; it is set by DumpContext"
            )
        if "#type" not in info:
            info["#type"] = type_name
        else:
            try:
                self._lookup(info["#type"])
            except KeyError:
                raise ValueError(
                    f"Delegated #type {info['#type']!r} is not a registered handler"
                )
        return info

    def _resolve_type(self, info: dict[str, tp.Any]) -> tuple[tp.Any, dict[str, tp.Any]]:
        """Extract #type and #key from an info dict, return (cls, remaining_info).
        Applies ``options.replace`` before handler lookup."""
        info = dict(info)
        type_name = info.pop("#type")
        type_name = self.options.replace.get(type_name, type_name)
        info.pop("#key", None)
        return self._lookup(type_name), info

    def load(self, info: tp.Any) -> tp.Any:
        """Deserialize from an info dict. Inline values pass through."""
        if not isinstance(info, dict) or "#type" not in info:
            return info
        cls, info = self._resolve_type(info)
        return cls.__load_from_info__(self, **info)

    def delete(self, info: tp.Any) -> None:
        """Delete files referenced by an info dict. Recurses into
        nested #type dicts automatically. Handlers that own a file
        override __delete_info__ (e.g. StaticWrapper)."""
        if not isinstance(info, dict) or "#type" not in info:
            return
        cls, info = self._resolve_type(info)
        if hasattr(cls, "__delete_info__"):
            cls.__delete_info__(self, **info)
        else:
            for val in info.values():
                self.delete(val)

    # -- Read-side cache --

    def cached(self, key: tp.Hashable, factory: tp.Callable[[], tp.Any]) -> tp.Any:
        """Get or create a cached resource (e.g. memmap handle).

        Use a namespaced key (e.g. tuple) to avoid collisions across
        handlers: ``ctx.cached(("MemmapArray", filename), factory)``.
        """
        store = _get_store(self._resource_cache)
        value = store.get(key)
        if value is not None:
            return value

        # Enforce max size BEFORE inserting new item
        if self._max_cache > 0 and len(store) >= self._max_cache:
            store.clear()

        value = factory()
        store[key] = value
        return value

    def invalidate(self, key: tp.Hashable) -> None:
        """Force reload of a cached resource."""
        _get_store(self._resource_cache).pop(key, None)


# Import handlers to trigger registration via @DumpContext.register.
from . import handlers as _handlers  # noqa: E402, F401
