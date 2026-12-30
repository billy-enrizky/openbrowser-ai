"""Load supported CDP domain libraries on demand without changing transport."""

from __future__ import annotations

import os
import sys
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from types import ModuleType

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Sequence
    from importlib.metadata import Distribution
    from typing import Any

_FILES = {
    "cdp_use.cdp": "__init__.py",
    "cdp_use.cdp.library": "library.py",
    "cdp_use.cdp.registration_library": "registration_library.py",
}
_VERSIONS = {"1.4.4": "v1_4_4", "1.4.5": "v1_4_5"}
_SOURCE_HASHES = {
    "v1_4_4": (
        "891d9ea40d7a0aca49f255d573ecca96ee87acc63e64942744196f294174acae",
        "1a37b66dadfede6148dd4cb4b7b3d48e0931e026d9ef27a1fc48ec4b70f7368b",
        "50c628611546935da0db9074f78de7e624461c0d5bf128b5e8a01c66af8aaba1",
    ),
    "v1_4_5": (
        "8ce324a0899c8e6e756827a66ea64decc73209802793edc62e12bd57a379ae3b",
        "9d23aae40f3a2d23ce82baa5d8f0789dc7162e6992044dedbe64c4a05d54ee43",
        "096799375bfde69b64d4a70606d6d0cbfa94e9377c2b5a44674e049aec912906",
    ),
}
_sdk: tuple[str, Distribution] | bool | None = None


def _supported_sdk() -> tuple[str, Distribution] | None:
    global _sdk
    if _sdk is None:
        import hashlib
        from importlib.metadata import distribution
        from typing import Any, cast

        try:
            dist = distribution("cdp-use")
            folder = _VERSIONS.get(dist.version)
            if folder:
                for filename, digest in zip(_FILES.values(), _SOURCE_HASHES[folder], strict=True):
                    source = cast(Any, dist.locate_file("cdp_use/cdp/" + filename)).read_bytes()
                    if hashlib.sha256(source).hexdigest() != digest:
                        folder = None
                        break
            _sdk = (folder, dist) if folder else False
        except Exception:
            _sdk = False
    return _sdk if isinstance(_sdk, tuple) else None


class _Loader(SourceFileLoader):
    """Load app-owned code and preserve the installed SDK resource view."""

    def __init__(self, name: str, path: str, original: ModuleSpec) -> None:
        super().__init__(name, path)
        self._original = original
        self._source = os.path.normpath(path)
        from importlib.util import cache_from_source

        self._cache = os.path.normpath(cache_from_source(path))

    def get_resource_reader(self, fullname: str) -> Any:
        reader = getattr(self._original.loader, "get_resource_reader", None)
        return reader(fullname) if callable(reader) else None

    def get_data(self, path: str) -> bytes:
        normalized = os.path.normpath(path)
        if normalized in (self._source, self._cache):
            return super().get_data(path)
        from typing import cast

        reader = getattr(self._original.loader, "get_data", None)
        if not callable(reader):
            return super().get_data(path)
        relative = os.path.relpath(path, os.path.dirname(self.path))
        if relative == os.pardir or relative.startswith(os.pardir + os.sep):
            return cast(bytes, reader(path))
        original = self._original.origin
        if original is None:
            return super().get_data(path)
        return cast(bytes, reader(os.path.normpath(os.path.join(os.path.dirname(original), relative))))


class _Finder(PathFinder):
    @classmethod
    def find_distributions(cls, *args: Any, **kwargs: Any) -> Any:
        """Return no distributions; the PathFinder that follows owns that scan."""
        return iter(())

    @classmethod
    def find_spec(
        cls, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        filename = _FILES.get(fullname)
        if filename is None:
            return None
        sdk = _supported_sdk()
        if sdk is None:
            return None
        original = PathFinder.find_spec(fullname, path, target)
        if original is None or original.origin is None:
            return None
        import zipimport

        if type(original.loader) not in (SourceFileLoader, zipimport.zipimporter):
            return None
        folder, dist = sdk
        relative = fullname.replace(".", "/")
        relative += "/__init__.py" if fullname == "cdp_use.cdp" else ".py"
        expected = os.path.realpath(str(dist.locate_file(relative)))
        if os.path.normcase(os.path.realpath(original.origin)) != os.path.normcase(expected):
            return None
        override = os.path.join(os.path.dirname(__file__), folder, filename)
        if not os.path.isfile(override):
            return None
        result = ModuleSpec(fullname, _Loader(fullname, override, original), origin=override)
        result.has_location = True
        result.submodule_search_locations = original.submodule_search_locations
        return result

    @classmethod
    def invalidate_caches(cls) -> None:
        global _sdk
        _sdk = None


def install() -> None:
    """Use lazy domains for compatible wheels; retain ordinary imports otherwise."""
    mode = os.environ.get("OPENBROWSER_CDP_IMPORT_MODE", "lazy").strip().lower()
    if mode != "lazy" or "cdp_use.cdp" in sys.modules:
        return
    if any(finder is _Finder or getattr(finder, "_openbrowser_cdp_lazy_hook", False) for finder in sys.meta_path):
        return
    for index, finder in enumerate(sys.meta_path):
        if finder is PathFinder:
            sys.meta_path.insert(index, _Finder)
            return


def find_spec(fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None) -> ModuleSpec | None:
    """Return the lazy CDP spec for a replaced module, or None for an ordinary import."""
    return _Finder.find_spec(fullname, path, target)


def invalidate_caches() -> None:
    """Reset the cached SDK compatibility decision."""
    _Finder.invalidate_caches()
