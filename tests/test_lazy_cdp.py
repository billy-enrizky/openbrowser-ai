"""Lazy CDP imports preserve the installed public interfaces and resource view."""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbrowser import _cdp_lazy as lazy

ROOT = Path(__file__).resolve().parents[1]


def child(code: str, mode: str = "lazy") -> dict:
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PYTHONNOUSERSITE="1",
        OPENBROWSER_SETUP_LOGGING="false",
        OPENBROWSER_CDP_IMPORT_MODE=mode,
    )
    done = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, timeout=30, check=True)
    return json.loads(done.stdout)


@pytest.mark.parametrize("mode", ["eager", "unknown"])
def test_eager_and_unknown_modes_keep_ordinary_imports(mode):
    assert child(
        "import sys,json,openbrowser;"
        "from openbrowser import _cdp_lazy as x;"
        "print(json.dumps({'installed':any(f is x._Finder for f in sys.meta_path)}))",
        mode,
    ) == {"installed": False}


def test_lazy_finder_reports_no_distributions():
    assert list(lazy._Finder.find_distributions()) == []


def test_lazy_finder_does_not_duplicate_distribution_scan():
    baseline = child("""import importlib.metadata as m, json
print(json.dumps({'count': len(list(m.distributions()))}))
""")
    result = child("""import importlib.metadata as m, json, sys, openbrowser
from openbrowser import _cdp_lazy as x
count = len(list(m.distributions()))
print(json.dumps({'count': count, 'finder_present': any(f is x._Finder for f in sys.meta_path)}))
""")
    assert result["finder_present"] is True
    assert result["count"] == baseline["count"]


def test_startup_is_inert_and_install_is_idempotent():
    result = child("""import sys,json,openbrowser
from openbrowser import _cdp_lazy as x
x.install();x.install()
names=('cdp_use','asyncio','logging','pydantic','openbrowser.config')
heavy=[n for n in names if n in sys.modules]
print(json.dumps({'count':sum(f is x._Finder for f in sys.meta_path),'heavy':heavy}))
""")
    assert result == {"count": 1, "heavy": []}


def test_preimported_cdp_is_untouched():
    result = child(
        """import sys,os,json,cdp_use.cdp,openbrowser
from openbrowser import _cdp_lazy as x
os.environ['OPENBROWSER_CDP_IMPORT_MODE']='lazy'
x.install()
print(json.dumps({'installed':any(f is x._Finder for f in sys.meta_path)}))
""",
        "eager",
    )
    assert result == {"installed": False}


@pytest.fixture
def original_spec(monkeypatch, tmp_path):
    folder = tmp_path / "sdk" / "cdp_use" / "cdp"
    folder.mkdir(parents=True)
    source = folder / "__init__.py"
    source.write_text('"""Original SDK."""\n')
    (folder / "resource.txt").write_bytes(b"original-resource")
    fullname = "cdp_use.cdp"
    loader = importlib.machinery.SourceFileLoader(fullname, str(source))
    spec = importlib.machinery.ModuleSpec(fullname, loader, origin=str(source), is_package=True)
    spec.submodule_search_locations = [str(folder)]
    dist = SimpleNamespace(locate_file=lambda name: folder.parent.parent / name)
    monkeypatch.setattr(lazy, "_sdk", ("v1_4_4", dist))
    monkeypatch.setattr(lazy, "PathFinder", SimpleNamespace(find_spec=lambda *args: spec))
    return spec


def test_supported_spec_preserves_paths_and_resources(original_spec):
    result = lazy._Finder.find_spec("cdp_use.cdp")
    assert result is not None
    assert result.submodule_search_locations == original_spec.submodule_search_locations
    assert result.origin is not None
    assert result.origin != original_spec.origin
    assert isinstance(result.loader, lazy._Loader)
    assert result.loader.get_source("cdp_use.cdp") == Path(result.origin).read_text()
    resource = Path(result.origin).parent / "resource.txt"
    assert result.loader.get_data(str(resource)) == b"original-resource"
    reader = result.loader.get_resource_reader("cdp_use.cdp")
    with reader.open_resource("resource.txt") as handle:
        assert handle.read() == b"original-resource"


def test_loader_accepts_original_sdk_data_paths(original_spec):
    result = lazy._Finder.find_spec("cdp_use.cdp")
    assert result is not None
    assert isinstance(result.loader, lazy._Loader)
    assert result.loader.get_data(original_spec.origin) == Path(original_spec.origin).read_bytes()
    resource = Path(original_spec.origin).parent / "resource.txt"
    assert result.loader.get_data(str(resource)) == b"original-resource"


def test_unrelated_lookup_does_not_resolve_sdk(monkeypatch):
    monkeypatch.setattr(lazy, "_supported_sdk", lambda: pytest.fail("unrelated import resolved SDK"))
    assert lazy._Finder.find_spec("json") is None


def test_unknown_sdk_uses_original_loader(monkeypatch):
    monkeypatch.setattr(lazy, "_sdk", False)
    assert lazy._Finder.find_spec("cdp_use.cdp") is None


@pytest.mark.parametrize("changed", [None, "__init__.py", "library.py", "registration_library.py"])
def test_modified_sdk_definitions_keep_ordinary_imports(monkeypatch, tmp_path, changed):
    import importlib.metadata

    folder = tmp_path / "cdp_use/cdp"
    folder.mkdir(parents=True)
    filenames = tuple(lazy._FILES.values())
    hashes = []
    for filename in filenames:
        source = ("original " + filename).encode()
        (folder / filename).write_bytes(source)
        hashes.append(hashlib.sha256(source).hexdigest())
    if changed:
        (folder / changed).write_bytes(b"modified")
    dist = SimpleNamespace(version="1.4.4", locate_file=lambda name: tmp_path / name)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
    monkeypatch.setattr(lazy, "_sdk", None)
    monkeypatch.setitem(lazy._SOURCE_HASHES, "v1_4_4", tuple(hashes))
    supported = lazy._supported_sdk()
    assert supported == (("v1_4_4", dist) if changed is None else None)


def test_shadowed_sdk_origin_is_untouched(monkeypatch, original_spec, tmp_path):
    monkeypatch.setattr(lazy, "_sdk", ("v1_4_4", SimpleNamespace(locate_file=lambda name: tmp_path / "other" / name)))
    assert lazy._Finder.find_spec("cdp_use.cdp") is None


def test_custom_loader_is_untouched(original_spec):
    class CustomLoader(importlib.machinery.SourceFileLoader):
        pass

    original_spec.loader = CustomLoader("cdp_use.cdp", "unused.py")
    assert lazy._Finder.find_spec("cdp_use.cdp") is None


def test_complete_sdk_and_event_serialization_parity(tmp_path):
    from importlib.metadata import version

    if version("cdp-use") not in lazy._VERSIONS:
        pytest.skip("The compatibility adapter uses the original SDK for this version")
    results = {}
    for mode in ("eager", "lazy"):
        output = tmp_path / f"{mode}.json"
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT / "src"),
            PYTHONNOUSERSITE="1",
            OPENBROWSER_SETUP_LOGGING="false",
            OPENBROWSER_CDP_IMPORT_MODE=mode,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "tests/_lazy_cdp_probe.py"), "--output", str(output)],
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
            check=True,
        )
        results[mode] = json.loads(output.read_text())
    eager, deferred = results["eager"], results["lazy"]
    for name in eager:
        if name not in ("initial_cdp_modules", "constructed_cdp_modules"):
            assert eager[name] == deferred[name], name
    assert len(deferred["initial_cdp_modules"]) < len(eager["initial_cdp_modules"])
    assert len(deferred["constructed_cdp_modules"]) < len(eager["constructed_cdp_modules"])
