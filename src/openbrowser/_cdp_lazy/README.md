# Lazy CDP domain bindings

<!-- toc:start -->
## Contents

- [1. Behavior](#1-behavior)
- [2. Compatibility](#2-compatibility)
- [3. Generated sources](#3-generated-sources)

<!-- toc:end -->

## 1. Behavior

OpenBrowser loads supported CDP domain bindings on first attribute access. A lightweight import hook installs at package import and imports this adapter only when one of the replaced `cdp_use.cdp` modules is imported, so `import openbrowser` skips `importlib.machinery` and the adapter modules. The installed SDK supplies commands, events, types, registry, and WebSocket transport. Domain objects keep their public names, signatures, and serialized state. `dir()` lists every available domain. Instance dictionaries contain the materialized clients.

## 2. Compatibility

The adapter supports stock cdp-use 1.4.4 and 1.4.5 installations. It checks the three replaced source files against their published hashes. Modified files, pre-imported CDP modules, custom loaders, shadowed installations, and other SDK versions use ordinary imports. Resource readers retain the installed SDK view. The replaced modules' `__file__` and `__spec__.origin` identify the OpenBrowser-owned implementation. Their submodule paths continue to identify the installed SDK.

Set `OPENBROWSER_CDP_IMPORT_MODE=eager` before startup to select ordinary imports. The default mode is `lazy`. Unrecognized modes also select ordinary imports.

## 3. Generated sources

Use `scripts/generate_lazy_cdp.py` with the generated CDP source directory and a version-specific output directory. The compatibility definitions derive from cdp-use, licensed under MIT. [NOTICE.txt](NOTICE.txt) preserves its license.
