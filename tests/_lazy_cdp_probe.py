"""Offline SDK API/serialization probe used by test_lazy_cdp.py."""


def main():
    import argparse
    import ast
    import asyncio
    import hashlib
    import importlib
    import inspect
    import json
    import pickle
    import sys
    from importlib.metadata import distribution
    from pathlib import Path
    from typing import Any, cast

    args = argparse.ArgumentParser()
    args.add_argument("--output", type=Path, required=True)
    options = args.parse_args()
    forbidden = []

    class ForbiddenIO(BaseException):
        pass

    def audit(event, values):
        if event in ("socket.connect", "socket.bind", "socket.listen", "subprocess.Popen", "os.system"):
            forbidden.append(event)
            raise ForbiddenIO(event)

    sys.addaudithook(audit)
    importlib.import_module("openbrowser.code_use.namespace")
    from cdp_use import CDPClient
    from cdp_use.cdp import CDPLibrary, CDPRegistrationLibrary, EventRegistry

    def original_domains(filename):
        data = distribution("cdp-use").locate_file("cdp_use/cdp/" + filename).read_text()
        tree = ast.parse(data)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        imports = {a.asname or a.name for n in init.body if isinstance(n, ast.ImportFrom) for a in n.names}
        return [
            n.targets[0].attr
            for n in init.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Attribute)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id in imports
        ]

    manifest = {
        "command_specs": original_domains("library.py"),
        "registration_specs": original_domains("registration_library.py"),
    }
    import importlib.resources
    import pkgutil

    import cdp_use.cdp

    expected_resource = cast(Any, distribution("cdp-use").locate_file("cdp_use/cdp/network/types.py")).read_bytes()
    assert importlib.resources.files(cdp_use.cdp).joinpath("network/types.py").read_bytes() == expected_resource
    assert pkgutil.get_data("cdp_use.cdp", "network/types.py") == expected_resource
    initial_modules = sorted(n for n in sys.modules if n.startswith("cdp_use."))
    client = CDPClient("ws://127.0.0.1:1")
    constructed_modules = sorted(n for n in sys.modules if n.startswith("cdp_use."))
    sdk_package = importlib.import_module("cdp_use.cdp")
    sdk_exports = sdk_package.__all__
    sdk_doc = sdk_package.__doc__
    sdk_public = sorted(name for name in dir(sdk_package) if not name.startswith("_"))
    public_send = sorted(n for n in dir(client.send) if not n.startswith("_"))
    public_register = sorted(n for n in dir(client.register) if not n.startswith("_"))
    pickled = pickle.dumps(client, protocol=4)
    assert isinstance(pickle.loads(pickled), CDPClient)
    commands = []
    registrations = []

    async def fake_send_raw(method, params=None, session_id=None):
        result = {"method": method, "params": params, "session_id": session_id}
        commands.append(result)
        return result

    async def check_api():
        fake_client = CDPClient("ws://127.0.0.1:1")
        cast(Any, fake_client).send_raw = fake_send_raw
        library = CDPLibrary(fake_client)
        interfaces = {}
        for name in manifest["command_specs"]:
            domain = getattr(library, name)
            assert domain is getattr(library, name)
            methods = {}
            for method_name, definition in vars(type(domain)).items():
                if method_name.startswith("_") or not inspect.iscoroutinefunction(definition):
                    continue
                method = getattr(domain, method_name)
                sig = inspect.signature(method)
                assert set(sig.parameters) <= {"params", "session_id"}, (name, method_name, sig)
                kwargs: dict[str, Any] = {"session_id": "probe-session"}
                if "params" in sig.parameters:
                    kwargs["params"] = {"probe": True}
                returned = await method(**kwargs)
                assert returned == commands[-1]
                methods[method_name] = str(sig)
            interfaces[name] = {"type": f"{type(domain).__module__}.{type(domain).__name__}", "methods": methods}
        registry = EventRegistry()
        registration_library = CDPRegistrationLibrary(registry)
        registration_interfaces = {}
        seen = []

        def callback(data, session_id):
            seen.append((data, session_id))

        for name in manifest["registration_specs"]:
            domain = getattr(registration_library, name)
            assert domain is getattr(registration_library, name)
            methods = {}
            for method_name, definition in vars(type(domain)).items():
                if method_name.startswith("_") or not inspect.isfunction(definition):
                    continue
                method = getattr(domain, method_name)
                methods[method_name] = str(inspect.signature(method))
                before = set(registry._handlers)
                method(callback)
                added = set(registry._handlers) - before
                assert len(added) == 1, (name, method_name, added)
                event = added.pop()
                assert await registry.handle_event(event, {"probe": True}, "probe-session") is True
                assert seen[-1] == ({"probe": True}, "probe-session")
                registrations.append(event)
            registration_interfaces[name] = {
                "type": f"{type(domain).__module__}.{type(domain).__name__}",
                "methods": methods,
            }
        return interfaces, registration_interfaces

    interfaces, registration_interfaces = asyncio.run(check_api())
    events = importlib.import_module("openbrowser.browser.events")
    assert events.__file__ is not None
    watchdogs = Path(events.__file__).parent / "watchdogs"
    for file in sorted(watchdogs.glob("*.py")):
        if file.name != "__init__.py":
            importlib.import_module("openbrowser.browser.watchdogs." + file.stem)
    schemas = {}
    for name, cls in vars(events).items():
        if inspect.isclass(cls) and cls.__module__ == events.__name__ and name.endswith("Event"):
            from pydantic import BaseModel

            assert issubclass(cls, BaseModel)
            schemas[name] = cls.model_json_schema(mode="serialization")
    assert len(schemas) == 41, len(schemas)
    assert not forbidden
    result = {
        "purpose": "Offline private feasibility; no browser or speedup claim",
        "initial_cdp_modules": initial_modules,
        "constructed_cdp_modules": constructed_modules,
        "public_send": public_send,
        "sdk_exports": sdk_exports,
        "sdk_doc": sdk_doc,
        "sdk_public": sdk_public,
        "public_register": public_register,
        "constructor_signature": str(inspect.signature(CDPLibrary)),
        "registration_signature": str(inspect.signature(CDPRegistrationLibrary)),
        "pickle_sha256": hashlib.sha256(pickled).hexdigest(),
        "commands": commands,
        "command_interfaces": interfaces,
        "registrations": registrations,
        "registration_interfaces": registration_interfaces,
        "event_schemas": schemas,
        "forbidden_io": forbidden,
    }
    options.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(len(initial_modules), len(constructed_modules), len(commands), len(registrations), len(schemas))


if __name__ == "__main__":
    main()
