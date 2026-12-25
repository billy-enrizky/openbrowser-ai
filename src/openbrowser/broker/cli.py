"""CLI entry for the local extension broker."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
from pathlib import Path

from .native_host import install_native_host
from .server import BrokerServer, is_loopback_bind, write_pairing_renewal


def valid_extension_id(value: str) -> bool:
    return len(value) == 32 and all(character in "abcdefghijklmnop" for character in value)


def load_or_create_secret(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        value = path.read_text().strip()
        if value:
            return value
    value = secrets.token_urlsafe(18)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(value + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the authenticated OpenBrowser extension broker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", default=str(Path.home() / ".openbrowser" / "broker"))
    parser.add_argument("--extension-id", help="32-character Chrome extension ID shown at chrome://extensions")
    parser.add_argument("--pairing-secret-file")
    parser.add_argument("--provider-config")
    parser.add_argument("--harness-home", help="home directory used for local harness discovery and catalog reads")
    parser.add_argument("--no-local-harness-discovery", action="store_true")
    parser.add_argument("--skill-target-root", action="append", default=[])
    parser.add_argument("--ready-file")
    parser.add_argument("--print-pairing-code", action="store_true")
    parser.add_argument(
        "--renew-pairing-code",
        action="store_true",
        help="write a short-lived pairing grant for a running broker, print it, and exit",
    )
    parser.add_argument(
        "--install-native-host",
        action="store_true",
        help="register the Chrome Native Messaging host (com.openbrowser.broker) for one-click auto-connect and exit",
    )
    parser.add_argument(
        "--browser",
        default="all",
        help="browser target for --install-native-host (all, chrome, chrome-for-testing, chromium, brave, edge)",
    )
    parser.add_argument("--native-host-bin", help="explicit absolute path to openbrowser-native-host binary")
    parser.add_argument("--manifest-dir", help="explicit NativeMessagingHosts directory for --install-native-host")
    parser.add_argument("--pairing-ttl-seconds", type=int, default=900)
    args = parser.parse_args()

    if args.install_native_host:
        if not args.extension_id or not valid_extension_id(args.extension_id):
            parser.error("--extension-id (32 characters a-p) is required with --install-native-host")
        result = install_native_host(
            args.extension_id,
            binary_path=Path(args.native_host_bin).expanduser() if args.native_host_bin else None,
            browser=args.browser,
            manifest_dir=Path(args.manifest_dir).expanduser() if args.manifest_dir else None,
        )
        print(json.dumps(result), flush=True)
        return

    data_dir = Path(args.data_dir).expanduser()
    if args.renew_pairing_code:
        grant = write_pairing_renewal(data_dir, args.pairing_ttl_seconds)
        print(
            json.dumps(
                {
                    "url": f"ws://{args.host}:{args.port}",
                    "data_dir": str(data_dir),
                    "request_id": grant["request_id"],
                    "pairing_code": grant["pairing_code"],
                    "expires_at_ms": grant["expires_at_ms"],
                }
            ),
            flush=True,
        )
        return
    if not is_loopback_bind(args.host):
        parser.error("--host must be a loopback address; remote TLS control planes are not implemented")
    if not args.extension_id:
        parser.error("--extension-id is required; copy the 32-character ID from chrome://extensions")
    if not valid_extension_id(args.extension_id):
        parser.error("--extension-id must be 32 characters in the range a-p")
    secret_path = (
        Path(args.pairing_secret_file).expanduser() if args.pairing_secret_file else data_dir / "pairing-secret"
    )
    secret = load_or_create_secret(secret_path)
    server = BrokerServer(
        data_dir=data_dir,
        host=args.host,
        port=args.port,
        extension_id=args.extension_id,
        pairing_secret=secret,
        provider_config=Path(args.provider_config).expanduser() if args.provider_config else None,
        harness_home=Path(args.harness_home).expanduser() if args.harness_home else None,
        discover_local_harnesses=not args.no_local_harness_discovery,
        skill_target_roots=[Path(item).expanduser() for item in args.skill_target_root] or None,
        pairing_ttl_seconds=args.pairing_ttl_seconds,
    )
    if args.print_pairing_code:
        print(
            json.dumps(
                {
                    "url": f"ws://{args.host}:{args.port}",
                    "pairing_code": server.pairing_secret,
                    "host_id": server.host_identity.host_id,
                    "expires_at_ms": server.pairing_expires_at_ms,
                    "generation": server.pairing_generation,
                }
            ),
            flush=True,
        )
    asyncio.run(server.run(Path(args.ready_file).expanduser() if args.ready_file else None))


if __name__ == "__main__":
    main()
