# Legacy extension relay

These files are retained only as migration evidence. They are not copied into the extension package.

The legacy relay appends a bearer token to the WebSocket query string and attaches the debugger from backend messages. The new workspace does not use that transport or attachment model. Do not copy it forward. The replacement uses first-message pairing, owner-scoped broker RPC, explicit per-tab grants, and broker-owned terminal execution.
