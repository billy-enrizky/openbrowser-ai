//! Native OpenBrowser runtime: recognizer, action engine, and service.
//!
//! Milestone 1 (download CLI) uses these modules behind `OPENBROWSER_NATIVE_SPEC`.

pub mod actions;
pub mod canonical;
pub mod helper_bridge;
pub mod interactive;
pub mod interp;
pub mod ir;
pub mod lightweight_js;
pub mod lightweight_runtime;
pub mod mcp_server;
pub mod program;
pub mod scrape_worker;
pub mod send_keys;
pub mod service;
