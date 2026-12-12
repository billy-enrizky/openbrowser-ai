"""Native attach paths must not enable the Runtime domain on measured pages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/openbrowser/native_client/rust/src/actions.rs"


def _body(start: str, end: str) -> str:
    text = SOURCE.read_text(encoding="utf-8")
    begin = text.index(start)
    stop = text.index(end, begin)
    return text[begin:stop]


def test_native_page_attach_does_not_enable_runtime():
    body = _body("async fn attach_page", "const CLICK_SCRIPT")
    assert 'send("Runtime.enable"' not in body
    assert "Page.enable" in body


def test_native_target_attach_does_not_enable_runtime():
    body = _body("async fn attach_target_session", "pub async fn helper_get_tabs")
    assert 'send("Runtime.enable"' not in body
    assert "Target.attachToTarget" in body


def test_popup_resume_keeps_the_one_required_runtime_enable():
    body = _body("pub async fn helper_click_new_tab", "async fn wait_click_navigation")
    assert body.count('send("Runtime.enable"') == 1
    assert "Runtime.runIfWaitingForDebugger" in body
