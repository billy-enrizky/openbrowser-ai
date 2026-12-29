"""Tests for the Blood Browser and bareweb scraping benchmark arms."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from benchmarks.scraping import scrape_compare
from benchmarks.scraping.scrape_compare import (
    ASSET_COUNT,
    JS_ITEMS,
    PAGE_COUNT,
    PAGE_SIZE,
    STATIC_ROWS,
    TABLE_COLS,
    TABLE_ROWS,
    BarewebArm,
    BloodBrowserArm,
    make_scrape_arm,
    ordered_product_cards,
)


def _completed(stdout: str, returncode: int = 0, stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


STATIC_TEXT = "\n".join(f"Item {i} Value {i * 7}" for i in range(STATIC_ROWS))
SKU_HTML = '<div data-sku="${i.sku}"></div>' + "".join(f'<div data-sku="SKU-{i:03d}"></div>' for i in range(JS_ITEMS))
PAGINATION_HTML = {
    page: "".join(f'<tr data-id="page-{page}-row-{row}"><td>{row}</td></tr>' for row in range(PAGE_SIZE))
    for page in range(1, PAGE_COUNT + 1)
}
TABLE_HTML = "".join(
    f'<tr data-id="table-{i}">'
    + "".join(f"<td>{i if c == 0 else f'cell-{i}-{c}'}</td>" for c in range(TABLE_COLS))
    + "</tr>"
    for i in range(TABLE_ROWS)
)
PRODUCT_TEXT = "\n".join(f"Product {i}{i * 10}" for i in range(JS_ITEMS))
ASSETS_TEXT = "\n".join(f"Headline {i + 1}" for i in range(ASSET_COUNT))
PAGINATION_TEXT = {
    page: "\n".join(f"{i} Name {i}" for i in range((page - 1) * PAGE_SIZE, page * PAGE_SIZE))
    for page in range(1, PAGE_COUNT + 1)
}
TABLE_TEXT = "\n".join(" ".join([str(i)] + [f"cell-{i}-{c}" for c in range(1, TABLE_COLS)]) for i in range(TABLE_ROWS))


def test_ordered_product_cards_accepts_the_exact_sequence():
    assert ordered_product_cards(PRODUCT_TEXT) is True


def test_ordered_product_cards_rejects_a_reordered_sequence():
    lines = PRODUCT_TEXT.splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    assert ordered_product_cards("\n".join(lines)) is False


def test_ordered_product_cards_rejects_a_missing_card():
    assert ordered_product_cards("\n".join(PRODUCT_TEXT.splitlines()[:-1])) is False


def test_make_scrape_arm_builds_blood_browser_and_bareweb():
    with patch("benchmarks.scraping.scrape_compare.subprocess.run", return_value=_completed("blood-browser 0.1.12\n")):
        blood = make_scrape_arm("blood-browser", blood_browser_bin="/tmp/blood-browser")
    with patch("benchmarks.scraping.scrape_compare.subprocess.run", return_value=_completed("bareweb 0.1.0\n")):
        bareweb = make_scrape_arm("bareweb", bareweb_bin="/tmp/bareweb")
    assert isinstance(blood, BloodBrowserArm)
    assert blood.name == "blood-browser"
    assert blood.version == "blood-browser 0.1.12"
    assert isinstance(bareweb, BarewebArm)
    assert bareweb.name == "bareweb"
    assert bareweb.version == "bareweb 0.1.0"


def test_make_scrape_arm_requires_a_binary_when_no_path_or_env(monkeypatch):
    monkeypatch.delenv("BLOOD_BROWSER_BIN", raising=False)
    monkeypatch.setattr(scrape_compare.shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="blood-browser"):
        make_scrape_arm("blood-browser")
    monkeypatch.delenv("BAREWEB_BIN", raising=False)
    with pytest.raises(SystemExit, match="bareweb"):
        make_scrape_arm("bareweb")


@pytest.mark.asyncio
async def test_blood_browser_commands_and_oracles():
    with patch("benchmarks.scraping.scrape_compare.subprocess.run", return_value=_completed("blood-browser 0.1.12\n")):
        arm = BloodBrowserArm("/tmp/blood-browser")

    def fake_run(command, **_kwargs):
        assert command[0] == "/tmp/blood-browser"
        sub, url = command[1], command[2]
        if url.endswith("/static"):
            assert sub == "markdown"
            return _completed(STATIC_TEXT)
        if url.endswith("/js-list"):
            assert sub == "html"
            return _completed(SKU_HTML)
        if "/pagination?page=" in url:
            assert sub == "html"
            page = int(url.rsplit("=", 1)[1])
            return _completed(PAGINATION_HTML[page])
        if url.endswith("/table"):
            assert sub == "html"
            return _completed(TABLE_HTML)
        if url.endswith("/assets"):
            assert sub == "markdown"
            return _completed(ASSETS_TEXT)
        raise AssertionError(url)

    with patch("benchmarks.scraping.scrape_compare.subprocess.run", side_effect=fake_run):
        ok, _out, detail = await arm.run_static("http://127.0.0.1:1")
        assert (ok, detail) == (True, "")
        ok, _out, detail = await arm.run_js_list("http://127.0.0.1:1")
        assert (ok, detail) == (True, "")
        ok, _out, detail = await arm.run_pagination("http://127.0.0.1:1")
        assert (ok, detail) == (True, "")
        ok, _out, detail = await arm.run_table("http://127.0.0.1:1")
        assert (ok, detail) == (True, "")
        ok, _out, detail = await arm.run_assets("http://127.0.0.1:1")
        assert (ok, detail) == (True, "")


@pytest.mark.asyncio
async def test_bareweb_commands_and_oracles():
    with patch("benchmarks.scraping.scrape_compare.subprocess.run", return_value=_completed("bareweb 0.1.0\n")):
        arm = BarewebArm("/tmp/bareweb")

    def fake_run(command, **_kwargs):
        assert command[:5] == ["/tmp/bareweb", "--headless", "--js", "--dump", "markdown"]
        url = command[5]
        if url.endswith("/static"):
            return _completed(STATIC_TEXT)
        if url.endswith("/js-list"):
            return _completed(PRODUCT_TEXT)
        if "/pagination?page=" in url:
            page = int(url.rsplit("=", 1)[1])
            return _completed(PAGINATION_TEXT[page])
        if url.endswith("/table"):
            return _completed(TABLE_TEXT)
        if url.endswith("/assets"):
            return _completed(ASSETS_TEXT)
        raise AssertionError(url)

    with patch("benchmarks.scraping.scrape_compare.subprocess.run", side_effect=fake_run):
        for method in ("run_static", "run_js_list", "run_pagination", "run_table", "run_assets"):
            ok, _out, detail = await getattr(arm, method)("http://127.0.0.1:1")
            assert (ok, detail) == (True, ""), method


def test_environment_records_blood_browser_and_bareweb_identity(tmp_path, monkeypatch):
    blood = tmp_path / "blood-browser"
    bareweb = tmp_path / "bareweb"
    blood.write_text("blood")
    bareweb.write_text("bareweb")
    with patch("benchmarks.scraping.scrape_compare.subprocess.run", return_value=_completed("blood-browser 0.1.12\n")):
        blood_arm = BloodBrowserArm(str(blood))
    with patch("benchmarks.scraping.scrape_compare.subprocess.run", return_value=_completed("bareweb 0.1.0\n")):
        bare_arm = BarewebArm(str(bareweb))
    environment = scrape_compare._environment(None, {}, None, None, blood_arm, bare_arm)
    assert environment["blood_browser"]["version"] == "blood-browser 0.1.12"
    assert environment["blood_browser"]["binary_sha256"]
    assert environment["bareweb"]["version"] == "bareweb 0.1.0"
    assert environment["bareweb"]["engine"] == "quickjs"
