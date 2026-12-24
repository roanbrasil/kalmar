"""Check real device switching, cancellation and a usable notebook after a Docker timeout."""
from pathlib import Path
import sys
from time import monotonic
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    page.set_default_timeout(90000)
    page.on("dialog", lambda d: d.accept())
    errors = []
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.goto(Path(sys.argv[1]).read_text().strip())
    page.wait_for_selector("article")
    assert page.evaluate("prepare()")
    page.click("#status")
    assert page.input_value("#device")=="cpu"
    page.select_option("#device","gpu")
    page.click("#applyDevice")
    expect(page.locator("#cancelDevice")).to_be_visible()
    assert not page.evaluate("busy")
    page.click("#cancelDevice")
    expect(page.locator("#applyDevice")).to_be_enabled()
    print("cancel",page.inner_text("#deviceMessage"))
    page.wait_for_timeout(400)
    page.select_option("#device","gpu")
    start=monotonic()
    page.click("#applyDevice")
    expect(page.locator("#applyDevice")).to_be_enabled(timeout=21000)
    print(round(monotonic()-start,1),"seconds",page.inner_text("#status"),page.inner_text("#deviceMessage"))
    assert not page.evaluate("busy")
    page.keyboard.press("Escape")
    page.evaluate("lab('CPU / NVIDIA · Tensor')")
    page.evaluate("allCells()")
    cells=page.evaluate("doc.cells.filter(c=>c.kind==='rust')")
    print([c.get("out") for c in cells])
    assert len(cells)==3 and all(c.get("ok") for c in cells)
    page.reload()
    page.wait_for_selector("article")
    assert page.evaluate("prepare()")
    page.click("#status")
    assert page.input_value("#device")=="gpu"
    assert not errors, errors
    browser.close()
