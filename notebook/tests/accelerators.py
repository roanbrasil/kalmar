"""Exercise both configured physical CUDA workers and the active local kernel in a disposable notebook."""
from pathlib import Path
import sys
import os
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    page.set_default_timeout(120000)
    page.on("dialog", lambda d: d.accept())
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path(sys.argv[1]).read_text().strip())
    page.wait_for_selector("article")
    page.click("#status")
    assert page.input_value("#workerHost")==""
    for host in [os.environ["KALMAR_SPARK1"], os.environ["KALMAR_SPARK2"]]:
        page.fill("#workerHost", host)
        page.click("#checkWorker")
        report = page.locator("#sparkReport")
        expect(report).to_contain_text(f"{host} · GPU 0", timeout=75000)
        expect(report).to_contain_text("cuBLAS SGEMM")
        print(report.inner_text(), flush=True)
    page.keyboard.press("Escape")
    assert page.evaluate("prepare()"), page.inner_text("#msg")
    page.evaluate("lab('CPU / NVIDIA · Tensor')")
    page.evaluate("allCells()")
    cells = page.evaluate("doc.cells.filter(c=>c.kind==='rust')")
    print([c.get("out") for c in cells], flush=True)
    assert len(cells)==3 and all(c.get("ok") for c in cells)
    assert not errors, errors
    browser.close()
