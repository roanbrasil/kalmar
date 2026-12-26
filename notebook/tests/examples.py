"""Test saved examples in a disposable, running Kalmar session."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
import json
import sys

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page(viewport={"width":1440,"height":960})
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("dialog", lambda d: d.accept())
    runs = []
    page.on("request", lambda r: runs.append(1) if r.url.endswith("/api/run") else None)
    page.goto(Path(sys.argv[1]).read_text().strip())
    page.wait_for_selector("article")
    print("ready", flush=True)
    assert page.evaluate("prepare()")
    page.evaluate("lab('Energia solar')")
    page.evaluate("allCells()")
    assert not page.locator("output.err").count()
    assert page.locator("output circle").count()==12
    print("solar",len(runs),flush=True)
    snapshot = page.evaluate("doc.cells")
    requests = len(runs)
    page.evaluate("tutorial()")
    expect(page.locator("#titlebox")).to_have_value("Transformer · encoder and decoder")
    page.evaluate("async()=>{while(writing||dirty)await new Promise(r=>setTimeout(r,50))}")
    page.reload()
    page.wait_for_selector("article")
    page.evaluate("lab('Energia solar')")
    assert snapshot==page.evaluate("doc.cells")
    assert len(runs)==requests
    assert page.locator("output circle").count()==12
    print("outputs restored after reload with zero reruns",flush=True)
    with page.expect_download() as dl:
        page.click(".saveButton")
    assert dl.value.suggested_filename.endswith(".irstnb")
    book=json.loads(dl.value.path().read_text())
    assert book["language"]=="rust" and "examples" not in book
    page.evaluate("tutorial()")
    page.evaluate("allCells()")
    assert not page.locator("output.err").count()
    assert page.evaluate("doc.cells.filter(c=>c.kind==='rust'&&c.ok).length")==12
    print("Transformer 12 cells",flush=True)
    page.set_input_files("#openfile",dict(name="solar.irstnb",mimeType="application/json",buffer=json.dumps(book).encode()))
    expect(page.locator("#titlebox")).to_have_value("Energia solar")
    assert page.locator("output circle").count()==12
    assert not errors,errors
    print("native import/export OK")
    page.set_input_files("#openfile","notebook/samples/training-controls.irstnb")
    expect(page.locator("#titlebox")).to_have_value("AdamW · Training controls")
    page.evaluate("allCells()")
    assert page.evaluate("doc.cells[1].ok"),page.evaluate("doc.cells[1].out")
    assert page.locator("article svg").count()>=2
    print("training notebook OK",flush=True)
    browser.close()
