"""Run against a disposable local CPU session with CUDA available."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--disable-dev-shm-usage"])
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: (errors.append(str(e)), print(str(e)[:160])))
    page.on("response", lambda r: print(r.url.split("/")[-1].split("#")[0], r.status))
    page.on("dialog", lambda d: d.accept())
    page.set_default_timeout(180000)
    url = Path(sys.argv[1]).read_text().strip()
    page.goto(url.replace("#", "?device=gpu#", 1))
    page.wait_for_selector("article")
    assert page.evaluate("prepare()")
    assert page.evaluate("!gpuMode")
    expect(page.locator("#compute")).to_be_visible()
    assert page.input_value("#device")=="gpu"
    assert "device=gpu" not in page.url
    page.keyboard.press("Escape")
    page.click("#status")
    assert page.input_value("#device")=="cpu"
    page.select_option("#device","gpu")
    page.click("#applyDevice")
    expect(page.locator("#applyDevice")).to_be_enabled(timeout=180000)
    print(page.inner_text("#deviceMessage"), flush=True)
    assert page.evaluate("gpuMode") and page.input_value("#device") == "gpu"
    expect(page.locator("#utilization")).to_contain_text("VRAM",timeout=60000)
    print(page.inner_text("#utilization"), flush=True)
    page.keyboard.press("Escape")
    page.reload()
    page.wait_for_selector("article")
    assert page.evaluate("prepare() && gpuMode")
    assert page.input_value("#device") == "gpu"
    sample = dict(format="kalmar", version=1, language="rust", title="CUDA", cells=[
        dict(kind="rust",source='gpu("gemm",37)?;')])
    page.set_input_files("#openfile",dict(name="cuda.irstnb",mimeType="application/json",buffer=json.dumps(sample).encode()))
    expect(page.locator("#titlebox")).to_have_value("CUDA")
    page.click('button[onclick="allCells()"]')
    expect(page.locator("article output")).not_to_be_empty(timeout=90000)
    print(page.evaluate("String(doc.cells[0].out).slice(0,240)"),flush=True)
    assert page.evaluate("doc.cells[0].ok")
    with page.expect_download() as dl:
        page.click(".saveButton")
    assert dl.value.suggested_filename=="CUDA.irstnb"
    assert json.loads(dl.value.path().read_text())["cells"][0]["source"]==sample["cells"][0]["source"]
    page.click("#status")
    assert page.input_value("#device")=="gpu"
    page.select_option("#device","cpu")
    page.click("#applyDevice")
    expect(page.locator("#applyDevice")).to_be_enabled(timeout=180000)
    assert page.evaluate("!gpuMode") and page.input_value("#device")=="cpu"
    assert not errors, errors
    print("CPU → GPU → reload → GEMM → .irstnb → CPU passed")
    browser.close()
