"""Run the training control example in a disposable browser session."""
from uuid import uuid4
from playwright.sync_api import sync_playwright
from gpu_restart import server

with sync_playwright() as pw, server("controls-" + uuid4().hex, "--cpu") as url:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    page.on("dialog", lambda dialog: dialog.accept())
    page.goto(url)
    page.wait_for_selector("article")
    page.evaluate("lab('AdamW · Training controls')")
    assert page.evaluate("run(1)"), page.inner_text("body")[-1500:]
    out = page.evaluate("doc.cells[1].out")
    print(out.splitlines()[0])
    assert "4 steps" in out and "clipped: 4" in out
    assert page.locator("article svg").count() >= 2
    page.evaluate("stopKernel()")
    browser.close()
