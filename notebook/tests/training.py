"""Real Evcxr training across server and browser restarts."""
from uuid import uuid4
from playwright.sync_api import sync_playwright
from gpu_restart import server

session = "training-" + uuid4().hex
with sync_playwright() as pw:
    for end in [10, 20]:
        with server(session, "--cpu") as url:
            browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
            page = browser.new_page()
            page.on("dialog", lambda dialog: dialog.accept())
            page.on("pageerror", lambda error: print(error))
            page.goto(url)
            page.wait_for_selector("article")
            if end == 10:
                page.evaluate("lab('Adam · XOR')")
            assert page.evaluate("run(1)"), page.inner_text("body")[-1200:]
            output = page.evaluate("doc.cells[1].out")
            assert f"epoch {end} ·" in output, output
            print(next(line for line in output.splitlines() if f"epoch {end} ·" in line), flush=True)
            if end == 20:
                saved = page.evaluate("doc.snapshots[0].hex")
                page.evaluate("""doc.cells[1].source += '\\ncompile_error!("stop");'""")
                assert not page.evaluate("run(1)")
                assert page.evaluate("doc.snapshots[0].hex") == saved
            page.evaluate("stopKernel()")
            browser.close()
