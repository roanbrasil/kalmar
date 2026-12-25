"""Check live loss plots on both real engines."""
from uuid import uuid4
from playwright.sync_api import sync_playwright
from gpu_restart import server

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    for mode, label in [("--gpu", "Cuda(0)"), ("--cpu", "Cpu")]:
        with server("linear-" + uuid4().hex, mode) as url:
            page = browser.new_page()
            page.on("dialog", lambda dialog: dialog.accept())
            page.on("pageerror", lambda error: print(error))
            page.goto(url)
            page.wait_for_selector("article")
            page.evaluate("lab('Adam · CPU / CUDA')")
            page.evaluate("""() => {
              window.points = [];
              const renderChart = chart;
              chart = (o, s) => { points.push(s.data.values.length); renderChart(o,s); };
            }""")
            assert page.evaluate("run(1)"), page.inner_text("body")[-900:]
            out = page.evaluate("doc.cells[1].out")
            print(out[:75], flush=True)
            assert label + " · epoch 5" in out
            assert page.evaluate("points") == [1,2,3,4,5]
            assert page.locator("article svg").count()
            page.evaluate("stopKernel()")
            page.close()
    browser.close()
