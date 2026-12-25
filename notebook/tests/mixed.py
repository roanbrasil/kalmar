"""Exercise the mini-batch example with a partial last batch and real CUDA."""
import re
from uuid import uuid4
from playwright.sync_api import sync_playwright
from gpu_restart import server

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    for mode in ["--gpu","--cpu"]:
        with server("mixed-" + uuid4().hex, mode) as url:
            page = browser.new_page()
            page.on("dialog", lambda dialog: dialog.accept())
            page.goto(url)
            page.wait_for_selector("article")
            page.evaluate("lab('Mini-batches · cuBLAS')")
            assert page.evaluate("run(1)"), page.inner_text("body")[-1400:]
            out = page.evaluate("doc.cells[1].out")
            rows = re.findall(r'(Cuda\(0\)|Cpu) (\w+) · 30 steps · MSE ([\d.]+) → ([\d.]+)',out)
            print(rows,flush=True)
            assert len(rows) == (3 if mode == "--gpu" else 1),out[:200]
            assert page.locator("article svg").count() >= len(rows)
            for device, precision, first, last in rows:
                assert float(last)<float(first)
                if device=="Cuda(0)" and precision=="F32":
                    reference=float(last)
                assert abs(float(last)-reference)<(0.002 if precision!="F32" else 1e-5)
            page.evaluate("stopKernel()")
            page.close()
    browser.close()
