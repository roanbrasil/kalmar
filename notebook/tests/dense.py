"""Real dense AdamW updates, comparing all parameters and moments after restart."""
import math
import os
from pathlib import Path
import struct
from uuid import uuid4
from playwright.sync_api import sync_playwright
from gpu_restart import server

os.environ["KALMAR_CHECKPOINTS"] = "1"
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    checkpoints = []
    for mode, label in [("--gpu", "Cuda(0)"), ("--cpu", "Cpu")]:
        session = "dense-" + uuid4().hex
        path = Path(".kalmar") / (session + ".checkpoints") / "dense.adam"
        for epoch in [10, 20]:
            with server(session, mode) as url:
                page = browser.new_page()
                page.on("dialog", lambda dialog: dialog.accept())
                page.goto(url)
                page.wait_for_selector("article")
                if epoch == 10:
                    page.evaluate("lab('Dense · AdamW · CPU / CUDA')")
                assert page.evaluate("run(1)"), page.inner_text("body")[-1400:]
                out = page.evaluate("doc.cells[1].out")
                print(out.splitlines()[0], flush=True)
                assert f"{label} · epoch {epoch} " in out and "/checkpoints/" in out
                assert path.read_bytes().startswith(b"KLMADAM1")
                page.evaluate("async () => { while(writing||dirty) await new Promise(r=>setTimeout(r,50)); }")
                page.evaluate("stopKernel()")
                page.close()
        checkpoints.append(path.read_bytes())
    browser.close()
    gpu, cpu = checkpoints
    assert len(gpu) == len(cpu) and gpu[:80] == cpu[:80]
    for (a,), (b,) in zip(struct.iter_unpack("<d", gpu[80:]), struct.iter_unpack("<d", cpu[80:])):
        assert math.isclose(a, b, abs_tol=2e-6, rel_tol=2e-5), (a,b)
