"""Exercise cold start, saved placement and example changes with a physical CUDA device."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
from urllib.request import Request, urlopen
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright


@contextmanager
def server(session, *options):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        ["bash", "notebook/start.sh", *options],
        env=dict(os.environ, KALMAR_SESSION=session, KALMAR_PORT=str(port)),
        stdout=subprocess.PIPE, text=True,
    )
    try:
        url = process.stdout.readline().strip()
        assert url.startswith(f"http://127.0.0.1:{port}/#")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


def verify():
    session = "gpu-restart-" + uuid4().hex
    with server(session, "--gpu") as url:
        # Send the first request before Evcxr and cuBLAS have initialized.
        base, key = url.split("#")
        request = Request(base + "api/warm", data=b"", headers={"x-kalmar-key": key})
        with urlopen(request, timeout=35) as response:
            warm = json.load(response)
        assert warm["gpu"] and warm["preferred"] == "gpu", warm
        print("First warm response verified CUDA")
    assert Path(f".kalmar/{session}.json.device").read_text() == "gpu"

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
        page = browser.new_page()
        page.set_default_timeout(60000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("dialog", lambda dialog: dialog.accept())
        with server(session) as url:
            page.goto(url)
            page.wait_for_selector("article")
            assert page.evaluate("prepare()")
            expect(page.locator("#status")).to_contain_text("GPU")
            page.evaluate("lab('CPU / NVIDIA · Tensor')")
            page.evaluate("allCells()")
            cells = page.evaluate("doc.cells.filter(c => c.kind === 'rust')")
            assert len(cells) == 3 and all(c.get("ok") for c in cells), cells
            assert "Cuda(0)" in cells[0]["out"]
            print([c["out"] for c in cells])
            page.evaluate("lab('Energia solar')")
            page.evaluate("lab('CPU / NVIDIA · Tensor')")
            expect(page.locator("#status")).to_contain_text("GPU")
            page.click("#status")
            expect(page.locator("#device")).to_have_value("gpu")
            expect(page.locator("#utilization")).to_contain_text("VRAM", timeout=20000)
            print(page.inner_text("#utilization"))
            assert not errors, errors
        browser.close()
    print("Saved CUDA placement survived server restart, tensor execution and example changes")


if __name__ == "__main__":
    verify()
