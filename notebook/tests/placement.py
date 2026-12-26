"""Check device selection, failure reasons and per-cell placement against a scripted server."""
from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright, expect

web = Path(__file__).resolve().parents[1] / "web"
MISMATCH = "NVIDIA driver mismatch: loaded 595.99.02, installed 595.112. Restart the computer."
state = {"gpu": False, "preferred": "cpu", "error": None, "driver": MISMATCH}
devices = []


def serve(route):
    path = route.request.url.split("localhost/")[-1].split("#")[0].split("?")[0]
    if path == "api/load":
        return route.fulfill(json={"gpu": state["gpu"], "preferred": state["preferred"],
            "startupError": state["error"], "doc": {"title": "Placement", "revision": 1, "cells": [
                {"kind": "rust", "source": "device_matmul"}, {"kind": "rust", "source": "1+1"}]}})
    if path == "api/warm":
        return route.fulfill(json={"gpu": state["gpu"], "preferred": state["preferred"],
            "startupError": state["error"]})
    if path == "api/device":
        devices.append(route.request.post_data)
        state["preferred"] = devices[-1]
        if devices[-1] == "gpu" and state["driver"]:
            state["error"] = state["driver"]
            return route.fulfill(status=400, body=state["driver"])
        state.update(gpu=devices[-1] == "gpu", error=None)
        return route.fulfill(json={"gpu": state["gpu"]})
    if path == "api/run":
        used = state["gpu"] and "device" in route.request.post_data
        return route.fulfill(json={"ok": True, "out": "done", "device": {
            "kernel": "gpu" if state["gpu"] else "cpu", "operations": 2 if used else 0,
            "names": ["<b>RTX 3080"] if used else [], "remote": False}})
    if path == "api/metrics":
        return route.fulfill(json={"cpu": 3, "gpus": [], "gpuError": state["driver"]})
    if path.startswith("api/"):
        return route.fulfill(body="null", content_type="application/json")
    file = web / (path or "index.html")
    return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)


with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=which("google-chrome") or which("chromium"))
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    page.set_default_timeout(10000)
    errors, answers = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def dialog(d):
        d.accept() if answers.pop(0) else d.dismiss()

    page.on("dialog", dialog)
    page.route("**/*", serve)
    page.goto("http://localhost/#test")
    page.wait_for_selector("article")
    assert page.evaluate("prepare()")
    status, alert, device = map(page.locator, ("#status", "#gpuAlert", "#device"))
    expect(alert).to_be_hidden()
    page.click("#status")
    expect(page.locator("#applyDevice")).to_be_hidden()

    # Declining the confirmation restores the selector and never calls the server.
    answers.append(False)
    page.select_option("#device", "gpu")
    expect(device).to_have_value("cpu")
    assert not devices

    # Choosing GPU is enough. A failure stays visible, explained, and can be retried.
    answers.append(True)
    page.select_option("#device", "gpu")
    expect(page.locator("#deviceMessage")).to_contain_text("restart the computer")
    expect(page.locator("#deviceMessage")).to_contain_text("595.99.02 → 595.112")
    expect(page.locator("#applyDevice")).to_be_visible()
    expect(page.locator("#utilization")).to_contain_text("driver mismatch")
    page.keyboard.press("Escape")
    expect(status).to_contain_text("CPU")
    expect(status).to_have_class("degraded")
    expect(alert).to_contain_text("Cells run on the CPU")
    page.evaluate("run(0)")
    expect(page.locator(".device").first).to_have_text("CPU")
    expect(alert).to_be_visible()
    page.reload()
    page.wait_for_selector("article")
    expect(alert).to_contain_text("restart the computer")
    if out := __import__("os").environ.get("KALMAR_SHOTS"):
        page.evaluate("run(0)")
        page.screenshot(path=out + "/failure.png")

    # Withdrawing the request keeps the running kernel, so nothing to confirm.
    page.click("#status")
    page.select_option("#device", "cpu")
    expect(alert).to_be_hidden()
    assert not answers

    # A working GPU: only cells with confirmed CUDA operations are labelled GPU.
    state["driver"] = None
    answers.append(True)
    page.select_option("#device", "gpu")
    expect(status).to_contain_text("GPU")
    page.keyboard.press("Escape")
    page.evaluate("run(0)")
    page.evaluate("run(1)")
    expect(page.locator(".device").nth(0)).to_have_text("GPU · <b>RTX 3080 · 2 CUDA")
    expect(page.locator(".device").nth(1)).to_have_text("CPU")
    if out:
        page.screenshot(path=out + "/gpu.png")
    assert devices == ["gpu", "cpu", "gpu"], devices
    assert not errors and not answers, (errors, answers)
    browser.close()
print("OK: selection, refusal, driver reason, retry, reload, withdrawal, per-cell placement")
