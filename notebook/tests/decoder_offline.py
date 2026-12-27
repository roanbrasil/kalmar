"""Verify recovery from an unreachable SSH host in a saved Rustbook session."""
import sys
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

url, host, prompt = sys.argv[1:]
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(Path(url).read_text().strip())
    page.wait_for_selector("article")
    page.click("#status")
    page.click("#decoderPanel summary")
    page.fill("#decoderPrompt", prompt)
    page.select_option("#decoderBackend", "cuda")
    page.fill("#decoderHost", host)
    with page.expect_response("**/api/generate", timeout=40000) as failed:
        page.click("#decoderRun")
    assert not failed.value.ok
    expect(page.locator("#decoderSummary")).to_contain_text("SSH")
    expect(page.locator("#decoderBackend")).to_have_value("cuda")
    expect(page.locator("#decoderHost")).to_have_value(host)
    expect(page.locator("#decoderRun")).to_be_enabled()
    expect(page.locator("#decoderText")).to_be_empty()
    page.select_option("#decoderBackend", "CPU")
    with page.expect_response("**/api/generate") as local:
        page.click("#decoderRun")
    assert local.value.ok and local.value.json()["cuda"] is None
    expect(page.locator("#decoderText")).to_have_text(local.value.json()["text"])
    assert not errors, errors
    browser.close()
