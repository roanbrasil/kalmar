"""Compare local decoding and an explicitly selected SSH CUDA host on a saved session."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

url, host, prompt = sys.argv[1:]
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path(url).read_text().strip())
    page.wait_for_selector("article")
    page.click("#status")
    page.click("#decoderPanel summary")
    page.fill("#decoderPrompt", prompt)
    page.fill("#decoderCount", "128")
    page.check("#decoderExtended")
    for target in [None, host, "-invalid"]:
        if target:
            page.select_option("#decoderBackend", "cuda")
            page.fill("#decoderHost", target)
        with page.expect_response("**/api/generate", timeout=45000) as event:
            page.click("#decoderRun")
        response = event.value
        if target == "-invalid":
            assert not response.ok
            expect(page.locator("#decoderBackend")).to_have_value("cuda")
            expect(page.locator("#decoderText")).to_be_empty()
            expect(page.locator("#decoderRun")).to_be_enabled()
            break
        assert response.ok, response.text()
        result = response.json()
        assert result["host"] == target and result["context"] == 128
        assert len(result["ids"]) == 128
        if target:
            assert reference == result["ids"]
            expect(page.locator("#decoderSummary")).to_contain_text("CUDA · " + host)
        else:
            reference = result["ids"]
    assert not errors, errors
    browser.close()
