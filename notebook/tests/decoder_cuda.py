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
            assert result["cuda"]["totalBytes"] >= result["cuda"]["freeBytes"]
            assert result["cuda"]["deviceMicros"] > 0
            assert result["tokensPerSecond"] > 0 and result["latencyMs"] > 0
            expect(page.locator("#decoderSummary")).to_contain_text("CUDA · " + host)
            samples = []
            def record(event):
                if event.url.endswith("/api/generate"):
                    samples.append(event)
            page.on("response", record)
            page.click("#decoderCompare")
            expect(page.locator("#decoderSummary")).to_contain_text("128/128", timeout=90000)
            expect(page.locator("#decoderMetrics tr")).to_have_count(4)
            assert len(samples) == 3
            assert samples[0].json()["cuda"] is None
            gpu = samples[-1].json()["cuda"]
            assert gpu["cacheHit"] and gpu["connectionReused"]
            assert gpu["requestBytes"] in (1, 5524)
            expect(page.locator("#decoderMetrics")).to_contain_text(str(gpu["requestBytes"]) + " B")
            page.remove_listener("response", record)
            page.fill("#decoderPrompt", prompt + prompt)
            with page.expect_response("**/api/generate", timeout=45000) as changed:
                page.click("#decoderRun")
            refreshed = changed.value.json()["cuda"]
            assert not refreshed["cacheHit"]
            assert refreshed["requestBytes"] == (533 if gpu["requestBytes"] == 1 else 5524)
        else:
            reference = result["ids"]
    assert not errors, errors
    browser.close()
