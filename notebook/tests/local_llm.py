"""Chrome regression for a server configured with Qwen2.5-0.5B-Instruct."""
import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

url = Path(sys.argv[1]).read_text().strip()
base, key = url.split("#")
endpoint = base.rstrip("/") + "/api/local-complete"
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    assert page.request.post(endpoint, data={}).status == 403
    for body in ({"count": 65}, {"count": 1, "path": "/tmp"}):
        response = page.request.post(endpoint, headers={"x-kalmar-key": key},
                                     data={"prompt": "Hi", **body})
        assert response.status == 400, response.status
    page.goto(url)
    page.wait_for_selector("article")
    page.click("#status")
    page.click("#localLlm summary")
    page.fill("#localPrompt", "Rust is a programming language")
    page.fill("#localCount", "8")
    progress = page.locator("#localProgress")
    with page.expect_response(endpoint, timeout=60000) as stream:
        page.click("#localRun")
    expect(progress).to_contain_text("tok/s", timeout=90000)
    events = list(map(json.loads, stream.value.text().splitlines()))
    assert [e["tokens"] for e in events[:-1]] == list(range(1, 9))
    result = events[-1]["result"]
    assert result["ids"] == [429, 572, 3465, 553, 279, 33789, 4377, 5007]
    assert page.inner_text("#localText").strip() == result["text"].strip()
    print(progress.inner_text())
    page.fill("#localCount", "64")
    page.click("#localRun")
    expect(progress).to_contain_text("/64 tokens", timeout=60000)
    page.click("#localStop")
    expect(page.locator("#localRun")).to_be_enabled()
    expect(page.locator("#localStop")).to_be_disabled()
    assert page.inner_text("#localText").strip()
    assert not errors, errors
    print(progress.inner_text())
    browser.close()
