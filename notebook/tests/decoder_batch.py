"""Test a saved ABCD decoder session and two explicitly selected SSH hosts."""
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from playwright.sync_api import sync_playwright, expect

session, *hosts = sys.argv[1:]
assert len(hosts) == 2
url = Path(session).read_text().strip()
base, key = url.split("#")


def request(route, **payload):
    return urlopen(Request(base.rstrip("/") + "/api/" + route, json.dumps(payload).encode(),
                           {"x-kalmar-key": key}), timeout=60)


prompts = ["ABCD", "BCDA", "ABCD" * 1024, "CDAB"]
references = []
for prompt in prompts:
    with request("generate", prompt=prompt, count=65, extended=True) as response:
        references.append(json.load(response))

for nodes in [[], hosts]:
    seen = [0] * len(prompts)
    with request("generate-stream", hosts=nodes, prompts=prompts, count=65) as response:
        assert response.headers.get_content_type() == "application/x-ndjson"
        for line in response:
            event = json.loads(line)
            assert "error" not in event, event
            i = event["index"]
            seen[i] = min(seen[i] + 16, 65)
            assert event["ids"] == references[i]["ids"][:seen[i]]
            assert event["host"] == (nodes[i % 2] if nodes else None)
            assert event["done"] == (seen[i] == 65)
            if event["done"]:
                assert event["text"] == references[i]["text"]
            print(i, seen[i], round(event["elapsedMs"]), flush=True)
    assert seen == [65] * len(prompts)

with request("generate-stream", hosts=hosts, prompts=["?", "ABCD"], count=3) as response:
    events = sorted(map(json.loads, response), key=lambda e: e["index"])
    assert "error" in events[0] and events[1]["ids"] == references[0]["ids"][:3]

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.wait_for_selector("article")
    page.click("#status")
    page.click("#batchPanel summary")
    page.select_option("#batchDevice", "cuda")
    page.fill("#batchHosts", ", ".join(hosts))
    page.fill("#batchCount", "65")
    page.fill("#batchPrompts", "\n".join(prompts))
    page.click("#batchRun")
    expect(page.locator("#batchStatus")).to_have_text("4 / 4", timeout=60000)
    for index, result in enumerate(references):
        row = page.locator("#batchRows section").nth(index)
        expect(row.locator("strong")).to_contain_text(hosts[index % 2])
        expect(row.locator("pre")).to_have_text(result["text"])
    page.fill("#batchCount", "128")
    page.fill("#batchPrompts", "ABCD\n" * 16)
    page.click("#batchRun")
    expect(page.locator("#batchRows pre").first).not_to_be_empty()
    page.click("#batchStop", timeout=5000)
    expect(page.locator("#batchRun")).to_be_enabled()
    expect(page.locator("#batchRows pre").first).not_to_be_empty()
    assert not errors, errors
    browser.close()
