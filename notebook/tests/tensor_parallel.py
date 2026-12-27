"""Run vocabulary-parallel decoding against the local CPU oracle on two GPUs."""
import os
from pathlib import Path
from uuid import uuid4
import requests
from gpu_restart import server
from playwright.sync_api import sync_playwright, expect

nodes = [line.split() for line in os.environ["KALMAR_TEST_NODES"].splitlines()]
assert len(nodes) == 2
os.environ["KALMAR_SPARK_CHECKS"] = "1"
session = "tensor-" + uuid4().hex
checkpoint = Path(".kalmar/" + session + ".json.decoder-v2")
with server(session, "--cpu") as url:
    base, key = url.split("#")

    def post(route, **payload):
        r = requests.post(base.rstrip("/") + "/api/" + route, json=payload,
                          headers={"x-kalmar-key": key}, timeout=90)
        assert r.ok, r.text[:250]
        return r.json()

    for heads, bf, text, prompt in [(1, False, "", "ABCD"),
                                    (2, True, "ABCDEFGHIJKLMNOPQ", "QA" * 70),
                                    (4, False, Path("README.md").read_text(), "Kalmar" * 30)]:
        data = post("cluster", nodes=nodes, steps=3, context=16, heads=heads,
                    bf16=bf, text=text, checkpoint="save")
        original = checkpoint.read_bytes()
        ref = post("generate", prompt=prompt, extended=True, count=128)
        result = post("tensor-generate", nodes=nodes, prompt=prompt, count=128)
        print(heads, bf, result["shards"], result["latencyMs"], flush=True)
        assert result["ids"] == ref["ids"] and result["text"] == ref["text"]
        left, right = result["shards"]
        assert left["start"] == 0 and left["end"] == right["start"]
        assert right["end"] == data["vocab"]
        assert left["columnStart"] == 0 and left["columnEnd"] == right["columnStart"] == 2
        assert right["columnEnd"] == 4
        assert sum(x["parameters"] for x in result["shards"]) == 96 + 4 * data["vocab"]
        portable = post("export-weights")["weights"]
        imported = post("generate", weights=portable, prompt=prompt, count=128, extended=True)
        assert imported["ids"] == ref["ids"]
        assert checkpoint.read_bytes() == original
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.wait_for_selector("article")
        page.click("#status")
        page.click("#decoderPanel summary")
        page.select_option("#decoderBackend", "tensor")
        page.fill("#tensorNodes", os.environ["KALMAR_TEST_NODES"])
        page.fill("#decoderPrompt", prompt)
        page.fill("#decoderCount", "128")
        page.click("#decoderCompare")
        expect(page.locator("#decoderSummary")).to_contain_text("128/128", timeout=90000)
        expect(page.locator("#decoderText")).to_have_text(ref["text"])
        for shard in result["shards"]:
            expect(page.locator("#decoderMetrics")).to_contain_text(shard["host"])
            expect(page.locator("#decoderMetrics")).to_contain_text(
                f'{shard["start"]}–{shard["end"] - 1}')
        page.fill("#tensorNodes", "host eth0\nhost eth1")
        page.click("#decoderRun")
        expect(page.locator("#decoderSummary")).to_contain_text("distinct SSH hosts")
        expect(page.locator("#decoderBackend")).to_have_value("tensor")
        expect(page.locator("#decoderRun")).to_be_enabled()
        assert not errors, errors
        browser.close()
    assert checkpoint.read_bytes() == original
checkpoint.unlink()
