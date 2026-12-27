"""Exercise Kalmar weight export, official SafeTensors interop and header-only inspection."""
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import requests
from playwright.sync_api import sync_playwright, expect
from safetensors import safe_open
from safetensors.numpy import save

url = Path(sys.argv[1]).read_text().strip()
base, key = url.split("#")
nodes = [line.split() for line in os.environ["KALMAR_TEST_NODES"].splitlines()]


def generate(weights=None):
    return requests.post(base.rstrip("/") + "/api/generate",
                         headers={"x-kalmar-key": key},
                         json=dict(prompt="ABCD", count=128, extended=True, weights=weights), timeout=30)


reference = generate().json()
with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    page.wait_for_selector("article")
    page.click("#status")
    page.click("#decoderPanel summary")
    path = Path(tmp) / "decoder.safetensors"
    with page.expect_download() as download:
        page.click("#weightExport")
    download.value.save_as(path)
    with safe_open(path, framework="numpy") as weights:
        metadata = weights.metadata()
        config = json.loads(metadata["kalmar.decoder.v1"])
        assert set(config) == {"alphabet", "rules", "context", "heads", "step", "bf16"}
        arrays = {name: weights.get_tensor(name) for name in weights.keys()}
        assert len(arrays) == 7
    for dtype in [np.float32, np.float16]:
        data = save({k: v.astype(dtype) for k, v in arrays.items()}, metadata=metadata)
        response = generate(base64.b64encode(data).decode())
        assert response.ok and response.json()["ids"] == reference["ids"]
    # Write BF16 payloads as raw upper halves, preserving the official header layout.
    raw = save({k: (v.view(np.uint32) >> 16).astype(np.uint16) for k, v in arrays.items()}, metadata=metadata)
    end = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:end])
    for name in arrays:
        header[name]["dtype"] = "BF16"
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    bf = len(encoded).to_bytes(8, "little") + encoded + raw[end:]
    assert generate(base64.b64encode(bf).decode()).json()["ids"] == reference["ids"]
    arrays["embedding"][0, 0] = np.nan
    assert generate(base64.b64encode(save(arrays, metadata=metadata)).decode()).status_code == 400
    assert generate(base64.b64encode(b"bad file").decode()).status_code == 400
    page.set_input_files("#weightFile", path)
    expect(page.locator("#weightStatus")).to_contain_text("kalmar.decoder.v1")
    page.fill("#decoderPrompt", "ABCD")
    page.fill("#decoderCount", "128")
    for backend in ("cuda", "tensor"):
        page.select_option("#decoderBackend", backend)
        if backend == "cuda":
            page.fill("#decoderHost", nodes[0][0])
        else:
            page.fill("#tensorNodes", os.environ["KALMAR_TEST_NODES"])
        page.click("#decoderCompare")
        expect(page.locator("#decoderRun")).to_be_enabled(timeout=90000)
        expect(page.locator("#decoderSummary")).to_contain_text("128/128")
        expect(page.locator("#decoderText")).to_have_text(reference["text"])
    huge = Path(tmp) / "large.safetensors"
    header = json.dumps({"large.weight": {"dtype": "BF16", "shape": [1048576, 4096],
                                          "data_offsets": [0, 2**33]}}).encode()
    header += b" " * (-len(header) % 8)
    with huge.open("wb") as f:
        f.write(len(header).to_bytes(8, "little") + header)
        f.truncate(f.tell() + 2**33)
    page.set_input_files("#weightFile", huge)
    expect(page.locator("#weightPreview")).to_contain_text("large.weight")
    expect(page.locator("#weightPreview")).to_contain_text("BF16")
    page.click("#weightReset")
    expect(page.locator("#weightPreview")).to_be_hidden()
    assert not errors, errors
    browser.close()
