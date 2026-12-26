"""Compare resumed and uninterrupted BF16 training on user-selected SSH nodes."""
import os
from pathlib import Path
from uuid import uuid4
from playwright.sync_api import sync_playwright, expect
from gpu_restart import server

os.environ["KALMAR_SPARK_CHECKS"] = "1"
context = int(os.environ.get("KALMAR_TEST_CONTEXT", "4"))
session = "resume-" + uuid4().hex
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    history = []
    for mode in ["save", "resume", ""]:
        with server(session,"--cpu") as url:
            page = browser.new_page()
            page.on("dialog",lambda dialog: dialog.accept())
            page.goto(url)
            page.wait_for_selector("article")
            page.click("#status")
            page.click("#clusterPanel summary")
            page.fill("#clusterNodes",os.environ["KALMAR_TEST_NODES"])
            page.fill("#clusterSteps","3" if mode else "6")
            page.select_option("#clusterHeads","2")
            page.select_option("#clusterContext", str(context))
            page.check("#clusterBF")
            page.set_input_files("#clusterData","README.md")
            page.select_option("#clusterCheckpoint",mode)
            with page.expect_response("**/api/cluster",timeout=90000) as response:
                page.click("#clusterTrain")
            result=response.value
            assert result.ok,result.text()
            data=result.json()
            print(data,flush=True)
            assert data["context"] == context
            assert data["merges"]>0 and data["maxError"]<1e-4
            expect(page.locator("#clusterStats")).to_contain_text("°C",timeout=10000)
            expect(page.locator("#clusterChart svg")).to_be_visible()
            if mode:
                history.extend(data["losses"])
            else:
                assert history==data["losses"]
            page.close()
    # Reopen without SSH and verify that generation neither trains nor rewrites the file.
    os.environ["KALMAR_SPARK_CHECKS"] = "0"
    state = Path(".kalmar/"+session+".json.decoder-v2")
    original = state.read_bytes()
    with server(session,"--cpu") as url:
        page = browser.new_page()
        page.goto(url)
        page.wait_for_selector("article")
        page.click("#status")
        page.click("#decoderPanel summary")
        for prompt in ["", "Kalmar"]:
            page.fill("#decoderPrompt", prompt)
            page.locator("#decoderExtended").set_checked(bool(prompt))
            with page.expect_response("**/api/generate") as event:
                page.click("#decoderRun")
            result = event.value.json()
            assert result["step"] == 6 and len(result["ids"]) == 16
            assert result["context"] == (128 if prompt else context)
            if not prompt:
                assert result["ids"][0] == data["prediction"]
            expect(page.locator("#decoderText")).to_have_text(result["text"])
        assert state.read_bytes() == original
        page.close()
    browser.close()
Path(".kalmar/"+session+".json.decoder-v2").unlink()
