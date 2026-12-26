"""Two real SSH workers. Hostnames and interfaces are provided by the test runner."""
import os
from uuid import uuid4
from playwright.sync_api import expect, sync_playwright
from gpu_restart import server

os.environ["KALMAR_SPARK_CHECKS"] = "1"
nodes = "\n".join(f"{os.environ[f'KALMAR_SPARK{i}']} {os.environ[f'KALMAR_NIC{i}']}" for i in (1,2))
with sync_playwright() as pw, server("cluster-" + uuid4().hex,"--cpu") as url:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(url)
    page.wait_for_selector("article")
    page.click("#status")
    page.click("#clusterPanel summary")
    expect(page.locator("#clusterNodes")).to_have_value("")
    page.click("#clusterTrain")
    expect(page.locator("#clusterResult")).to_contain_text("2 to 4")
    page.fill("#clusterNodes",nodes)
    with page.expect_response("**/api/cluster", timeout=90000) as event:
        page.click("#clusterTrain")
    response=event.value
    assert response.ok, response.text()
    result=response.json()
    print(result)
    assert len(result["losses"])==12 and result["losses"][0]>result["losses"][-1]
    assert result["maxError"]<1e-4 and result["ranks"]==2
    expect(page.locator("#clusterChart svg")).to_be_visible()
    expect(page.locator("#clusterTrain")).to_be_enabled()
    assert not errors,errors
    browser.close()
