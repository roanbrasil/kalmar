"""Run on a disposable CPU session with a CUDA kernel available. Uses real Evcxr."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    page.set_default_timeout(60000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("dialog", lambda dialog: dialog.accept())
    page.goto(Path(sys.argv[1]).read_text().strip())
    page.wait_for_selector("article")
    assert page.evaluate("prepare()")
    assert not page.evaluate("gpuMode")

    def run(source):
        result = page.evaluate("src => api('run',src)", source)
        assert result["ok"], result
        return result["out"]

    def click(selector):
        page.click(selector)
        expect(page.locator("#status")).to_contain_text("Rust", timeout=30000)
        message = page.inner_text("#snapshotMessage")
        print(selector, message[:150], flush=True)
        assert message and "error" not in message.lower()

    page.evaluate("lab('Energia solar')")
    run('let mut weights: nn::Params = nn::Params::new(42); weights.add_uniform(vec![8,3], 0.25); let features: Tensor = Tensor::ones(vec![8,3]);')
    original = run('println!("{}", weights.checkpoint_hex()?);')
    page.click("#inspector summary")
    for name in ["features", "weights"]:
        click(f'[data-capture="{name}"]')
    expect(page.locator("[data-restore]")).to_have_count(2)
    page.evaluate("checkpoint(true)")
    page.locator("#snapshots button:last-child").first.click()
    expect(page.locator("[data-restore]")).to_have_count(1)
    page.evaluate("document.querySelector('#versions button').click()")
    expect(page.locator("[data-restore]")).to_have_count(2)
    page.evaluate("lab('CPU / NVIDIA · Tensor')")
    expect(page.locator("[data-restore]")).to_have_count(0)
    page.evaluate("async () => { while (writing || dirty) await new Promise(r=>setTimeout(r,50)); }")
    page.reload()
    page.wait_for_selector("article")
    assert page.evaluate("prepare()")
    page.evaluate("lab('Energia solar')")
    page.click("#inspector summary")
    expect(page.locator("[data-restore]")).to_have_count(2)
    page.click("#status")
    page.select_option("#device", "gpu")
    page.click("#applyDevice")
    expect(page.locator("#applyDevice")).to_be_enabled(timeout=25000)
    assert page.evaluate("gpuMode"),page.inner_text("#deviceMessage")
    page.keyboard.press("Escape")
    assert not page.evaluate("(async()=> (await bindings()).has('features'))()")
    for name in ["features", "weights"]:
        click(f'[data-restore="{name}"]')
    assert run('println!("{}", weights.checkpoint_hex()?);') == original
    run('weights.add_uniform(vec![2,2],0.5); assert_eq!(weights.numel(),28);')
    out = run('let z: Tensor = device_matmul(&features, &Tensor::ones(vec![3,2]), execution::Precision::F32)?; assert_eq!(z.data(), &[3.;16]); println!("{:?}", active_device());')
    assert "Cuda(0)" in out, out
    with page.expect_download() as dl:
        page.click(".saveButton")
    assert "snapshots" not in json.loads(dl.value.path().read_text())
    assert not errors,errors
    print("CPU → example switch → reload → CUDA restore and GEMM passed")
    browser.close()
