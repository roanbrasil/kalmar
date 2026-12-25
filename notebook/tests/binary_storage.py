"""Transfer a >1 MiB Adam file across CPU and CUDA sessions without browser JSON."""
from pathlib import Path
from uuid import uuid4
import os
from playwright.sync_api import sync_playwright
from gpu_restart import server

session = "binary-" + uuid4().hex
file = Path(".kalmar") / (session + ".checkpoints") / "large.adam"
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    for enabled, device, source in [
        ("0", "--cpu", 'assert!(!std::path::Path::new("/checkpoints").exists());'),
        ("1", "--cpu", '''
            let mut p: nn::Params = nn::Params::new(42);
            p.add(Tensor::ones(vec![256,256]));
            let mut model: nn::TrainingState = nn::TrainingState::resume(None,p,0.001)?;
            model.linear_epoch(active_device(), &Tensor::ones(vec![2,256]), &Tensor::ones(vec![2,256]))?;
            model.save_binary("/checkpoints/large.adam")?;
        '''),
        ("1", "--gpu", '''
            let mut loaded: nn::TrainingState = nn::TrainingState::load_binary("/checkpoints/large.adam", 2000000)?;
            assert_eq!(loaded.steps(), 1);
            assert_eq!(loaded.losses(), &[65025.0]);
            loaded.dense_epoch(active_device(), &Tensor::ones(vec![2,256]), &Tensor::ones(vec![2,256]))?;
            assert_eq!(loaded.steps(), 2);
            assert!(loaded.losses()[1] < loaded.losses()[0]);
            loaded.save_binary("/checkpoints/large.adam")?;
        '''),
    ]:
        os.environ["KALMAR_CHECKPOINTS"] = enabled
        with server(session, device) as url:
            page = browser.new_page()
            page.goto(url)
            page.wait_for_selector("article")
            assert page.evaluate("prepare()")
            assert page.evaluate("gpuMode") == (device == "--gpu")
            result = page.evaluate("s=>api('run',s)", source)
            assert result["ok"], result
            if enabled == "1":
                assert file.stat().st_size > 1024 * 1024
                print(device, file.stat().st_size, flush=True)
            page.evaluate("stopKernel()")
            page.close()
    browser.close()
file.unlink()
