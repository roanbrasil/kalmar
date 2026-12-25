"""Measure the same four epochs in the same warmed CUDA kernel, excluding compilation."""
from uuid import uuid4
from playwright.sync_api import sync_playwright
from gpu_restart import server

with sync_playwright() as pw, server("resident-" + uuid4().hex, "--gpu") as url:
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
    page = browser.new_page()
    page.goto(url)
    page.wait_for_selector("article")
    assert page.evaluate("prepare()") and page.evaluate("gpuMode")
    result = page.evaluate("s=>api('run',s)", r'''
    {
        let mut p = nn::Params::new(42);
        p.add_uniform(vec![2,16],0.5);
        p.add_uniform(vec![16,1],0.5);
        let mut old = nn::TrainingState::resume(None,p,0.03)?;
        let mut block = old.clone();
        let mut split = old.clone();
        let x = Tensor::from_vec(vec![4,2],vec![1.,0.,0.,1.,1.,1.,2.,1.])?;
        let y = Tensor::from_vec(vec![4,1],vec![2.,1.,3.,5.])?;
        let start = std::time::Instant::now();
        for _ in 0..4 { old.dense_epoch(active_device(),&x,&y)?; }
        let baseline = start.elapsed();
        let start = std::time::Instant::now();
        block.dense_epochs(active_device(),&x,&y,4)?;
        let resident = start.elapsed();
        println!("old {:?}, block {:?}, losses {:?} vs {:?}", baseline, resident, old.losses(),block.losses());
        for (a,b) in old.losses().iter().zip(block.losses()) {assert!((a-b).abs()<0.0001);}
        split.dense_epochs(active_device(),&x,&y,2)?;
        split.dense_epochs(active_device(),&x,&y,2)?;
        assert_eq!(split.steps(),4);
        assert_eq!(split.params.checkpoint_hex()?,block.params.checkpoint_hex()?);
        println!("verified");
    }
    ''')
    print(result["out"][:900])
    assert result["ok"] and "verified" in result["out"]
    page.evaluate("stopKernel()")
    browser.close()
