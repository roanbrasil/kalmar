"""Offline CPU reference checks. Run from the Kalmar workspace root."""
import json
import sys
import os
from pathlib import Path
import subprocess
import tempfile
import torch
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

torch.set_num_threads(2)
torch.manual_seed(137)
device = os.environ.get("KALMAR_TEST_CUDA")
features = ["--features", "cuda"] if device is not None else []
subprocess.run(["cargo", "build", "--locked", "-p", "kalmar-llm", "--example", "logits", *features], check=True)
for config, cls in [(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM),
                    (Qwen3Config, Qwen3ForCausalLM)]:
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        cfg = config(vocab_size=37, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                     max_position_embeddings=128, tie_word_embeddings=False, eos_token_id=None,
                     rope_theta=50000.0)
        cfg._attn_implementation = "eager"
        model = cls(cfg).eval()
        model.save_pretrained(folder, max_shard_size="12KB")
        assert (Path(folder) / "model.safetensors.index.json").exists()
        prompt = torch.tensor([[1, 4, 16, 3, 1]])
        for step in range(6):
            logits = model(prompt, use_cache=False).logits[:, -1, :]
            if step == 0:
                expected = logits[0].clone()
            prompt = torch.cat([prompt, logits.argmax(-1, keepdim=True)], dim=1)
        result = json.loads(subprocess.check_output(["target/debug/examples/logits", folder]))
        got = torch.tensor(result["logits"])
        print(cfg.model_type, "max error", (got - expected).abs().max().item(), result["ids"], flush=True)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
        assert result["ids"] == prompt[0, 5:].tolist()
        if device is not None:
            gpu = json.loads(subprocess.check_output(["target/debug/examples/logits", folder, device]))
            torch.testing.assert_close(torch.tensor(gpu["logits"]), expected, atol=1e-5, rtol=1e-5)
            assert gpu["ids"] == result["ids"]
            print(cfg.model_type, "CUDA projections matched on device", device)

if len(sys.argv) > 1:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = sys.argv[1]
    subprocess.run(["cargo", "build", "--locked", "-p", "kalmar-llm",
                    "--example", "complete"], check=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    for prompt in ("The capital of France is", "Rust is a programming language"):
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        with torch.no_grad():
            output = model.generate(torch.tensor([ids]), max_new_tokens=8, do_sample=False)
        expected = output[0, len(ids):].tolist()
        actual = json.loads(subprocess.check_output(
            ["target/debug/examples/complete", directory, prompt, "8"]))
        assert actual["ids"] == expected, (actual["ids"], expected)
        assert actual["text"] == tokenizer.decode(expected, skip_special_tokens=True)
        print("Local model matched", expected)
