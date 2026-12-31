# Kalmar Samples

## Run the 0.3.0 examples

Run commands from the workspace root. Both CPU examples use the local umbrella crate.

| Example | Command or file | What to check |
|---|---|---|
| [Regression](end_to_end.rs) | `cargo run --locked -p kalmar --example end_to_end` | Near-zero RMSE, a JSON Lines record and a Vega-Lite chart |
| [0.3.1 Showcase](../crates/kalmar/examples/showcase_031.rs) | `cargo run -p kalmar --example showcase_031` | `MaxAbsScaler`, `FrequencyEncoder`, `GroupKFold`, `TfidfVectorizer`, `Tracker::leaderboard` and `kernel_shap` |
| [0.3.12 Showcase](../crates/kalmar/examples/showcase_0312.rs) | `cargo run -p kalmar --example showcase_0312` | `linalg`, `successive_halving_select`, `LabelEncoder`, `CountVectorizer`, `sma`/`ema`/`pct_change`, `pearson_corr`, `MRR` and `Tracker::from_jsonl` |
| [Training controls](../crates/kalmar/examples/training_controls.rs) | `cargo run --locked -p kalmar --example training_controls` | 20 updates, global gradient clipping and a lower final loss |
| [Training notebook](../notebook/samples/training-controls.irstnb) | Open in Rustbook and run all cells | Learning rate and loss plots |
| [Translation notebook](../notebook/samples/transformer.irstnb) | Open in a fresh CPU kernel | Inspect attention and translate two short Portuguese sentences into English |
| [Text decoder](../crates/kalmar-tensor/examples/train_text.rs) | `cargo run --locked -p kalmar-tensor --example train_text -- README.md 100` | Training and evaluation loss on a UTF-8 file |

For remote training, follow the [Rustbook guide](../notebook/README.md). Use the repository README as a small public text dataset. Never select confidential data for a shared session.

## Classical ML (`kalmar-ml`)

```rust
use kalmar_core::{Estimator, Matrix, Predictor};
use kalmar_ml::LinearRegression;

let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
let y = vec![3.0, 5.0, 7.0, 9.0];
let model = LinearRegression.fit(&x, &y)?;
let preds = model.predict(&Matrix::new(1, 1, vec![5.0])?)?;
```

## Train a neural network (`kalmar-tensor`)

```rust
use kalmar_tensor::Tensor;
use kalmar_tensor::autograd::Tape;
use kalmar_tensor::nn::{Adam, Mlp, Optimizer, Params};

// XOR with one hidden layer.
let x = Tensor::from_vec(vec![4, 2], vec![0., 0., 0., 1., 1., 0., 1., 1.])?;
let y = [0, 1, 1, 0];
let mut params = Params::new(42);
let model = Mlp::new(&mut params, &[2, 16, 2])?;
let mut optimizer = Optimizer::Adam(Adam::new(params.numel(), 0.05));

for _ in 0..300 {
    let mut tape = Tape::with_params(&params);
    let input = tape.constant(x.clone());
    let logits = model.forward(&mut tape, input)?;
    let loss = tape.cross_entropy(logits, &y)?;
    let gradients = tape.backward(loss)?;
    optimizer.apply(&mut params, &gradients)?;
}
```

## Generate from a checkpoint

1. In **Distributed Transformer · NCCL**, select the root README as a UTF-8 dataset, select a context of 16 tokens, choose **Create or replace checkpoint** and train on your configured nodes.
2. Open **Generate text** in the same session. Enter `Kalmar` and request 16 tokens. To compare CPU with [remote CUDA](../notebook/README.md#generate-on-a-remote-cuda-device), select **CUDA · SSH**, enter your configured host and click **Compare CPU and CUDA**. Check the matching ID count and the KV column for the second GPU run. With a v4 worker, the SSH column should show 1 B for the repeated request. Change the prompt and run again to check that the connection stays open while the KV cache refreshes.
3. Run the same prompt again. Greedy decoding should return the same continuation without advancing the training step. For the synthetic training dataset use `ABCD` instead.

## Stream four synthetic prompts

Train the synthetic ABCD decoder and save the checkpoint. In [Batch generation](../notebook/README.md#stream-a-batch-across-hosts), choose CPU or select CUDA and enter two SSH hosts separated by a comma. Set the token count to 65 and paste these four lines.

```text
ABCD
BCDA
CDAB
DABC
```

Click **Run batch**. Each row reports progress at 16, 32, 48, 64 and 65 tokens. With two hosts, rows 1 and 3 share one GPU and rows 2 and 4 share the other.

## Split a vocabulary across two GPUs

1. Save a UTF-8 file containing exactly `ABCDEFGHIJKLMNOPQ` without a trailing newline. Train the distributed decoder with two heads and BF16. Select **Create or replace checkpoint** in a dedicated session.
2. Under **Generate text**, select [Tensor parallel · NCCL](../notebook/README.md#generate-one-sequence-with-tensor-parallelism). Enter the same two hosts and interfaces as for training.
3. Enter `QA`, request 128 tokens and click **Compare CPU and CUDA**. The panel should report IDs 0–7 on the first GPU and 8–16 on the second. The first rank stores columns 0–1 and 80 parameters. The second stores columns 2–3 and 84 parameters.

## Move a decoder between sessions

1. Export the 17-entry decoder above with **Export weights**. Select the resulting file under **Generate text** in a different session. Enter `QA` explicitly and generate on CPU with the 128-token context enabled.
2. Choose **Tensor parallel · NCCL** and enter the two hosts and interfaces. Click **Compare CPU and CUDA** to verify the token IDs.
3. To inspect the file in Python, install `safetensors` and NumPy and run the following code from the download directory.

```python
from safetensors import safe_open

with safe_open("kalmar-decoder.safetensors", framework="numpy") as model:
    for name in model.keys():
        print(name, model.get_tensor(name).shape)
```

## Local text completion

Point `KALMAR_LLM_DIR` at a [supported model directory](../notebook/README.md#local-llm-completion-on-cpu). Run from the workspace root to print JSON with token IDs, text, elapsed time and bytes read.

```bash
cargo run --locked -p kalmar-llm --example complete -- "$KALMAR_LLM_DIR" "Rust is a programming language" 8
```

### CUDA projections for local completion

On a CUDA 13 host with cuBLAS, append the device ordinal to select a GPU explicitly.

```bash
cargo run --locked -p kalmar-llm --features cuda --example complete -- "$KALMAR_LLM_DIR" "Rust is a programming language" 8 0
```

The final `0` selects the first visible CUDA device. Omit it for CPU. Each decoder retains its linear projection matrices in FP32 on that device until dropped. Budget four bytes per matrix element plus temporary buffers and cuBLAS workspace. The host stages one matrix at a time. Attention, normalization, embeddings, the KV cache and sampling remain on CPU. The Rustbook local model panel still uses CPU.

For a GPU regression test with PyTorch and Transformers installed, run `KALMAR_TEST_CUDA=0 HF_HUB_OFFLINE=1 python3 notebook/tests/llm_reference.py`. It compares sharded Llama, Qwen2 and Qwen3 models against the same reference on CPU and CUDA.
