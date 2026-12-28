# Kalmar Saturn Rustbook 0.3.0

![Kalmar Saturn Rustbook](../assets/kalmar-saturn-rustbook.png)

Rustbook runs Rust and Markdown cells in the browser. Each server process owns one active document and a persistent Evcxr kernel. The default interface uses English and a white background. The header also offers French, Portuguese, Spanish and a dark theme.

## Start a session

From the workspace root, run `bash notebook/open.sh --cpu` and keep the terminal open. For a printed private URL, use one of the following commands.

```bash
bash notebook/start.sh --cpu
bash notebook/start.sh --gpu
KALMAR_PORT=8845 KALMAR_SESSION=tensors bash notebook/start.sh --cpu
```

Use a different session name and port for each independent document. The server warms Evcxr in the background from a private copy of the precompiled cache. New server binaries leave existing kernels unchanged. After upgrading, rebuild the CPU and CUDA environments you use and start a fresh session.

Open [Training controls](samples/training-controls.irstnb) or [Transformer encoder and decoder](samples/transformer.irstnb) with **File → Open notebook**. Use **Shift+Enter** to run and advance, **Ctrl+Enter** to run in place and **Run all** to stop at the first error. Double-click Markdown to edit it. Restarting interrupts execution and clears variables and uploads. Documents and saved outputs stay in `.kalmar`.

### Build on Linux x86-64

Use current stable Cargo, GCC, curl, Bubblewrap and enabled user namespaces. The REPL uses Rust 1.88 with rust-src. The installer downloads Evcxr 0.21.1 and can build the same version if the host glibc is too old.

```bash
source ~/.cargo/env
rustup toolchain install 1.88 --profile minimal --component rust-src
bash notebook/build.sh --cpu
bash notebook/test.sh --cpu
```

For CUDA, install a compatible NVIDIA driver, cuBLAS 13, cuDNN 9, Docker with the NVIDIA runtime and nightly Rust with the PTX target. The launcher discovers local libraries or reads up to three colon-separated directories from `KALMAR_LIBS`. Mount only trusted library directories.

```bash
rustup target add nvptx64-nvidia-cuda --toolchain nightly
bash notebook/build.sh --gpu
bash notebook/test.sh --gpu
```

Use `bash notebook/build.sh --native-gpu` for Bubblewrap with NVIDIA device nodes visible on the host. Set `KALMAR_CUDA_BACKEND=docker` to select Docker explicitly. The device selector opens from **Rust · CPU** or **Rust · GPU**. Select the local device and click **Apply**. The server validates CUDA with cuBLAS GEMM before replacing the previous kernel. Cancel to keep the current kernel. The status shows the active device. Launch without `--cpu` to honor a saved preference. Re-upload files and rerun definitions after switching.

## Documents and editing

The native format is UTF-8 JSON with `format: "kalmar"`, `language: "rust"`, `version: 1`, a title and cells of kind `rust` or `md`. Rust source files are REPL snippets. **Download .irstnb** exports the active document. The session saves changes automatically and keeps cells, execution counts and displayed results per example. Restoring a document or example does not recreate kernel variables.

Import preserves metadata, valid IDs, attachments and original outputs until cleared or rerun. Imported HTML appears as text. Export without outputs removes results, counts and widget state. Review code and metadata before sharing. Keep up to ten marked revisions locally. The tab's execution history covers the last 50 cells.

Use **Ctrl+K** to search commands and **View** for the theme and line numbers. **Files** manages CSV and Parquet uploads, downloads and confirmed deletion. Uploads are temporary, limited to 16 MiB with up to 500 preview rows. Examples read from `/data`. Each cell has a 120-second execution limit and 1.5 MB output limit.

Press **Esc**, then **H** for help. In command mode, **A** and **B** insert cells, **M** and **Y** switch cell type, and **D** twice deletes a cell. **Ctrl+Shift+-** splits a cell at the cursor. Use the outline, search and replace, merge, undo and range execution from the menus.

### Completion, debugging and tensor inspection

Install rust-analyzer and rust-src for the toolchain referenced by `.kalmar/rust`. **Ctrl+Space** combines semantic analysis with names and types from Evcxr. Try `Tensor::` or `prod.mat` after running the tensor debugging example. The local index covers public Tensor methods and selected Vec, String and str methods. Chained expressions, third-party types and unexecuted code may require project analysis.

In **Debug**, click a statement to pause before it. **Step** executes one top-level statement. **Continue** stops at the next breakpoint or error. A loop, block or call counts as one step. Add type annotations when inference relies on a later statement. Debug cells allow 64 KiB and 512 non-whitespace tokens. Closing the debugger preserves kernel state, so rerunning may repeat side effects. GDB inspection recompiles an independent cell in isolation. Choose an executable line to inspect stack frames and locals.

**Rust variables** lists kernel names and types. **Inspect** reads the entire local tensor and returns its shape, element count, finite minimum, mean and maximum, nonfinite count and up to 32 sample values.

### Session snapshots

Save a `Tensor` or `nn::Params` from the variable inspector. Restore it in the same example after a restart or device change. The editor prompts before overwriting an existing name. Snapshots preserve f64 bits, dimensions, parameter order and the initialization generator. Rebuild the architecture and optimizer separately for a parameter-only copy.

Each snapshot allows 1 MiB of hexadecimal data, 32 axes per tensor and 4,096 tensors per parameter set. Snapshots belong to the session, appear in marked revisions and stay outside downloads and Drive exports. Anyone with session access can read them. Removing the current copy leaves earlier revisions intact.

## Remote access and sharing

The server listens on loopback. Forward the same port from a client with `ssh -N -L 8844:127.0.0.1:8844 user@host` and open the private URL locally. Its random key permits code execution and changes on restart. Share it only with trusted collaborators. Everyone uses the same document and kernel. Reload to receive saved changes. Revision checks prevent conflicting writes. See [Google Drive and tab collaboration](DRIVE-TABS.md).

Kernels run without network access. CPU isolation exposes read-only system files and crates without a memory quota. Docker limits memory, CPUs and processes and can expose all GPUs. Use trusted code. Uploads and outputs may include sensitive data.

Start a private session with `bash notebook/open.sh --remote` for network options. No remote host is predefined. For an OpenAI-compatible server, select a custom destination and specify the exact model name and base URL, such as `https://example.org/v1`. A bare origin uses `/v1/chat/completions`. For authenticated external HTTPS requests, set `KALMAR_API_URL` to the complete chat endpoint and `KALMAR_API_KEY` on the server. The custom key goes only to the matching HTTPS endpoint. NVIDIA requests use `NVIDIA_API_KEY`. Review each destination before sending. HTTP on a LAN sends prompts in clear text. Enabling arbitrary URLs lets holders of the session key issue requests from the server's network.

**Test CUDA · GEMM** runs a fixed synthetic check on an SSH alias or IP with `~/.local/lib/kalmar/v02/compute`. The browser remembers the last successful check. The local kernel stays active. The separate training panel starts with empty node fields.

## Tensor and accelerator examples

Use explicit helpers for the selected device. Ordinary Rust code and `Tensor::matmul` run on CPU.

```rust
let a: Tensor = Tensor::ones(vec![3, 2]);
let b: Tensor = Tensor::ones(vec![2, 4]);
let c: Tensor = device_matmul(&a, &b, execution::Precision::F32)?;
let context: Tensor = device_attention(&a, &a, &a, 1)?;
println!("{:?} {:?} {:?}", active_device(), c.shape(), context.shape());
```

- **Wave 7.** Dense f64 tensors support arbitrary axes, explicit broadcasting, batched multiplication, reverse-mode differentiation and NPY round trips. Use `execution::Engine::Simd.matmul(&a,&b,execution::Precision::F32)?` for matrixmultiply dispatch. Other engines include Cpu, Cuda and SSH. Each matrix dimension ranges from 1 to 4096. Individual CUDA calls include process launch and data transfers.
- **Wave 8.** `Tensor::pack` supports F32, F16, BF16 and Int8. CPU emulates 16-bit rounding and accumulates in FP32. CUDA uses cuBLAS with FP32 accumulation and output. INT8 uses symmetric per-tensor scales, ties-to-even rounding, i32 sums and one output rescaling. CUDA pads unaligned shapes. WGPU expands bytes into i32. Update workers before using INT8. Nonfinite values and precision overflow can cause errors.
- **Wave 9.** The Rust CUDA FlashAttention reference uses causal online softmax with one warp per query and tiles of 32 keys. Inputs have shape [tokens, width], up to 4096 on each axis and 32 channels per head. CPU backward recomputes probabilities per row. Incremental CPU attention caches projected keys and values. The translation notebook covers tokenization, positional embeddings, two attention heads, causal masking, cross-attention, Adam, temperature, top-k and top-p. Two sentences demonstrate memorization.
- **Wave 10.** `execution::distributed` shards left-hand rows, replicates the right-hand operand and gathers in row order. Use 1–64 workers with at least one row each. The multi-GPU lab requires two visible devices.

The compute tests compare results against CPU references. GEMM uses 3D batch grids, 16×16 blocks and boundary checks. Compare direct, tiled and cuBLAS products. Scan accepts 1–256 elements per block. Warm-up and concurrent workloads affect timing.

For CPU training, run `cargo run --locked -p kalmar-tensor --example train_text -- README.md 100`. The one-block decoder uses learned positions, tied embeddings, RMSNorm, multi-head attention, SiLU and Adam. Supply UTF-8 with 2–512 distinct characters. The example trains on the first 80%, evaluates on the remainder and generates 64 characters greedily. Leave a complete window for evaluation. Weights stay in memory.

### Worker setup and tests

Run SSH tests on the host. Isolated kernels have no SSH credentials. Build an ARM64 CPU worker for a Raspberry Pi with the following commands.

```bash
rustup target add aarch64-unknown-linux-musl
rustc --edition 2021 --target aarch64-unknown-linux-musl -C linker=rust-lld -O crates/kalmar-compute/src/bin/kalmar-worker.rs -o target/kalmar-worker
export KALMAR_HOST=user@raspberry
scp target/kalmar-worker "$KALMAR_HOST:kalmar-worker"
cargo test --locked -p kalmar-tensor --test waves -- --ignored remote
```

Install a matching `kalmar-compute` binary as `~/.local/lib/kalmar/v02/compute` with `kalmar.ptx` beside it on each CUDA worker. The v02 directory is the existing matrix-worker installation path. Set `KALMAR_SPARK1` and `KALMAR_SPARK2` to SSH aliases. The sparks test includes the local GPU only when `KALMAR_COMPUTE` is set. Adjust `KALMAR_CUDA_LIB` for cuBLAS 13 as needed. Run only tests matching your hardware.

```bash
cargo test --locked -p kalmar-tensor --test waves -- --ignored sparks
export KALMAR_COMPUTE="$PWD/notebook/cuda-worker.sh"
cargo test --locked -p kalmar-tensor --test waves -- --ignored gpu
cargo test --locked -p kalmar-tensor --test waves -- --ignored hybrid
cargo test --locked -p kalmar-tensor --test waves -- --ignored multi
cargo build --locked -p kalmar-wgpu
target/debug/kalmar-wgpu list
export KALMAR_WGPU="$PWD/target/debug/kalmar-wgpu"
cargo test --locked -p kalmar-tensor --test waves -- --ignored portable
```

The portable test selects adapter zero. Check whether it is a physical or software adapter before comparing timings.

## Training and checkpoints

### Resume Adam or AdamW

Open **Adam · XOR** and run the Rust cell. Each run adds ten CPU epochs. Restart the server with the same session name and execute the cell again to continue. Delete the `xor` snapshot in the inspector to restart from scratch.

For a custom cell, put `// @training train` on the first line. Rebuild layers in the original order and call `let mut train = nn::TrainingState::resume(resume_train, params, 0.05)?;`. Apply gradients with `train.optimizer.apply` and record each epoch with `train.finish_epoch(loss)?;`. Inspect `train.losses()`, `train.steps()` and `train.epochs()`. The initial rate applies only to new runs. Change the snapshot name or delete the copy if data or model semantics change. Shape validation checks only ordered parameter dimensions.

The session saves weights, initialization generator, optimizer hyperparameters, moments, step count and loss history after a successful cell. An interruption can lose that cell's work. Manage external random generators and data-loader state in your code. The hexadecimal limit remains 1 MiB per snapshot.

**Adam · CPU / CUDA** uses `// @training linear x5` to run the entire cell five times, saving and updating its chart after each epoch. Use 1–99 repetitions. Each repetition repeats all side effects. The sequence stops on failure. The bias-free linear layer uses X[batch,in], W[in,out] and Y[batch,out]. Prediction and gradient products run in FP32 on the chosen device. Loss and Adam run on CPU.

### Binary storage

Use binary files for larger states. Rebuild the model with `params` before resuming.

```rust
state.save_binary("model.adam")?;
let restored = nn::TrainingState::load_binary("model.adam", 512 * 1024 * 1024)?;
let mut state = nn::TrainingState::resume(Some(restored), params, 0.01)?;
```

The second argument limits file size in bytes. The writer synchronizes a temporary file in the destination directory and then replaces the previous file. The format preserves f64 values. Load only trusted files.

```bash
KALMAR_SESSION=my-training KALMAR_CHECKPOINTS=1 bash notebook/open.sh --gpu
```

Open **Dense · AdamW · CPU / CUDA**. Each run trains ten epochs and saves `/checkpoints/dense.adam`. The host file is `.kalmar/my-training.checkpoints/dense.adam`. Restart with the same session and option to continue, including on CPU. Without the option the example uses temporary storage in /tmp. Use separate filenames for different datasets or architectures.

All cells in this session can read, modify and delete files in the mounted folder. Enable this only for trusted code. There is no disk quota. Docker runs as UID 1000 and needs write access. These files stay outside notebook downloads and marked revisions.

### Dense training in GPU memory

`dense_epoch` takes ordered weight matrices, tanh hidden activations and a linear output without biases. The single-epoch CUDA path runs matrix products and AdamW on GPU, with host activation functions, derivatives, loss and bias corrections. Individual operations move data between devices.

`dense.dense_epochs(active_device(), &inputs, &targets, 10)?;` runs a block of ten full-batch epochs. In CUDA mode, one process receives the data and weights once. Activations, loss, backpropagation and updates run in GPU memory. Only weights, optimizer moments and losses return to the host. The chart and checkpoint update at the block boundary. Interrupting discards unsaved steps. Each call releases its allocation. The CPU path repeats single-epoch updates. Run `python3 -B notebook/tests/resident.py` to compare four epochs including launch and transfer time.

**Mini-batches · cuBLAS** compares FP32, FP16 and BF16 from the same initial weights on CUDA. CPU runs the FP32 reference. The 67 samples form batches of 32, 32 and 3. Ten epochs produce 30 optimizer steps and ten row-weighted losses.

```rust
model.dense_batches(active_device(), &x, &y, 10, 32, execution::Precision::BF16)?;
```

Batches are contiguous without shuffling. The CUDA block accepts up to 4096 rows, 4096 channels, 64 matrices, 1024 epochs and 65536 updates. The full dataset remains resident. Kalmar limits its buffers to 256 MiB, including conversion and gradient storage. cuBLAS may reserve additional memory. The cell timeout still applies.

cuBLAS performs forward and backward matrix products. Mixed precision converts operands on GPU while keeping sums, master weights and moments in FP32. This path uses no dynamic scaling. Compare with FP32 to detect precision loss. For repeatable resumption keep the same order, data and batch size. Run `python3 -B notebook/tests/mixed.py` on a CPU/CUDA system. Nsight Systems on an RTX 3080 recorded five CUTLASS WMMA TensorOp kernels per step for each mixed format with 32 rows and layer widths 32, 64 and 16. Kernel selection varies by hardware and shape.

### Training controls

[Training controls](samples/training-controls.irstnb) plots loss and learning rate. Use `nn::TrainingState::fit_dense` with `nn::fit::Options` and either `Target::Local` or `Target::Nccl`.

- `batch` sets the row count. `accumulate` sets mini-batches per update. The final group uses the remaining rows. Gradients are weighted by sample count.
- `initial_scale` scales the initial gradient. Backward overflow halves the scale and retries without advancing Adam. Overflow at unit scale fails the job. `growth_interval` doubles the scale after consecutive successful steps. Zero disables growth.
- `clip_norm` bounds global L2 norm after accumulation and reduction. Choose constant, step decay or cosine scheduling based on the completed epoch count.
- `early_stop` takes patience and minimum absolute improvement in training MSE. It keeps the last state and uses no separate validation split. Patience and scaling reset per call. Reports include rates, final scale, retries and clipping count.
- Selected devices run matrix products. The coordinator handles activations, controls and AdamW. For resident blocks without these controls, use `dense_batches`.

### Distributed dense training

Run the following on a trusted SSH coordinator. Set the two host aliases and each node's network interface in the environment.

```bash
cargo run --locked -p kalmar-tensor --example train_nccl -- \
  "$KALMAR_SPARK1:$KALMAR_NIC1" "$KALMAR_SPARK2:$KALMAR_NIC2"
cargo test --locked -p kalmar-tensor --test controls nccl_sparks -- --ignored --nocapture
```

Each host uses GPU 0, the matrix worker in `~/.local/lib/kalmar/v02/compute` and a reduction helper in `~/.local/lib/kalmar/nccl-v1/rank`. Build the helper for the target architecture with CUDA driver, runtime and NCCL 2 libraries available to the linker.

```bash
rustc --edition 2021 -O crates/kalmar-compute/device/nccl.rs \
  -L /usr/local/cuda/lib64 -L "$HOME/.local/lib/kalmar/nccl-v1" \
  -C 'link-arg=-Wl,-rpath,$ORIGIN/../nccl-v1:/usr/local/cuda/lib64' -o rank
```

Install the executable on each host. SSH carries the communicator ID. NCCL uses direct sockets without InfiniBand, so use a trusted network. For dense training the coordinator sends each contribution to its rank for an FP32 sum and checks replica agreement before updating weights. Per-operation processes add overhead. This example tests correctness on synthetic data.

## Remote Transformer in Rustbook 0.3.0

Build the Rust PTX kernel from the workspace root on a machine with the nightly NVPTX target.

```bash
rustc +nightly --target nvptx64-nvidia-cuda --emit asm --crate-type lib \
  -C opt-level=3 -C panic=abort crates/kalmar-compute/device/decoder.rs -o decoder.ptx
```

Install the newly built `rank` executable and `decoder.ptx` together in `~/.local/lib/kalmar/decoder-v3/` on each node for 16-token training and generation. Four-token training uses `~/.local/lib/kalmar/decoder-v2/`. Keep the existing pair there or install a copy of both files on a fresh host. Never mix binaries and PTX from different builds. Start the server with SSH enabled.

```bash
KALMAR_SPARK_CHECKS=1 KALMAR_SESSION=transformer bash notebook/open.sh --cpu
```

1. Click the device indicator and open **Distributed Transformer · NCCL**. Enter one SSH alias or IPv4 address and interface name per row, separated by a space. Use one to four distinct hosts. A single host skips NCCL. With multiple hosts, the interfaces must share a trusted network. Check **GPU · Monitor** for utilization, temperature and available memory readings. A dash means the driver did not report that measurement.
2. Select one, two or four heads, a context of 4 or 16 tokens and 1–128 steps. BF16 rounds model operands before floating-point products. Accumulation, master weights and AdamW moments use FP32. This small decoder uses software BF16 rounding. The cuBLAS mini-batch example exercises Tensor Cores separately.
3. Leave the file field empty for synthetic tokens or select 16–65,536 bytes of UTF-8 text. Try the root README. The coordinator tokenizes raw text with up to 32 deterministic byte-pair merges. CSV files are treated as text. The vocabulary contains observed bytes and merged pieces. Each rank receives a window of 5 or 17 tokens to predict the next token at 4 or 16 positions. Token IDs can reveal source information, so choose trusted nodes.
4. Choose **No checkpoint**, **Create or replace checkpoint**, or **Resume and save**. The coordinator stores a single synchronized replica with weights, both moments, step, tokenizer and recoverable tokenized text in `.kalmar/<session>.json.decoder-v2`. Resumption requires the same context, file, precision, head count and node count. Checkpoints without context metadata use four tokens. The coordinator redistributes the state over SSH. This file is separate from the kernel's optional checkpoint directory and the .irstnb export.
5. Click **Train Transformer**. Each node keeps one CUDA process and allocation during the job. NCCL sums gradients and loss before each AdamW update. The server requires identical final replica bytes and compares the first loss of each block with a CPU reference. For synthetic FP32 runs it also checks every loss, weight and optimizer moment. The panel reports elapsed time including startup, a loss chart and the predicted next piece after the first training window.

The educational decoder uses tied embeddings, four channels, positional offsets, causal multi-head attention, residuals and a feed-forward layer. It differentiates one parameter per GPU lane. CPU inference reuses projected keys and values and applies the online softmax algorithm used by FlashAttention in two-key tiles. The training preview predicts a single token. It does not load pretrained LLMs. Closing the panel leaves a submitted job running until completion or timeout.

Use `python3 -B notebook/tests/cluster.py` with the four SSH environment variables above for a two-node browser test. For the checkpoint test set `KALMAR_TEST_NODES` to the same multiline text as the panel and run `python3 -B notebook/tests/cluster_resume.py`. Repeat with `KALMAR_TEST_CONTEXT=16` to verify resumed training with longer windows. See the [roadmap](ROADMAP.md) for remaining work.

### Generate text from a saved decoder

Open the device panel and select **Generate text**. The default CPU option runs on the coordinator, even when SSH is disabled or the remote nodes are offline. Start the same session you used for training. A saved `.decoder-v2` checkpoint is required.

Leave the prompt blank to reuse up to one training window from the beginning of the corpus or enter up to 4096 UTF-8 bytes. Select 1–128 tokens and click **Generate continuation**. The panel displays only the continuation. It reconstructs the original BPE merges, rejects bytes outside the training alphabet and greedily selects the most likely token at each step. The default CPU context (4 or 16 tokens) slides forward after each prediction. The decoder recomputes positions and cached projections for each new window. Enable **KV cache · 128 tokens** for experimental CPU decoding. Each request retains the latest 128 key and value pairs and uses cyclic positions. The extended window exceeds the training context and can change predictions or reduce accuracy. Partial UTF-8 sequences may appear as replacement characters.

Inference reads the checkpoint without changing the saved optimizer or step count. It does not submit another training job.

#### Generate on a remote CUDA device

Build the current `rank` and `decoder.ptx` as described above. For compact generation, install both files in `~/.local/lib/kalmar/decoder-v4/` on the selected host. Build from the workspace or keep `stream.rs`, `tensor.rs`, `decoder.rs` and `nccl.rs` together when compiling on another architecture. If the v4 executable is absent, the coordinator uses `decoder-v3` with full requests. Training still uses the versioned directories described above. Keep the NCCL runtime in the sibling `nccl-v1` directory. Start the coordinator with `KALMAR_SPARK_CHECKS=1` and reopen the session that holds the checkpoint.

In **Generate text**, choose **CUDA · SSH** and enter a trusted SSH alias, hostname or IPv4 address. The first request sends model weights, model configuration, prompt length and up to 128 token IDs to that host. The kernel keeps the KV cache on the first visible GPU during generation and returns token IDs. A failed remote request displays an error. Select CPU explicitly to retry locally.

The kernel uses one 128-thread block per request. Four warps project prompt positions and score vocabulary entries in parallel. Each warp computes one attention output channel. Its 32 lanes divide up to 128 positions and exchange partial maxima, softmax denominators and weighted sums. Each token still depends on the previous prediction. The coordinator keeps up to four SSH workers per notebook process. Each host handles one request at a time. Different hosts can generate concurrently. Switching hosts retains each connection and its model for up to 90 seconds from launch. A fifth host displaces the least recently used worker. The remote process exits after at most 120 seconds. Reuse requires identical weights, configuration, prompt length and retained token IDs. You can change the requested output length. The cache stores the prompt projections, so every request starts from its own prompt.

The **SSH** column shows whether the connection was reused and the request payload size before SSH framing. It excludes replies. Each worker keeps only the latest request. The coordinator compares the serialized model and input bytes before it selects a compact request. Every request still runs GPU inference.

| Request | v4 payload |
|---|---:|
| New connection | 5,524 bytes |
| Same model and input, any valid output length | 1 byte |
| Same weights, different retained input or configuration | 533 bytes |
| Different weights on a reused connection | 5,525 bytes |

Choose **Compare CPU and CUDA** to execute the same 128-token context on CPU and twice on the selected GPU. The second GPU call normally reuses the cache. The first GPU call can also reuse a prior request. The panel counts matching token IDs across all three runs.

- Latency covers checkpoint loading through generation on the coordinator, including SSH. Throughput divides the number of generated tokens by this interval.
- CUDA time covers the host launch through the return of token IDs from device memory. It excludes SSH and model upload.
- Free and total memory come from `cudaMemGetInfo` after generation. GB10 uses shared memory. These figures describe device availability across applications.

SSH and initialization can dominate the cost of this small decoder. Compare runs with the same prompt, checkpoint and count. Keep training paused during comparisons.

To compare 128 generated IDs with CPU in Chrome, use a synthetic ABCD checkpoint and substitute your session file and SSH alias.

```bash
python3 -B notebook/tests/decoder_cuda.py .kalmar/SESSION.url HOST ABCD
```

### Portable SafeTensors weights

Open **Generate text** and click **Export weights** to download the current session decoder. Select a compatible `.safetensors` file, supply a nonempty prompt and run inference on CPU, CUDA over SSH or Tensor parallel over NCCL. **Use checkpoint** clears the file selection. A selected file applies only to this panel. Training and batch generation still use the session checkpoint.

The browser reads up to 16 MiB of header data and previews the first 100 tensor names, types and shapes. Large files and files without Kalmar metadata remain local for inspection. This preview checks offsets and displays declared shapes. It does not load parameters or validate a model architecture. For supported Hugging Face checkpoints, use the Local LLM panel described below.

The portable decoder profile accepts files up to 64 KiB. The coordinator validates all seven tensors before inference. The profile uses row-major `[input, output]` matrices.

| Tensor | Shape |
|---|---|
| `attention.query`, `attention.key`, `attention.value` | Each [4, 4] |
| `ff.up`, `ff.down`, `output` | Each [4, 4] |
| `embedding` | [vocabulary size, 4], tied to the logits |

Exports use F32. The loader converts F16, BF16 and F32 storage into finite FP32 weights. The `kalmar.decoder.v1` metadata value is a JSON string with `heads`, `context`, `step`, `bf16`, `alphabet` (ordered byte values) and `rules` (BPE index pairs). The precision flag controls computation independently of storage. Exports omit optimizer moments and training token sequences. Vocabulary and learned weights can still reflect training data.

The authenticated `POST /api/export-weights` route returns a base64 `weights` field that can be passed directly to `/api/generate` or `/api/tensor-generate`. An imported file travels to the coordinator on each generation request. It does not replace saved training state.

### Generate one sequence with tensor parallelism

In **Generate text**, select **Tensor parallel · NCCL**. Enter two to four trusted SSH hosts, one per line, each followed by a space and its network interface. Use the interfaces that connect the nodes to each other. Enter a prompt and choose **Compare CPU and CUDA**. The panel displays each host's inclusive token ID and projection column ranges and weight count. It compares the generated IDs with a CPU run using the same 128-token window.

Install the current `rank` and `decoder.ptx` together in `~/.local/lib/kalmar/tensor-v2/` on each host using the build steps above. Keep the NCCL runtime in `nccl-v1`. Start the coordinator with `KALMAR_SPARK_CHECKS=1` and a saved checkpoint or imported weights. The coordinator opens a new NCCL group per request and uses GPU 0 on each host. Each host receives prompt IDs and its assigned parameter slices. NCCL uses direct sockets on the selected interfaces.

The decoder ties the embedding matrix to the vocabulary projection. Each rank owns a contiguous range of embedding rows and output columns of all six dense projections. Each step performs seven NCCL sums to combine the embedding, packed query/key/value projections, attention channels, three dense layers and vocabulary scores. The ranks then select the same next token. The server rejects disagreement and leaves the checkpoint unchanged.

This educational decoder supports up to 288 vocabulary entries. The coordinator holds the complete model. Each rank keeps its own KV cache during the request. For 124 entries and two ranks, each GPU holds 296 of 592 model parameters. These counts exclude activations, CUDA allocations and communication buffers. Startup and collective communication can dominate latency.

The authenticated `POST /api/tensor-generate` endpoint accepts `nodes` as an array of host and interface pairs, `prompt` as text and `count` from 1 to 128. The response describes each shard with a zero-based start and an exclusive end. To test on two GPUs, set `KALMAR_TEST_NODES` to the same two lines as the panel and run `python3 -B notebook/tests/tensor_parallel.py`. The test trains disposable checkpoints, checks FP32 and BF16 against the CPU and verifies the panel in Chrome.

### Stream a batch across hosts

Open **Batch generation** in the device panel of a session with a saved decoder. Enter 1–16 nonempty lines, one prompt per line, and request 1–128 new tokens per prompt. CPU runs locally. For **CUDA · SSH**, enter up to four trusted hosts separated by commas. Provide at least one prompt per host. Each host receives the checkpoint weights and the token IDs assigned to it.

The coordinator reads the checkpoint once and distributes independent prompts in round-robin order. For example, with two hosts, the first handles rows 1 and 3 while the second handles rows 2 and 4. Each host processes its queue sequentially. This is request-level parallelism. Each GPU runs a complete copy of the decoder.

Rows retain their original order and update every 16 tokens or at completion. The context window holds 128 tokens. CUDA requires one SSH request per block, so use **Generate text** for a single response when total latency matters more than early output. **Stop batch** preserves the visible partial text. A GPU request already in flight may finish before the server releases the batch. Errors appear on the affected row.

The authenticated `POST /api/generate-stream` endpoint takes JSON with `hosts` (an empty array for CPU), `prompts` and `count`. It returns newline-delimited JSON. Replace the contents of the zero-based `index` row with each cumulative `text` and `ids` update. The `done` flag marks its final event. Check for `error` even when the HTTP response succeeds.

Run the API and Chrome checks with a saved synthetic ABCD checkpoint and two distinct hosts.

```bash
python3 -B notebook/tests/decoder_batch.py .kalmar/SESSION.url HOST_A HOST_B
```

### Compare decoder kernels

Keep the original `decoder-v3` pair in place. Build the candidate as above and place its `rank` and `decoder.ptx` in `~/.local/lib/kalmar/warp-check/` on the same host. Both workers must speak the decoder-v3 protocol.

```bash
python3 -B notebook/tests/warp_compare.py HOST
```

The Rust CPU reference generates the exact input bytes sent to both workers. Each worker must independently reproduce all 128 CPU token IDs in each of 56 cases. The test uses synthetic weights and IDs. It checks 128-token sequences at warp and cache boundaries for one, two and four heads in FP32 and BF16. It reports the median launch-to-result time over 15 cache hits at each vocabulary size. This timing excludes SSH. Parallel reduction changes floating-point addition order, so inspect any token differences before replacing a working kernel.

After installing the candidate in `decoder-v3`, use `python3 -B notebook/tests/warp_compare.py HOST --installed` to compare the backup in `decoder-v3-before-warp` with the active kernel. Preserve the original worker and PTX together before upgrading.

#### GB10 measurements on December 27, 2026

Both kernels reproduced all 56 CPU sequences on each GB10. The table shows median microseconds for **128 generated tokens** with a 128-token prompt, two heads, FP32 and a warm cache. Each cell covers 15 requests. Only the PTX changed between runs.

| Vocabulary size | GB10 A original | GB10 A warp | GB10 B original | GB10 B warp |
|---:|---:|---:|---:|---:|
| 4 | 11,132 | 672 | 11,107 | 659 |
| 124 | 11,207 | 737 | 11,180 | 728 |
| 288 | 11,306 | 869 | 11,278 | 856 |

These measurements include the GPU launch and the copy of output IDs to the host. They exclude SSH and notebook overhead. Use **Compare CPU and CUDA** to measure latency from the coordinator with your own checkpoint.

For a CPU check, run `cargo test --locked -p kalmar-server warp_attention_matches_online_softmax`. This simulates shuffle exchanges across 32 threads and compares the projected result with the sequential reference.

Run the reference without SSH or CUDA with `python3 -B notebook/tests/warp_compare.py --cpu-only`. This runs as part of `bash notebook/test.sh --cpu`. It generates 128 tokens per case and checks five positions per sequence by rebuilding the retained window. This checks CPU cache consistency. Only the host-based command exercises GPU code.

To test a connection failure in Chrome, use a saved synthetic ABCD session with SSH enabled and a trusted, currently unreachable alias. The test verifies that CUDA stays selected until the user explicitly chooses CPU, then checks local generation.

```bash
python3 -B notebook/tests/decoder_offline.py .kalmar/SESSION.url OFFLINE_HOST ABCD
```

## Local LLM completion on CPU

Use a trusted local directory with `config.json`, `tokenizer.json` and either `model.safetensors` or `model.safetensors.index.json` with all referenced shards. The server reads the path at startup. To change models, start a fresh session on a free port.

```bash
cargo build --locked -p kalmar-server
export KALMAR_LLM_DIR=/absolute/path/to/model
KALMAR_SESSION=local-model KALMAR_PORT=18931 bash notebook/open.sh --cpu
```

Click the runtime indicator, expand **Local LLM · Rust CPU**, enter a prompt and generate a continuation. The panel streams text and reports end-to-end throughput. Stop keeps partial text. The server checks for disconnection between tokens. One generation can run per server. The notebook device selector does not change this panel's CPU backend.

The Rust decoder supports dense Llama, Qwen2 (including Qwen2.5) and Qwen3 with full, unscaled RoPE, RMSNorm, SwiGLU and grouped-query attention. It reads F32, F16 or BF16 weights in blocks and computes in F32. Each request has a private KV cache capped at 512 MiB. Rereading weights for each token reduces resident memory at the cost of I/O. MoE, quantized weights, sliding attention and scaled RoPE are unsupported.

Use plain text up to 8192 bytes. The tokenizer adds no special tokens or chat template. Greedy decoding honors EOS and repetition penalty settings from optional `generation_config.json`. Request 1–64 output tokens within 512 total tokens and the model's context limit.

With PyTorch and Transformers installed, compare tiny sharded models offline. The optional directory adds two greedy completion checks. The Chrome test uses Playwright and expects Qwen2.5-0.5B-Instruct in the running session.

```bash
HF_HUB_OFFLINE=1 python3 notebook/tests/llm_reference.py "$KALMAR_LLM_DIR"
python3 notebook/tests/local_llm.py .kalmar/local-model.url
```
