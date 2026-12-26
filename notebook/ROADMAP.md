# Kalmar Saturn Rustbook roadmap

Kalmar 0.3.0 uses `.irstnb` for native notebook files. The final column lists planned work.

| Wave | Area | Available | Next acceptance test |
|---|---|---|---|
| 1 | NVIDIA | Resident AdamW mini-batches with cuBLAS FP32, FP16 and BF16. Docker tests cover device persistence on an RTX 3080. | Verify native device access without Docker. |
| 1 | Continuity | Tensor snapshots, AdamW loss history and binary session storage with `KALMAR_CHECKPOINTS=1`. | Manage files and enforce storage quotas in the browser. |
| 1 | Remote training | SSH node selection, GPU metrics, byte BPE, configurable heads, AdamW and a coordinator checkpoint. | Reconnect to a general remote kernel without duplicating work. |
| 2 | Editor | Ctrl+Space combines Rust analysis and local suggestions. | Keep rust-analyzer running per session with notebook dependencies, hover, diagnostics, definition, references, rename and cell formatting. |
| 2 | Debugging | Statement stepping and independent cell replay in GDB. | Inspect live stack frames, watch expressions, step into and out of calls and set conditional breakpoints. |
| 2 | Outputs | Markdown, tables, training charts and tensors. | Render math, forms, interactive Rust controls and cancellable streaming results. |
| 3 | Workspace | One active notebook per session and CSV or Parquet uploads. | Open multiple documents with split views, a file tree, an isolated terminal, a connected console and a kernel manager. |
| 3 | Environments | Prebuilt dependencies and data readers. | Reproduce a per-notebook environment with locked crates, external secrets and cell-level diffs. |
| 4 | Sharing | Revision sync across tabs and Drive copies. | Test real OAuth, updates by file ID, conflict handling, shared cursors, comments and permissions. |
| 4 | Extensions | Built-in tools and visualizations. | Add explicit extension permissions and publish static HTML reports while retaining the native file. |

## Functional references

- [Colab runtime limits](https://research.google.com/colaboratory/faq.html)
- [Colab local runtimes](https://research.google.com/colaboratory/local-runtimes.html)
- [Notebook cells](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html)
- [JupyterLab workspace](https://jupyterlab.readthedocs.io/en/stable/user/index.html)
- [JupyterLab debugging](https://jupyterlab.readthedocs.io/en/stable/user/debugger.html)
- [Real-time collaboration](https://jupyterlab-realtime-collaboration.readthedocs.io/en/latest/)
