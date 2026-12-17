# PR 901 · Vocabulary-parallel embedding on NVIDIA A40

These results cover [b2e034ac](https://github.com/Jungle430/RL-Kernel/commit/b2e034ac19a28bfb48593f45a391417da3e93193) in [RL-Align/RL-Kernel#901](https://github.com/RL-Align/RL-Kernel/pull/901). The preceding Triton reducer was taken from `5302142f`. The two A40s used NCCL across a `SYS` link. The cloud image was `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. PyTorch reported 2.8.0+cu128, Triton 3.4.0, NCCL 2.27.3 and driver 595.112.13. The operator uses the Python/Triton path. The optional RL-Kernel native extension was absent.

## Reading the archive

- `cloud/revision.txt` and `cloud/source.sha256` identify the exact revision and source files. The cloud worker verified their hashes before running.
- `cloud/single.*`, `dual.*` and `reverse.*` contain pytest logs, exit codes and JUnit reports. The three invocations passed 168, 44 and 5 tests respectively, with 7, 17 and 0 skipped. They overlap. JUnit hostnames were removed and terminal colors were stripped.
- `cloud/parity.log` covers 47 gradient cases in each of FP32, FP16 and BF16. `parity.py` compares both Triton revisions and the current PyTorch reference against an independent ordered dense sum. Cases include long runs, masked NaNs, strided and expanded gradients, hidden tails and empty shards.
- `cloud/bench-r*-tp*.json` covers both uniform sweeps. Run 2 reverses dtype and token-count order. Each row times the same inputs under the sharded PyTorch reference and the registry-selected Triton implementation. The report stores every measured sample and the peak extra allocation. The full table is 248,320 × 2,048.
- `cloud/hot-*.json` covers 1,024 BF16 tokens at both TP sizes, ID 0 shares of 50%, 95% and 100%, with 3 warmups and 10 timed calls. The 95% case uses 972 positions. These short runs emphasize correctness under skew. The Python loop in the ordered reference grows with the longest run.
- `cloud/compare.json` isolates the previous and current local weight-gradient implementations for TP=1 with BF16, 8,192 tokens, 20 warmups and 60 samples per implementation. Both versions allocate and zero the full weight gradient, sort and launch their kernel. The reference revision and new revision receive identical IDs and gradients. The second run reverses the case and provider order. The plot shows the mean of the two medians and their range.
- `walkthrough/` contains the input and expected tensors from the two independent illustrations. `cloud/figures.log` records a separate replay of both examples with each backend on two GPUs.
- `run.sh` records the main commands as executed on the disposable cloud instance. It installs test dependencies in a local directory, writes to `cloud/` and expects the files listed below at the repository root. Keep the evidence directory separate from any new run.

## Check the downloaded data

From the extracted archive, run the following with Python 3.10+ and Matplotlib installed.

```bash
sha256sum -c SHA256SUMS
python check_data.py
python tables.py
python plot_results.py cloud figs
python plot_skew.py
```

Latency is synchronized host wall time. The benchmark alternates provider order, takes the slowest TP rank for each sample and reports the median and sample standard deviation. Backward-only timing reuses a prepared graph. The memory probe takes the largest per-rank increase in PyTorch-allocated bytes above the phase baseline, including the local gradient when produced. Time ratios are baseline / candidate. Memory ratios are candidate / baseline. Uniform plots use run 2 and linear axes.

## Reproduce the extra checks

Use a separate checkout at `b2e034ac19a28bfb48593f45a391417da3e93193` with compatible CUDA packages and both commits available. Set `EVIDENCE` to the absolute path of the extracted archive. Run from the repository root.

```bash
export PYTHONPATH="$PWD:$EVIDENCE"
git show 5302142f7e602a46401a719300d39e7703ea7cd0:rl_engine/backends/shared/triton/embedding/vocab_parallel_embedding.py > "$EVIDENCE/baseline.py"
sha256sum -c "$EVIDENCE/cloud/source.sha256"
cp "$EVIDENCE/cloud/revision.txt" ./revision.txt
CUDA_VISIBLE_DEVICES=0 python "$EVIDENCE/parity.py" cuda
CUDA_VISIBLE_DEVICES=0 python "$EVIDENCE/compare.py" compare.json
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$EVIDENCE/walkthrough/verify.py"
```

The main suite uses the benchmark and tests checked into PR 901. To replay the complete runner on a clean disposable worker, copy `run.sh`, `parity.py`, `compare.py`, the extracted `baseline.py`, `cloud/source.sha256` and `cloud/revision.txt` to the root of that checkout before running `bash run.sh`. The figure check above runs separately.
