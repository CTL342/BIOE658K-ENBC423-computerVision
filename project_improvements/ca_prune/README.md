## Model Compression: Structured Channel Pruning on Pretrained `mbv2_ca.pth`

To evaluate the compressibility of the authors' ImageNet-1K pretrained Coordinate Attention weights (`mbv2_ca.pth`), we adapted the classifier head to ImageNette-320 (10 classes) and applied $L_1$-norm structured channel pruning across standard convolutional layers (`groups == 1`) at 20%, 40%, and 60% target sparsity, followed by an 8-epoch cosine-annealed recovery fine-tune (`lr = 0.002`).

### Pruning Benchmark Results (`ca_prune_results.csv`)

| Target Conv Sparsity (%) | Overall Weight Sparsity (%) | Active Params (M) | Pre-Tune Top-1 Acc (%) | Post-Tune Top-1 Acc (%) | GPU Latency (ms/img) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Pretrained Base)** | 0.00% | 2.682 | 99.21% | **99.21%** | 8.51 ms |
| **20%** | 7.26% | 2.488 | 11.06% | **97.71%** | 8.61 ms |
| **40%** | 13.64% | 2.316 | 9.94% | **89.61%** | 8.68 ms |
| **60%** | 20.87% | 2.123 | 10.17% | **85.89%** | 8.67 ms |

![Structured Pruning Trade-Off](ca_prune_plot.png)

### Key Takeaways
1. **High Compression Efficiency at 20% Sparsity:** Removing 20% of standard convolutional filters reduces total active parameters by 7.23% (`2.682M` $\to$ `2.488M`) with only a 1.50% drop in Top-1 accuracy (`99.21%` $\to$ `97.71%`).
2. **Critical Role of Recovery Fine-Tuning:** Zeroing filters immediately disrupts `BatchNorm` statistics and feature scaling (dropping pre-tune accuracy to ~10–11%), but 8 epochs of recovery training restores +75.7% to +86.7% Top-1 accuracy across all sparsity levels.
3. **Zero-Masking vs. Wall-Clock Latency:** Because PyTorch's `ln_structured` applies zero-masks without physically reshaping dense GPU tensors, inference latency remains constant (~8.5–8.7 ms) on RTX 3090 hardware; realizing physical speedup requires sparse kernel compilation (e.g., TensorRT).

### Reproduction
```bash
python prune.py --data-dir ./imagenette2-320 --weights ./mbv2_ca.pth
```