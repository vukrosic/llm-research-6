# LLM Ablation Studies

This directory contains a comprehensive ablation study framework for analyzing the impact of different architectural and training choices on LLM performance.

## Overview

The ablation studies systematically test various components of the model to understand their contribution to performance. This includes:

- **Architecture ablations**: Model size, attention types, activation functions, normalization
- **Training ablations**: Optimizers, learning rates, mixed precision, regularization
- **Data ablations**: Sequence lengths, dataset sizes

## Quick Start

### Run All Experiments
```bash
python run_ablations.py
```

### Run Specific Experiment
```bash
python run_ablations.py --experiment baseline
python run_ablations.py --experiment adamw_optimizer
```

### List Available Experiments
```bash
python run_ablations.py --list
```

### Analyze Results
```bash
python run_ablations.py --analyze
```

## Available Experiments

### Architecture Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `tiny_model` | 192d, 4L, 6H | Smaller model, faster training |
| `large_model` | 512d, 8L, 8H | Larger model, potentially better performance |
| `wide_model` | 384d, 6L, 12H | Wider layers, more parameters |
| `deep_model` | 384d, 12L, 8H | Deeper model, longer training |

### Optimizer Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `adamw_optimizer` | AdamW instead of Muon | Different optimization dynamics |
| `sgd_optimizer` | SGD with momentum | Simpler optimization |
| `no_weight_decay` | Muon without weight decay | Less regularization |

### Positional Embedding Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `no_rotary` | Absolute positional embeddings | Different position encoding |
| `no_pos_embeddings` | No positional information | Test position importance |

### Activation Function Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `gelu_activation` | GeLU instead of SiLU | Different activation dynamics |
| `relu_activation` | ReLU instead of SiLU | Simpler activation |

### Normalization Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `layer_norm` | LayerNorm instead of RMSNorm | Different normalization |
| `batch_norm` | BatchNorm instead of RMSNorm | Batch-level normalization |

### Regularization Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `no_dropout` | Remove dropout | Less overfitting protection |
| `high_dropout` | 20% dropout | More regularization |
| `no_gradient_accumulation` | No gradient accumulation | Different batching |

### Precision and Training Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `no_mixed_precision` | FP32 training | Slower but more stable |
| `higher_lr` | 0.02 learning rate | Faster convergence |
| `lower_lr` | 0.005 learning rate | More stable training |

### Data Ablations

| Experiment | Description | Expected Impact |
|------------|-------------|-----------------|
| `short_sequences` | 256 sequence length | Faster training |
| `long_sequences` | 1024 sequence length | Better context modeling |
| `less_data` | 250K tokens | Data-limited training |
| `more_data` | 750K tokens | More training data |

## Results Structure

After running experiments, results are saved in `ablation_results/`:

```
ablation_results/
├── baseline/
│   ├── config.json
│   ├── results.json
│   └── model_checkpoint.pt (if saved)
├── adamw_optimizer/
│   ├── config.json
│   ├── results.json
│   └── ...
├── ablation_summary.csv
└── ablation_plots.png
```

## Output Files

### `config.json`
Contains the experiment configuration and hyperparameters used.

### `results.json`
Contains training metrics and final evaluation results:
- `val_loss`: Final validation loss
- `val_accuracy`: Final validation accuracy
- `val_perplexity`: Final validation perplexity
- `training_time_seconds`: Total training time
- `total_parameters`: Model parameter count

### `ablation_summary.csv`
Summary of all experiments sorted by validation loss.

### `ablation_plots.png`
Visualization plots showing:
- Validation loss by experiment
- Validation accuracy by experiment
- Training time vs performance
- Parameter count vs performance

## Custom Experiments

To create custom ablation experiments, modify the `create_ablation_experiments()` function in `ablation_studies.py`:

```python
experiments.append(AblationConfig(
    name="my_custom_experiment",
    description="Description of your experiment",
    base_config=ModelConfig(),
    # Modify parameters here
    d_model=256,
    learning_rate=0.001,
    use_rotary=False,
    # ... other modifications
))
```

## Key Metrics to Watch

When analyzing results, focus on:

1. **Validation Loss**: Primary metric for model performance
2. **Training Time**: Efficiency of different configurations
3. **Parameter Count**: Computational cost
4. **Perplexity**: Language modeling quality

## Best Practices

1. **Start Small**: Use `--max 3` to test a few experiments first
2. **Baseline First**: Always run the baseline experiment for comparison
3. **Monitor Resources**: Large models require significant GPU memory
4. **Save Results**: Keep the `ablation_results/` directory for future analysis

## Troubleshooting

### Out of Memory Errors
- Reduce batch size in ModelConfig
- Use smaller model sizes (tiny_model, small configurations)
- Enable gradient accumulation

### Slow Training
- Use shorter sequence lengths
- Reduce number of layers
- Use mixed precision (keep use_amp=True)

### Import Errors
- Ensure all required packages are installed
- Check Python environment and PyTorch version

## Dependencies

The ablation framework requires:
- PyTorch
- Transformers
- Datasets
- NumPy
- Pandas
- Matplotlib
- TQDM

Install with:
```bash
pip install torch transformers datasets numpy pandas matplotlib tqdm
```

## Expected Runtime

Training times vary significantly by experiment:
- **Small models** (tiny_model): ~5-10 minutes
- **Baseline model**: ~15-30 minutes
- **Large models**: ~45-90 minutes
- **All experiments**: Several hours to days

Use `--max N` to limit experiments during development.
