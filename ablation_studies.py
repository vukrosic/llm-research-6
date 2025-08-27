import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from llm import (
    MinimalLLM, ModelConfig, train_model, evaluate_model,
    TextTokenDataset, load_and_cache_data, set_seed, Muon
)
from torch.utils.data import DataLoader
import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import numpy as np

@dataclass
class AblationConfig:
    """Configuration for a single ablation experiment"""
    name: str
    description: str
    base_config: ModelConfig

    # Architecture modifications
    d_model: Optional[int] = None
    n_layers: Optional[int] = None
    n_heads: Optional[int] = None
    d_ff: Optional[int] = None

    # Training modifications
    optimizer_type: str = "muon"  # "muon", "adamw", "sgd"
    learning_rate: Optional[float] = None
    use_amp: Optional[bool] = None
    dropout: Optional[float] = None

    # Positional embedding modifications
    use_rotary: bool = True
    use_absolute_pos: bool = False

    # Activation function modifications
    activation: str = "silu"  # "silu", "gelu", "relu"

    # Normalization modifications
    norm_type: str = "rms"  # "rms", "layer", "batch"

    # Data modifications
    max_seq_len: Optional[int] = None
    max_tokens: Optional[int] = None

    # Other flags
    use_gradient_accumulation: bool = True
    use_weight_decay: bool = True

    def get_modified_config(self) -> ModelConfig:
        """Get the modified model config for this ablation"""
        config = ModelConfig(**self.base_config.__dict__)

        # Apply architecture modifications
        if self.d_model is not None:
            config.d_model = self.d_model
            config.d_k = self.d_model // config.n_heads
        if self.n_layers is not None:
            config.n_layers = self.n_layers
        if self.n_heads is not None:
            config.n_heads = self.n_heads
            config.d_k = config.d_model // self.n_heads
        if self.d_ff is not None:
            config.d_ff = self.d_ff
        if self.learning_rate is not None:
            config.muon_lr = self.learning_rate
        if self.use_amp is not None:
            config.use_amp = self.use_amp
        if self.dropout is not None:
            config.dropout = self.dropout
        if self.max_seq_len is not None:
            config.max_seq_len = self.max_seq_len
        if self.max_tokens is not None:
            config.max_tokens = self.max_tokens

        return config

class ModifiedMultiHeadAttention(nn.Module):
    """Modified attention layer for ablation studies"""
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.1,
                 use_rotary: bool = True, use_absolute_pos: bool = False):
        super().__init__()
        from llm import Rotary  # Import here to avoid circular imports

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_rotary = use_rotary
        self.use_absolute_pos = use_absolute_pos

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        if use_rotary:
            self.rotary = Rotary(self.d_k, max_seq_len)
        if use_absolute_pos:
            self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        self.dropout = dropout

    def forward(self, x):
        batch_size, seq_len = x.size(0), x.size(1)

        # Add absolute positional embeddings if requested
        if self.use_absolute_pos:
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
            x = x + self.pos_embedding(positions)

        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        if self.use_rotary:
            Q = self.rotary(Q)
            K = self.rotary(K)

        attn_output = F.scaled_dot_product_attention(
            Q, K, V, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        return self.w_o(attn_output)

class ModifiedFeedForward(nn.Module):
    """Modified feed-forward layer with configurable activation"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = "silu"):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x):
        x = self.linear1(x)
        if self.activation == "silu":
            x = F.silu(x)
        elif self.activation == "gelu":
            x = F.gelu(x)
        elif self.activation == "relu":
            x = F.relu(x)
        x = self.dropout(x)
        return self.linear2(x)

class ModifiedTransformerBlock(nn.Module):
    """Modified transformer block with configurable components"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int,
                 dropout: float = 0.1, use_rotary: bool = True, use_absolute_pos: bool = False,
                 activation: str = "silu", norm_type: str = "rms"):
        super().__init__()
        self.attention = ModifiedMultiHeadAttention(
            d_model, n_heads, max_seq_len, dropout, use_rotary, use_absolute_pos
        )
        self.feed_forward = ModifiedFeedForward(d_model, d_ff, dropout, activation)

        if norm_type == "rms":
            self.norm1 = nn.RMSNorm(d_model)
            self.norm2 = nn.RMSNorm(d_model)
        elif norm_type == "layer":
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
        elif norm_type == "batch":
            self.norm1 = nn.BatchNorm1d(d_model)
            self.norm2 = nn.BatchNorm1d(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # For batch norm, we need to handle the sequence dimension
        if isinstance(self.norm1, nn.BatchNorm1d):
            x_flat = x.view(-1, x.size(-1))
            attn_out = self.attention(self.norm1(x_flat).view_as(x))
        else:
            attn_out = self.attention(self.norm1(x))
        x = x + self.dropout(attn_out)

        if isinstance(self.norm2, nn.BatchNorm1d):
            x_flat = x.view(-1, x.size(-1))
            ff_out = self.feed_forward(self.norm2(x_flat).view_as(x))
        else:
            ff_out = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)
        return x

class AblationLLM(nn.Module):
    """Modified LLM for ablation studies"""
    def __init__(self, config: ModelConfig, ablation_config: AblationConfig):
        super().__init__()
        self.config = config
        self.ablation_config = ablation_config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_dropout = nn.Dropout(config.dropout)

        self.transformer_blocks = nn.ModuleList([
            ModifiedTransformerBlock(
                config.d_model, config.n_heads, config.d_ff, config.max_seq_len,
                config.dropout, ablation_config.use_rotary, ablation_config.use_absolute_pos,
                ablation_config.activation, ablation_config.norm_type
            )
            for _ in range(config.n_layers)
        ])

        if ablation_config.norm_type == "rms":
            self.norm = nn.RMSNorm(config.d_model)
        elif ablation_config.norm_type == "layer":
            self.norm = nn.LayerNorm(config.d_model)
        elif ablation_config.norm_type == "batch":
            self.norm = nn.BatchNorm1d(config.d_model)

        self.output_dropout = nn.Dropout(config.dropout)

        # Tie weights
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        x = self.token_embedding(x) * (self.config.d_model ** 0.5)
        x = self.position_dropout(x)

        for block in self.transformer_blocks:
            x = block(x)

        if isinstance(self.norm, nn.BatchNorm1d):
            x_flat = x.view(-1, x.size(-1))
            x = self.norm(x_flat).view_as(x)
        else:
            x = self.norm(x)
        x = self.output_dropout(x)
        logits = self.lm_head(x)
        return logits

def setup_ablation_optimizer(model: nn.Module, ablation_config: AblationConfig, config: ModelConfig):
    """Setup optimizer based on ablation configuration"""
    if ablation_config.optimizer_type == "muon":
        muon_params = []
        adamw_params = []

        for name, param in model.named_parameters():
            if (param.ndim == 2 and
                'token_embedding' not in name and
                'norm' not in name and
                param.requires_grad):
                muon_params.append(param)
            else:
                adamw_params.append(param)

        lr = config.muon_lr
        muon_optimizer = Muon(muon_params, lr=lr, momentum=0.95)
        adamw_optimizer = torch.optim.AdamW(adamw_params, lr=lr*0.1,
                                          weight_decay=config.weight_decay if ablation_config.use_weight_decay else 0.0)
        return [muon_optimizer, adamw_optimizer]

    elif ablation_config.optimizer_type == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=config.muon_lr,
                                 weight_decay=config.weight_decay if ablation_config.use_weight_decay else 0.0)]

    elif ablation_config.optimizer_type == "sgd":
        return [torch.optim.SGD(model.parameters(), lr=config.muon_lr,
                               momentum=0.9, weight_decay=config.weight_decay if ablation_config.use_weight_decay else 0.0)]

    else:
        raise ValueError(f"Unknown optimizer type: {ablation_config.optimizer_type}")

def create_ablation_experiments() -> List[AblationConfig]:
    """Create a comprehensive set of ablation experiments"""
    base_config = ModelConfig()

    experiments = []

    # 1. Model Size Ablations
    experiments.extend([
        AblationConfig(
            name="tiny_model",
            description="Very small model: 192d, 4L, 6H",
            base_config=base_config,
            d_model=192, n_layers=4, n_heads=6, d_ff=768
        ),
        AblationConfig(
            name="large_model",
            description="Larger model: 512d, 8L, 8H",
            base_config=base_config,
            d_model=512, n_layers=8, n_heads=8, d_ff=2048
        ),
        AblationConfig(
            name="wide_model",
            description="Wide model: 384d, 6L, 12H",
            base_config=base_config,
            d_model=384, n_heads=12, d_ff=1536
        ),
        AblationConfig(
            name="deep_model",
            description="Deep model: 384d, 12L, 8H",
            base_config=base_config,
            n_layers=12
        )
    ])

    # 2. Optimizer Ablations
    experiments.extend([
        AblationConfig(
            name="adamw_optimizer",
            description="AdamW optimizer instead of Muon",
            base_config=base_config,
            optimizer_type="adamw"
        ),
        AblationConfig(
            name="sgd_optimizer",
            description="SGD optimizer instead of Muon",
            base_config=base_config,
            optimizer_type="sgd"
        ),
        AblationConfig(
            name="no_weight_decay",
            description="Muon optimizer without weight decay",
            base_config=base_config,
            use_weight_decay=False
        )
    ])

    # 3. Positional Embedding Ablations
    experiments.extend([
        AblationConfig(
            name="no_rotary",
            description="Absolute positional embeddings instead of rotary",
            base_config=base_config,
            use_rotary=False, use_absolute_pos=True
        ),
        AblationConfig(
            name="no_pos_embeddings",
            description="No positional embeddings",
            base_config=base_config,
            use_rotary=False, use_absolute_pos=False
        )
    ])

    # 4. Activation Function Ablations
    experiments.extend([
        AblationConfig(
            name="gelu_activation",
            description="GeLU activation instead of SiLU",
            base_config=base_config,
            activation="gelu"
        ),
        AblationConfig(
            name="relu_activation",
            description="ReLU activation instead of SiLU",
            base_config=base_config,
            activation="relu"
        )
    ])

    # 5. Normalization Ablations
    experiments.extend([
        AblationConfig(
            name="layer_norm",
            description="LayerNorm instead of RMSNorm",
            base_config=base_config,
            norm_type="layer"
        ),
        AblationConfig(
            name="batch_norm",
            description="BatchNorm instead of RMSNorm",
            base_config=base_config,
            norm_type="batch"
        )
    ])

    # 6. Regularization Ablations
    experiments.extend([
        AblationConfig(
            name="no_dropout",
            description="No dropout regularization",
            base_config=base_config,
            dropout=0.0
        ),
        AblationConfig(
            name="high_dropout",
            description="Higher dropout (0.2)",
            base_config=base_config,
            dropout=0.2
        ),
        AblationConfig(
            name="no_gradient_accumulation",
            description="No gradient accumulation",
            base_config=base_config,
            use_gradient_accumulation=False
        )
    ])

    # 7. Precision and Training Ablations
    experiments.extend([
        AblationConfig(
            name="no_mixed_precision",
            description="Training without mixed precision",
            base_config=base_config,
            use_amp=False
        ),
        AblationConfig(
            name="higher_lr",
            description="Higher learning rate (0.02)",
            base_config=base_config,
            learning_rate=0.02
        ),
        AblationConfig(
            name="lower_lr",
            description="Lower learning rate (0.005)",
            base_config=base_config,
            learning_rate=0.005
        )
    ])

    # 8. Data Ablations
    experiments.extend([
        AblationConfig(
            name="short_sequences",
            description="Shorter sequence length (256)",
            base_config=base_config,
            max_seq_len=256
        ),
        AblationConfig(
            name="long_sequences",
            description="Longer sequence length (1024)",
            base_config=base_config,
            max_seq_len=1024
        ),
        AblationConfig(
            name="less_data",
            description="Less training data (250K tokens)",
            base_config=base_config,
            max_tokens=250000
        ),
        AblationConfig(
            name="more_data",
            description="More training data (750K tokens)",
            base_config=base_config,
            max_tokens=750000
        )
    ])

    return experiments

def run_ablation_experiment(ablation_config: AblationConfig, experiment_dir: str = "ablation_results"):
    """Run a single ablation experiment"""
    print(f"\n🔬 Running ablation: {ablation_config.name}")
    print(f"📝 Description: {ablation_config.description}")

    # Create experiment directory
    exp_dir = os.path.join(experiment_dir, ablation_config.name)
    os.makedirs(exp_dir, exist_ok=True)

    # Get modified config
    config = ablation_config.get_modified_config()

    # Save experiment config
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump({
            "ablation_name": ablation_config.name,
            "description": ablation_config.description,
            "config": config.__dict__,
            "ablation_params": {k: v for k, v in ablation_config.__dict__.items()
                              if k not in ["name", "description", "base_config"]}
        }, f, indent=2, default=str)

    try:
        # Set seed for reproducibility
        set_seed(42)

        # Load data
        print("📚 Loading data...")
        texts, tokenizer, tokens = load_and_cache_data(config)

        # Create datasets
        dataset = TextTokenDataset(tokens, config.max_seq_len)

        # Train/val split
        val_size = len(dataset) // 10
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
        )

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                                shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size,
                              shuffle=False, num_workers=2)

        print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} val samples")

        # Create model
        model = AblationLLM(config, ablation_config)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"📊 Total parameters: {total_params:,}")

        # Train model
        print("🚀 Starting training...")
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

        if start_time:
            start_time.record()

        model, final_metrics = train_model(config, train_loader, val_loader)

        if end_time:
            end_time.record()
            torch.cuda.synchronize()
            training_time = start_time.elapsed_time(end_time) / 1000  # Convert to seconds
        else:
            training_time = 0

        # Save results
        results = {
            "experiment_name": ablation_config.name,
            "description": ablation_config.description,
            "final_metrics": final_metrics,
            "training_time_seconds": training_time,
            "total_parameters": total_params,
            "config": config.__dict__
        }

        with open(os.path.join(exp_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"✅ Experiment completed! Results saved to {exp_dir}")
        return results

    except Exception as e:
        print(f"❌ Experiment failed: {e}")
        error_results = {
            "experiment_name": ablation_config.name,
            "description": ablation_config.description,
            "error": str(e),
            "status": "failed"
        }

        with open(os.path.join(exp_dir, "error.json"), "w") as f:
            json.dump(error_results, f, indent=2)

        return error_results

def create_ablation_plots(df: pd.DataFrame, experiment_dir: str):
    """Create visualization plots for ablation results"""
    try:
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Ablation Study Results', fontsize=16, fontweight='bold')

        # Plot 1: Validation Loss
        axes[0, 0].bar(range(len(df)), df['val_loss'], color='skyblue', alpha=0.8)
        axes[0, 0].set_title('Validation Loss by Experiment')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_xticks(range(len(df)))
        axes[0, 0].set_xticklabels(df['experiment_name'], rotation=45, ha='right')

        # Plot 2: Validation Accuracy
        axes[0, 1].bar(range(len(df)), df['val_accuracy'], color='lightgreen', alpha=0.8)
        axes[0, 1].set_title('Validation Accuracy by Experiment')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_xticks(range(len(df)))
        axes[0, 1].set_xticklabels(df['experiment_name'], rotation=45, ha='right')

        # Plot 3: Training Time vs Performance
        scatter = axes[1, 0].scatter(df['training_time_minutes'], df['val_loss'],
                                   c=df['total_parameters'], cmap='viridis', s=50, alpha=0.7)
        axes[1, 0].set_title('Training Time vs Validation Loss')
        axes[1, 0].set_xlabel('Training Time (minutes)')
        axes[1, 0].set_ylabel('Validation Loss')
        plt.colorbar(scatter, ax=axes[1, 0], label='Parameters')

        # Plot 4: Parameter Count vs Performance
        axes[1, 1].scatter(df['total_parameters'], df['val_loss'], alpha=0.7)
        axes[1, 1].set_title('Parameter Count vs Validation Loss')
        axes[1, 1].set_xlabel('Total Parameters')
        axes[1, 1].set_ylabel('Validation Loss')

        # Add experiment names as labels
        for i, row in df.iterrows():
            axes[1, 1].annotate(row['experiment_name'],
                              (row['total_parameters'], row['val_loss']),
                              xytext=(5, 5), textcoords='offset points',
                              fontsize=8, alpha=0.8)

        plt.tight_layout()
        plt.savefig(os.path.join(experiment_dir, 'ablation_plots.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"📊 Plots saved to {os.path.join(experiment_dir, 'ablation_plots.png')}")

    except Exception as e:
        print(f"⚠️  Could not create plots: {e}")

def analyze_ablation_results(experiment_dir: str = "ablation_results"):
    """Analyze and visualize ablation study results"""
    print("\n📊 Analyzing ablation results...")

    results = []
    failed_experiments = []

    # Load all results
    for exp_name in os.listdir(experiment_dir):
        exp_dir = os.path.join(experiment_dir, exp_name)
        if not os.path.isdir(exp_dir):
            continue

        results_file = os.path.join(exp_dir, "results.json")
        error_file = os.path.join(exp_dir, "error.json")

        if os.path.exists(results_file):
            with open(results_file, "r") as f:
                result = json.load(f)
                results.append(result)
        elif os.path.exists(error_file):
            with open(error_file, "r") as f:
                error_result = json.load(f)
                failed_experiments.append(error_result)
                print(f"⚠️  Failed experiment: {exp_name} - {error_result.get('error', 'Unknown error')}")

    if not results:
        print("❌ No successful experiments found!")
        return

    # Convert to DataFrame for analysis
    df = pd.DataFrame(results)

    # Extract metrics
    df['val_loss'] = df['final_metrics'].apply(lambda x: x['val_loss'])
    df['val_accuracy'] = df['final_metrics'].apply(lambda x: x['val_accuracy'])
    df['val_perplexity'] = df['final_metrics'].apply(lambda x: x['val_perplexity'])
    df['training_time_minutes'] = df['training_time_seconds'] / 60

    # Sort by validation loss
    df_sorted = df.sort_values('val_loss')

    print("\n🏆 Ablation Results Summary:")
    print("=" * 80)
    print(df_sorted[['experiment_name', 'description', 'val_loss', 'val_accuracy',
                     'val_perplexity', 'training_time_minutes', 'total_parameters']].to_string(index=False))

    # Save summary
    summary_file = os.path.join(experiment_dir, "ablation_summary.csv")
    df_sorted.to_csv(summary_file, index=False)
    print(f"\n💾 Summary saved to {summary_file}")

    # Create visualizations
    try:
        create_ablation_plots(df, experiment_dir)
    except Exception as e:
        print(f"⚠️  Could not create plots: {e}")

    # Print key insights
    print("\n🔍 Key Insights:")
    baseline_loss = df[df['experiment_name'] == 'baseline']['val_loss'].iloc[0] if 'baseline' in df['experiment_name'].values else df['val_loss'].min()

    best_exp = df_sorted.iloc[0]
    worst_exp = df_sorted.iloc[-1]

    print(f"  🥇 Best performing: {best_exp['experiment_name']} (Loss: {best_exp['val_loss']:.4f})")
    print(f"  🥉 Worst performing: {worst_exp['experiment_name']} (Loss: {worst_exp['val_loss']:.4f})")

    # Find most impactful changes
    df['loss_change'] = df['val_loss'] - baseline_loss
    impactful_changes = df[df['experiment_name'] != 'baseline'].sort_values('loss_change')
    print("  📈 Most beneficial changes:")
    for _, row in impactful_changes.head(3).iterrows():
        print(f"    + {row['experiment_name']}: {row['loss_change']:+.4f} loss change")

    print("  📉 Most detrimental changes:")
    for _, row in impactful_changes.tail(3).iterrows():
        print(f"    + {row['experiment_name']}: {row['loss_change']:+.4f} loss change")

    if failed_experiments:
        print(f"\n⚠️  {len(failed_experiments)} experiments failed")

if __name__ == "__main__":
    # Create ablation experiments
    experiments = create_ablation_experiments()

    # Add baseline experiment
    baseline_config = AblationConfig(
        name="baseline",
        description="Original model configuration",
        base_config=ModelConfig()
    )
    experiments.insert(0, baseline_config)

    print(f"🔬 Created {len(experiments)} ablation experiments")

    # Run all experiments
    experiment_dir = "ablation_results"
    os.makedirs(experiment_dir, exist_ok=True)

    results = []
    for i, experiment in enumerate(experiments):
        print(f"\n📊 Experiment {i+1}/{len(experiments)}")
        result = run_ablation_experiment(experiment, experiment_dir)
        results.append(result)

    # Analyze results
    analyze_ablation_results(experiment_dir)

    print("\n🎉 Ablation study completed!")
    print(f"📁 Results saved in: {experiment_dir}")
