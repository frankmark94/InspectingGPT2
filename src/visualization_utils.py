import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd

class VisualizationUtils:
    """Utility class for creating visualizations of model components and analyses."""
    
    def __init__(self, style: str = 'seaborn-v0_8', figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualization utilities.
        
        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        plt.style.use(style)
        self.default_figsize = figsize
        sns.set_palette("husl")
    
    def plot_attention_heatmap(self, attention_matrix: torch.Tensor, 
                              tokens: List[str], 
                              layer_idx: int, 
                              head_idx: int,
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Create a heatmap visualization of attention weights.
        
        Args:
            attention_matrix: Attention weights [seq_len, seq_len]
            tokens: List of token strings
            layer_idx: Layer index for title
            head_idx: Attention head index for title
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        attention_np = attention_matrix.detach().numpy()
        
        fig, ax = plt.subplots(figsize=self.default_figsize)
        
        # Create heatmap
        sns.heatmap(
            attention_np,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='Blues',
            cbar=True,
            square=True,
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )
        
        ax.set_title(f'Attention Heatmap - Layer {layer_idx}, Head {head_idx}')
        ax.set_xlabel('Keys (Attended To)')
        ax.set_ylabel('Queries (Attending From)')
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_weight_distribution(self, weights: Dict[str, torch.Tensor], 
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot distributions of weight values across different layers.
        
        Args:
            weights: Dictionary of weight tensors
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        weight_names = list(weights.keys())[:4]  # Show up to 4 weight matrices
        
        for i, weight_name in enumerate(weight_names):
            weight_data = weights[weight_name].detach().numpy().flatten()
            
            axes[i].hist(weight_data, bins=50, alpha=0.7, density=True)
            axes[i].set_title(f'Weight Distribution: {weight_name}')
            axes[i].set_xlabel('Weight Value')
            axes[i].set_ylabel('Density')
            axes[i].grid(True, alpha=0.3)
            
            # Add statistics text
            mean_val = np.mean(weight_data)
            std_val = np.std(weight_data)
            axes[i].axvline(mean_val, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_val:.3f}')
            axes[i].axvline(mean_val + std_val, color='orange', linestyle='--', alpha=0.7, label=f'+1σ: {mean_val + std_val:.3f}')
            axes[i].axvline(mean_val - std_val, color='orange', linestyle='--', alpha=0.7, label=f'-1σ: {mean_val - std_val:.3f}')
            axes[i].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_layer_statistics(self, layer_stats: List[Dict[str, Any]], 
                            metric: str = 'norm',
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot statistics across layers.
        
        Args:
            layer_stats: List of layer statistics
            metric: Metric to plot ('norm', 'mean', 'std', etc.)
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        layer_indices = [stats['layer_index'] for stats in layer_stats]
        
        # Extract different component statistics
        attention_stats = []
        mlp_stats = []
        ln_stats = []
        
        for stats in layer_stats:
            if 'attention' in stats:
                attention_stats.append(stats['attention'].get(metric, 0))
            if 'mlp' in stats:
                mlp_stats.append(stats['mlp'].get(metric, 0))
            if 'layer_norm' in stats:
                ln_stats.append(stats['layer_norm'].get(metric, 0))
        
        fig, ax = plt.subplots(figsize=self.default_figsize)
        
        if attention_stats:
            ax.plot(layer_indices[:len(attention_stats)], attention_stats, 'o-', label='Attention', linewidth=2, markersize=6)
        if mlp_stats:
            ax.plot(layer_indices[:len(mlp_stats)], mlp_stats, 's-', label='MLP', linewidth=2, markersize=6)
        if ln_stats:
            ax.plot(layer_indices[:len(ln_stats)], ln_stats, '^-', label='Layer Norm', linewidth=2, markersize=6)
        
        ax.set_xlabel('Layer Index')
        ax.set_ylabel(f'{metric.capitalize()}')
        ax.set_title(f'{metric.capitalize()} Across Layers')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_embedding_similarity_matrix(self, similarity_matrix: torch.Tensor, 
                                       token_ids: List[int],
                                       tokenizer,
                                       top_k: int = 50,
                                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot similarity matrix for token embeddings.
        
        Args:
            similarity_matrix: Token similarity matrix
            token_ids: Token IDs to visualize
            tokenizer: Tokenizer for token conversion
            top_k: Number of top tokens to show
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        # Select top_k most frequent tokens
        selected_ids = token_ids[:top_k]
        selected_matrix = similarity_matrix[selected_ids][:, selected_ids]
        
        tokens = [tokenizer.decode([tid]) for tid in selected_ids]
        
        fig, ax = plt.subplots(figsize=(12, 12))
        
        sns.heatmap(
            selected_matrix.detach().numpy(),
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='coolwarm',
            center=0,
            square=True,
            ax=ax,
            cbar_kws={'label': 'Cosine Similarity'}
        )
        
        ax.set_title(f'Token Embedding Similarity Matrix (Top {top_k} tokens)')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_activation_flow(self, layer_norms: List[float], 
                           layer_changes: List[float],
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot activation flow through layers.
        
        Args:
            layer_norms: Norms of activations at each layer
            layer_changes: Changes between consecutive layers
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        layer_indices = list(range(len(layer_norms)))
        
        # Plot activation norms
        ax1.plot(layer_indices, layer_norms, 'o-', linewidth=2, markersize=6, color='blue')
        ax1.set_xlabel('Layer Index')
        ax1.set_ylabel('Activation Norm')
        ax1.set_title('Activation Magnitude Through Layers')
        ax1.grid(True, alpha=0.3)
        
        # Plot changes between layers
        if layer_changes and any(x is not None for x in layer_changes):
            change_indices = [i+1 for i, change in enumerate(layer_changes) if change is not None]
            valid_changes = [change for change in layer_changes if change is not None]
            
            ax2.bar(change_indices, valid_changes, alpha=0.7, color='orange')
            ax2.set_xlabel('Layer Index')
            ax2.set_ylabel('Change from Previous Layer')
            ax2.set_title('Layer-to-Layer Changes')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_attention_head_specialization(self, head_analysis: Dict[str, Any],
                                         save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot attention head specialization analysis.
        
        Args:
            head_analysis: Results from attention head analysis
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        heads = head_analysis.get('head_specialization', [])
        
        if not heads:
            fig, ax = plt.subplots(figsize=self.default_figsize)
            ax.text(0.5, 0.5, 'No head analysis data available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Extract data for plotting
        layer_indices = [head['layer_index'] for head in heads]
        head_indices = [head['head_index'] for head in heads]
        entropies = [head['mean_entropy'] for head in heads]
        max_attentions = [head['mean_max_attention'] for head in heads]
        consistency_scores = [head['consistency_score'] for head in heads]
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Entropy by layer
        for layer_idx in set(layer_indices):
            layer_entropies = [entropies[i] for i, l in enumerate(layer_indices) if l == layer_idx]
            layer_heads = [head_indices[i] for i, l in enumerate(layer_indices) if l == layer_idx]
            ax1.scatter(layer_heads, layer_entropies, label=f'Layer {layer_idx}', s=50)
        
        ax1.set_xlabel('Head Index')
        ax1.set_ylabel('Mean Entropy')
        ax1.set_title('Attention Entropy by Head')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Max attention by layer
        for layer_idx in set(layer_indices):
            layer_max_att = [max_attentions[i] for i, l in enumerate(layer_indices) if l == layer_idx]
            layer_heads = [head_indices[i] for i, l in enumerate(layer_indices) if l == layer_idx]
            ax2.scatter(layer_heads, layer_max_att, label=f'Layer {layer_idx}', s=50)
        
        ax2.set_xlabel('Head Index')
        ax2.set_ylabel('Mean Max Attention')
        ax2.set_title('Max Attention by Head')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Consistency scores
        ax3.scatter(entropies, consistency_scores, c=layer_indices, s=50, cmap='viridis')
        ax3.set_xlabel('Mean Entropy')
        ax3.set_ylabel('Consistency Score')
        ax3.set_title('Head Consistency vs Entropy')
        ax3.grid(True, alpha=0.3)
        
        # Distribution of consistency scores
        ax4.hist(consistency_scores, bins=20, alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Consistency Score')
        ax4.set_ylabel('Count')
        ax4.set_title('Distribution of Head Consistency Scores')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_attention_plot(self, attention_data: Dict[str, Any]) -> go.Figure:
        """
        Create an interactive attention visualization using Plotly.
        
        Args:
            attention_data: Attention analysis results
            
        Returns:
            Plotly figure
        """
        if 'layer_analysis' not in attention_data:
            return go.Figure()
        
        # Create subplots for different layers
        num_layers = len(attention_data['layer_analysis'])
        fig = make_subplots(
            rows=1, cols=min(num_layers, 4),
            subplot_titles=[f'Layer {i}' for i in range(min(num_layers, 4))],
            specs=[[{'secondary_y': False}] * min(num_layers, 4)]
        )
        
        for i, layer_data in enumerate(attention_data['layer_analysis'][:4]):
            entropies = [head['entropy'] for head in layer_data['heads']]
            head_indices = [head['head_index'] for head in layer_data['heads']]
            
            fig.add_trace(
                go.Scatter(
                    x=head_indices,
                    y=entropies,
                    mode='markers+lines',
                    name=f'Layer {i}',
                    marker=dict(size=8),
                    hovertemplate='Head: %{x}<br>Entropy: %{y:.3f}<extra></extra>'
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Attention Head Entropy Across Layers',
            showlegend=False,
            height=400
        )
        
        return fig
    
    def plot_neuron_activation_distribution(self, activations: List[float],
                                          neuron_info: Dict[str, Any],
                                          save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot distribution of a specific neuron's activations.
        
        Args:
            activations: List of activation values
            neuron_info: Information about the neuron
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram
        ax1.hist(activations, bins=30, alpha=0.7, density=True, edgecolor='black')
        ax1.set_xlabel('Activation Value')
        ax1.set_ylabel('Density')
        ax1.set_title(f'Activation Distribution\nLayer {neuron_info.get("layer_index", "?")}, '
                     f'Neuron {neuron_info.get("neuron_index", "?")}')
        ax1.grid(True, alpha=0.3)
        
        # Add statistics
        mean_val = np.mean(activations)
        std_val = np.std(activations)
        ax1.axvline(mean_val, color='red', linestyle='--', alpha=0.8, label=f'Mean: {mean_val:.3f}')
        ax1.axvline(mean_val + std_val, color='orange', linestyle='--', alpha=0.8, label=f'+1σ')
        ax1.axvline(mean_val - std_val, color='orange', linestyle='--', alpha=0.8, label=f'-1σ')
        ax1.legend()
        
        # Box plot
        ax2.boxplot(activations, vert=True)
        ax2.set_ylabel('Activation Value')
        ax2.set_title('Activation Box Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def save_all_plots(self, analyses: Dict[str, Any], output_dir: str):
        """
        Save all generated plots to specified directory.
        
        Args:
            analyses: Dictionary of analysis results
            output_dir: Directory to save plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate and save different types of plots based on available data
        if 'attention_analysis' in analyses:
            # Create attention plots
            pass
        
        if 'weight_analysis' in analyses:
            # Create weight plots
            pass
        
        if 'activation_analysis' in analyses:
            # Create activation plots
            pass