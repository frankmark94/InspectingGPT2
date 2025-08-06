#!/usr/bin/env python3
"""
Visualization Demonstrations

This script demonstrates the comprehensive visualization capabilities of the model inspector,
showcasing different types of plots and interactive visualizations.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from model_loader import ModelLoader
from architecture_inspector import ArchitectureInspector
from weight_analyzer import WeightAnalyzer
from attention_explorer import AttentionExplorer
from visualization_utils import VisualizationUtils

def demo_weight_visualizations(weight_analyzer, viz_utils):
    """Demonstrate weight matrix visualizations."""
    print("\n" + "="*50)
    print("WEIGHT VISUALIZATION DEMONSTRATIONS")
    print("="*50)
    
    # Get weight matrices
    weights = weight_analyzer.get_all_weight_matrices()
    
    # Select key weights for visualization
    key_weights = {}
    weight_names = ['wte.weight', 'wpe.weight', 'h.0.attn.c_attn.weight', 'h.0.mlp.c_fc.weight']
    
    for name in weight_names:
        if name in weights:
            display_name = {
                'wte.weight': 'Token Embeddings',
                'wpe.weight': 'Position Embeddings', 
                'h.0.attn.c_attn.weight': 'Layer 0 Attention',
                'h.0.mlp.c_fc.weight': 'Layer 0 MLP FC'
            }[name]
            key_weights[display_name] = weights[name]
    
    print("1. Creating weight distribution plots...")
    
    # Create output directory
    output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_path, exist_ok=True)
    
    # Weight distribution plot
    fig = viz_utils.plot_weight_distribution(key_weights)
    plt.savefig(os.path.join(output_path, 'demo_weight_distributions.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: demo_weight_distributions.png")
    
    # Layer weight comparison
    print("2. Creating layer weight comparison...")
    layer_comparison = weight_analyzer.get_layer_weight_comparison()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(layer_comparison['layer_indices'], layer_comparison['attention_norms'], 
            'o-', label='Attention Weights', linewidth=2, markersize=6)
    ax.plot(layer_comparison['layer_indices'], layer_comparison['mlp_fc_norms'], 
            's-', label='MLP FC Weights', linewidth=2, markersize=6)
    ax.plot(layer_comparison['layer_indices'], layer_comparison['mlp_proj_norms'], 
            '^-', label='MLP Projection', linewidth=2, markersize=6)
    
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Frobenius Norm')
    ax.set_title('Weight Matrix Norms Across All Layers')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(os.path.join(output_path, 'demo_layer_weight_norms.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: demo_layer_weight_norms.png")
    
    # Weight matrix structure visualization
    print("3. Creating weight matrix structure plot...")
    
    # Visualize structure of attention weight matrix
    if 'h.0.attn.c_attn.weight' in weights:
        attn_weight = weights['h.0.attn.c_attn.weight'].detach().numpy()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Full matrix heatmap (subsampled for visibility)
        stride = max(1, attn_weight.shape[0] // 100)  # Sample for large matrices
        sampled_weight = attn_weight[::stride, ::stride]
        
        im1 = ax1.imshow(sampled_weight, cmap='RdBu_r', aspect='auto')
        ax1.set_title('Attention Weight Matrix Structure')
        ax1.set_xlabel('Input Dimension')
        ax1.set_ylabel('Output Dimension')
        plt.colorbar(im1, ax=ax1, label='Weight Value')
        
        # Weight value histogram
        ax2.hist(attn_weight.flatten(), bins=50, alpha=0.7, density=True, edgecolor='black')
        ax2.set_xlabel('Weight Value')
        ax2.set_ylabel('Density')
        ax2.set_title('Weight Value Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Add statistics
        mean_val = np.mean(attn_weight)
        std_val = np.std(attn_weight)
        ax2.axvline(mean_val, color='red', linestyle='--', alpha=0.8, 
                   label=f'Mean: {mean_val:.4f}')
        ax2.axvline(mean_val + std_val, color='orange', linestyle='--', alpha=0.8)
        ax2.axvline(mean_val - std_val, color='orange', linestyle='--', alpha=0.8)
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'demo_weight_structure.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved: demo_weight_structure.png")

def demo_attention_visualizations(explorer, viz_utils, sample_text):
    """Demonstrate attention visualization capabilities."""
    print("\n" + "="*50)
    print("ATTENTION VISUALIZATION DEMONSTRATIONS")
    print("="*50)
    
    print(f"Creating attention visualizations for: '{sample_text}'")
    
    # Get attention data
    tokenizer = explorer.tokenizer
    encoded = tokenizer(sample_text, return_tensors="pt", truncation=True, max_length=32)
    attention_data = explorer.get_attention_weights(encoded['input_ids'], encoded.get('attention_mask'))
    
    tokens = attention_data['tokens']
    attention_weights = attention_data['attention_weights']
    
    output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    
    print("1. Creating attention heatmaps...")
    
    # Create heatmaps for multiple heads
    for layer_idx in range(min(2, len(attention_weights))):
        layer_attention = attention_weights[layer_idx][0]  # Remove batch dim
        
        # Create a subplot for multiple heads in this layer
        num_heads_to_show = min(4, layer_attention.shape[0])
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for head_idx in range(num_heads_to_show):
            head_attention = layer_attention[head_idx]
            
            # Create heatmap on subplot
            sns.heatmap(
                head_attention.detach().numpy(),
                xticklabels=tokens if len(tokens) <= 15 else False,
                yticklabels=tokens if len(tokens) <= 15 else False,
                cmap='Blues',
                square=True,
                ax=axes[head_idx],
                cbar=True,
                cbar_kws={'label': 'Attention Weight'}
            )
            
            axes[head_idx].set_title(f'Head {head_idx}')
            axes[head_idx].set_xlabel('Keys (Attended To)')
            axes[head_idx].set_ylabel('Queries (Attending From)')
            
            if len(tokens) <= 15:
                axes[head_idx].tick_params(axis='x', rotation=45)
        
        plt.suptitle(f'Attention Patterns - Layer {layer_idx}', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, f'demo_attention_layer_{layer_idx}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: demo_attention_layer_{layer_idx}.png")
    
    print("2. Creating attention pattern analysis...")
    
    # Analyze attention patterns
    analysis = explorer.analyze_attention_patterns(sample_text)
    
    # Extract entropy and max attention data
    layer_entropies = []
    head_entropies = []
    layer_indices = []
    head_indices = []
    max_attentions = []
    
    for layer_data in analysis['layer_analysis']:
        layer_idx = layer_data['layer_index']
        layer_entropy_vals = []
        
        for head_data in layer_data['heads']:
            head_idx = head_data['head_index']
            entropy = head_data['entropy']
            max_attn = head_data['max_attention']
            
            layer_indices.append(layer_idx)
            head_indices.append(head_idx)
            head_entropies.append(entropy)
            max_attentions.append(max_attn)
            layer_entropy_vals.append(entropy)
        
        layer_entropies.append(np.mean(layer_entropy_vals))
    
    # Create analysis plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Layer mean entropy
    ax1.plot(range(len(layer_entropies)), layer_entropies, 'o-', linewidth=2, markersize=8)
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Mean Entropy')
    ax1.set_title('Average Attention Entropy by Layer')
    ax1.grid(True, alpha=0.3)
    
    # Head entropy scatter
    scatter1 = ax2.scatter(layer_indices, head_entropies, c=head_indices, 
                          cmap='viridis', s=50, alpha=0.7)
    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Head Entropy')
    ax2.set_title('Attention Entropy by Head and Layer')
    plt.colorbar(scatter1, ax=ax2, label='Head Index')
    ax2.grid(True, alpha=0.3)
    
    # Entropy vs Max attention
    scatter2 = ax3.scatter(head_entropies, max_attentions, c=layer_indices, 
                          cmap='plasma', s=50, alpha=0.7)
    ax3.set_xlabel('Attention Entropy')
    ax3.set_ylabel('Maximum Attention')
    ax3.set_title('Entropy vs Maximum Attention')
    plt.colorbar(scatter2, ax=ax3, label='Layer Index')
    ax3.grid(True, alpha=0.3)
    
    # Head specialization heatmap
    entropy_matrix = np.array(head_entropies).reshape(len(layer_entropies), -1)
    sns.heatmap(entropy_matrix, ax=ax4, cmap='viridis', cbar=True,
                xticklabels=[f'H{i}' for i in range(entropy_matrix.shape[1])],
                yticklabels=[f'L{i}' for i in range(entropy_matrix.shape[0])],
                cbar_kws={'label': 'Entropy'})
    ax4.set_title('Attention Entropy Heatmap (Layer × Head)')
    ax4.set_xlabel('Head Index')
    ax4.set_ylabel('Layer Index')
    
    plt.suptitle(f'Attention Pattern Analysis\nInput: "{sample_text[:40]}..."', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'demo_attention_analysis.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: demo_attention_analysis.png")

def demo_interactive_visualizations(explorer, sample_text):
    """Demonstrate interactive Plotly visualizations."""
    print("\n" + "="*50)
    print("INTERACTIVE VISUALIZATION DEMONSTRATIONS")
    print("="*50)
    
    try:
        print("Creating interactive attention visualization...")
        
        # Get attention analysis
        analysis = explorer.analyze_attention_patterns(sample_text)
        
        # Create interactive plot
        viz_utils = VisualizationUtils()
        fig = viz_utils.create_interactive_attention_plot(analysis)
        
        # Save as HTML
        output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
        html_path = os.path.join(output_path, 'demo_interactive_attention.html')
        fig.write_html(html_path)
        print(f"✓ Saved: demo_interactive_attention.html")
        print(f"  Open {html_path} in your browser to interact with the plot")
        
        # Create additional interactive weight exploration
        print("Creating interactive weight exploration...")
        
        # This would be expanded with more interactive features
        # For now, create a simple interactive plot
        fig = go.Figure()
        
        # Add some sample data
        x_data = list(range(10))
        y_data = [np.random.random() for _ in range(10)]
        
        fig.add_trace(go.Scatter(
            x=x_data,
            y=y_data,
            mode='markers+lines',
            name='Sample Data',
            hovertemplate='X: %{x}<br>Y: %{y:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Interactive Model Explorer (Demo)',
            xaxis_title='Index',
            yaxis_title='Value',
            hovermode='closest'
        )
        
        interactive_path = os.path.join(output_path, 'demo_interactive_explorer.html')
        fig.write_html(interactive_path)
        print(f"✓ Saved: demo_interactive_explorer.html")
        
    except ImportError:
        print("⚠ Plotly not available for interactive visualizations")
        print("  Install with: pip install plotly")
    except Exception as e:
        print(f"Error creating interactive visualizations: {e}")

def demo_custom_analysis_plots(model, tokenizer):
    """Demonstrate custom analysis and plotting capabilities."""
    print("\n" + "="*50)
    print("CUSTOM ANALYSIS DEMONSTRATIONS")
    print("="*50)
    
    output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    
    print("1. Creating model architecture overview...")
    
    # Model architecture summary
    inspector = ArchitectureInspector(model)
    summary = inspector.get_model_summary()
    
    # Create architecture diagram
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Parameter distribution pie chart
    param_counts = summary['parameter_count']
    param_types = []
    param_values = []
    
    for key, value in param_counts.items():
        if key != 'total' and value > 0:
            param_types.append(key.replace('_', ' ').title())
            param_values.append(value)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(param_types)))
    ax1.pie(param_values, labels=param_types, autopct='%1.1f%%', colors=colors)
    ax1.set_title('Parameter Distribution by Component')
    
    # Layer structure visualization
    basic_info = summary['basic_info']
    layer_structure = summary['layer_structure']
    
    layer_indices = [layer['layer_index'] for layer in layer_structure[:8]]
    attn_params = [np.prod(layer['attention']['c_attn_shape']) for layer in layer_structure[:8]]
    mlp_params = [np.prod(layer['mlp']['c_fc_shape']) + np.prod(layer['mlp']['c_proj_shape']) 
                 for layer in layer_structure[:8]]
    
    x = np.arange(len(layer_indices))
    width = 0.35
    
    ax2.bar(x - width/2, attn_params, width, label='Attention', alpha=0.8)
    ax2.bar(x + width/2, mlp_params, width, label='MLP', alpha=0.8)
    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Number of Parameters')
    ax2.set_title('Parameters per Layer (First 8 Layers)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(layer_indices)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Model configuration table
    ax3.axis('tight')
    ax3.axis('off')
    
    config_data = [
        ['Model Type', basic_info['model_type']],
        ['Vocabulary Size', f"{basic_info['vocab_size']:,}"],
        ['Context Length', f"{basic_info['context_length']:,}"],
        ['Embedding Dim', basic_info['embedding_dim']],
        ['Layers', basic_info['num_layers']],
        ['Attention Heads', basic_info['num_attention_heads']],
        ['Head Dimension', basic_info['head_dim']],
        ['Total Parameters', f"{param_counts['total']:,}"]
    ]
    
    table = ax3.table(cellText=config_data, colLabels=['Property', 'Value'],
                     cellLoc='left', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax3.set_title('Model Configuration', pad=20)
    
    # Embedding analysis
    embedding_info = summary['embedding_info']
    token_emb = embedding_info['token_embedding']
    pos_emb = embedding_info['position_embedding']
    
    emb_types = ['Token Embedding', 'Position Embedding']
    emb_sizes = [np.prod(token_emb['shape']), np.prod(pos_emb['shape'])]
    emb_dims = [token_emb['vocab_size'], pos_emb['max_positions']]
    
    x_pos = np.arange(len(emb_types))
    
    ax4_twin = ax4.twinx()
    bars1 = ax4.bar(x_pos - 0.2, emb_sizes, 0.4, label='Parameters', alpha=0.7)
    bars2 = ax4_twin.bar(x_pos + 0.2, emb_dims, 0.4, label='Dimensions', 
                        alpha=0.7, color='orange')
    
    ax4.set_xlabel('Embedding Type')
    ax4.set_ylabel('Number of Parameters', color='blue')
    ax4_twin.set_ylabel('Embedding Dimensions', color='orange')
    ax4.set_title('Embedding Layer Analysis')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(emb_types)
    ax4.grid(True, alpha=0.3)
    
    # Add legends
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.suptitle('GPT-2 Model Architecture Overview', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'demo_architecture_overview.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: demo_architecture_overview.png")
    
    print("2. Creating token analysis visualization...")
    
    # Token analysis
    sample_texts = [
        "The quick brown fox",
        "Machine learning is", 
        "Natural language processing",
        "Deep neural networks"
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, text in enumerate(sample_texts):
        tokens = tokenizer.tokenize(text)
        token_ids = tokenizer.convert_tokens_to_ids(tokens)
        
        axes[i].bar(range(len(tokens)), token_ids, alpha=0.7)
        axes[i].set_title(f'Token IDs: "{text}"')
        axes[i].set_xlabel('Token Position')
        axes[i].set_ylabel('Token ID')
        axes[i].set_xticks(range(len(tokens)))
        axes[i].set_xticklabels([f"'{t}'" for t in tokens], rotation=45, ha='right')
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle('Tokenization Examples', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'demo_tokenization_analysis.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: demo_tokenization_analysis.png")

def main():
    print("=" * 60)
    print("GPT-2 VISUALIZATION DEMONSTRATIONS")
    print("=" * 60)
    
    sample_text = "The transformer architecture revolutionized natural language processing."
    
    try:
        # Load model and initialize components
        print("Loading GPT-2 model and initializing visualization components...")
        loader = ModelLoader("gpt2")
        model, tokenizer = loader.load_model_and_tokenizer()
        
        weight_analyzer = WeightAnalyzer(model)
        explorer = AttentionExplorer(model, tokenizer)
        viz_utils = VisualizationUtils()
        
        print(f"\nUsing sample text: '{sample_text}'")
        
        print("\n" + "="*60)
        print("STARTING VISUALIZATION DEMONSTRATIONS")
        print("="*60)
        
        # Demonstrate different visualization types
        demo_weight_visualizations(weight_analyzer, viz_utils)
        demo_attention_visualizations(explorer, viz_utils, sample_text)
        demo_interactive_visualizations(explorer, sample_text)
        demo_custom_analysis_plots(model, tokenizer)
        
        print("\n" + "="*60)
        print("VISUALIZATION DEMONSTRATIONS COMPLETE")
        print("="*60)
        print("\nGenerated Visualizations:")
        print("• demo_weight_distributions.png - Weight value distributions")
        print("• demo_layer_weight_norms.png - Cross-layer weight comparisons")
        print("• demo_weight_structure.png - Weight matrix structure analysis")
        print("• demo_attention_layer_*.png - Attention heatmaps by layer")
        print("• demo_attention_analysis.png - Comprehensive attention analysis")
        print("• demo_interactive_attention.html - Interactive attention explorer")
        print("• demo_interactive_explorer.html - Interactive model explorer")
        print("• demo_architecture_overview.png - Complete architecture summary")
        print("• demo_tokenization_analysis.png - Tokenization examples")
        
        print("\nVisualization Insights:")
        print("• Weight distributions reveal parameter initialization patterns")
        print("• Attention patterns show head specialization and focus areas")
        print("• Interactive plots enable detailed exploration of model behavior")
        print("• Architecture overviews provide comprehensive model understanding")
        print("• Cross-layer comparisons reveal model depth effects")
        
        print("\nNext steps:")
        print("• Open HTML files in browser for interactive exploration")
        print("• Modify visualization parameters to explore different aspects")
        print("• Use these techniques in the Jupyter notebooks")
        print("• Create custom visualizations for specific research questions")
        
    except Exception as e:
        print(f"Error during visualization demonstrations: {e}")
        print("\nTroubleshooting:")
        print("• Ensure all required packages are installed (matplotlib, seaborn, plotly)")
        print("• Check if output directory is writable")
        print("• Verify sufficient memory for visualization generation")

if __name__ == "__main__":
    main()