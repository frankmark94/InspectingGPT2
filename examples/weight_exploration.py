#!/usr/bin/env python3
"""
Weight Exploration Example

This script demonstrates comprehensive analysis of weight matrices in GPT-2,
including statistical properties, patterns, and visualizations.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model_loader import ModelLoader
from weight_analyzer import WeightAnalyzer
from visualization_utils import VisualizationUtils

def analyze_all_weights(weight_analyzer):
    """Analyze all weight matrices in the model."""
    print("\n" + "="*50)
    print("COMPREHENSIVE WEIGHT MATRIX ANALYSIS")
    print("="*50)
    
    # Get all weights
    weights = weight_analyzer.get_all_weight_matrices()
    print(f"Total weight matrices found: {len(weights)}")
    
    # Categorize weights by component
    embedding_weights = {k: v for k, v in weights.items() if 'wte' in k or 'wpe' in k}
    attention_weights = {k: v for k, v in weights.items() if 'attn' in k}
    mlp_weights = {k: v for k, v in weights.items() if 'mlp' in k}
    ln_weights = {k: v for k, v in weights.items() if 'ln' in k}
    
    print(f"\nWeight Matrix Breakdown:")
    print(f"  • Embedding weights: {len(embedding_weights)}")
    print(f"  • Attention weights: {len(attention_weights)}")
    print(f"  • MLP weights: {len(mlp_weights)}")
    print(f"  • Layer norm weights: {len(ln_weights)}")
    
    # Show first few weights from each category
    print(f"\nSample Weight Matrices:")
    for category, category_weights in [
        ("Embedding", embedding_weights),
        ("Attention", attention_weights), 
        ("MLP", mlp_weights),
        ("Layer Norm", ln_weights)
    ]:
        print(f"  {category}:")
        for name, weight in list(category_weights.items())[:2]:
            print(f"    • {name}: {weight.shape} ({weight.numel():,} params)")
        if len(category_weights) > 2:
            print(f"    • ... and {len(category_weights) - 2} more")

def analyze_embedding_weights(weight_analyzer, tokenizer):
    """Analyze token and position embedding weights."""
    print("\n" + "="*50)  
    print("EMBEDDING WEIGHT ANALYSIS")
    print("="*50)
    
    # Analyze token embeddings
    print("Token Embedding Statistics:")
    token_analysis = weight_analyzer.analyze_weight_statistics('wte.weight')
    wte_stats = token_analysis['wte.weight']
    
    print(f"  • Shape: {wte_stats['shape']}")
    print(f"  • Total parameters: {wte_stats['total_params']:,}")
    print(f"  • Mean: {wte_stats['mean']:.6f}")
    print(f"  • Standard deviation: {wte_stats['std']:.6f}")
    print(f"  • Min/Max: {wte_stats['min']:.6f} / {wte_stats['max']:.6f}")
    print(f"  • Frobenius norm: {wte_stats['frobenius_norm']:.2f}")
    print(f"  • Sparsity: {wte_stats['sparsity']:.1%}")
    
    # Analyze position embeddings
    print("\nPosition Embedding Statistics:")
    pos_analysis = weight_analyzer.analyze_weight_statistics('wpe.weight')
    wpe_stats = pos_analysis['wpe.weight']
    
    print(f"  • Shape: {wpe_stats['shape']}")
    print(f"  • Total parameters: {wpe_stats['total_params']:,}")
    print(f"  • Mean: {wpe_stats['mean']:.6f}")
    print(f"  • Standard deviation: {wpe_stats['std']:.6f}")
    print(f"  • Min/Max: {wpe_stats['min']:.6f} / {wpe_stats['max']:.6f}")
    print(f"  • Frobenius norm: {wpe_stats['frobenius_norm']:.2f}")
    print(f"  • Sparsity: {wpe_stats['sparsity']:.1%}")
    
    # Analyze embedding similarities
    print("\nToken Embedding Similarity Analysis:")
    try:
        similarity_analysis = weight_analyzer.get_embedding_similarities(top_k=10)
        
        print(f"  • Embedding matrix shape: {similarity_analysis['embedding_shape']}")
        print(f"  • Mean similarity: {similarity_analysis['mean_similarity']:.4f}")
        print(f"  • Similarity std: {similarity_analysis['std_similarity']:.4f}")
        
        print(f"\n  Top 5 Similar Token Pairs:")
        for i, pair in enumerate(similarity_analysis['top_similar_pairs'][:5]):
            token1 = tokenizer.decode([pair['token1_id']])
            token2 = tokenizer.decode([pair['token2_id']])
            similarity = pair['similarity']
            print(f"    {i+1}. '{token1}' ↔ '{token2}': {similarity:.4f}")
            
    except Exception as e:
        print(f"  • Error in similarity analysis: {e}")

def analyze_attention_weights(weight_analyzer, layer_indices=[0, 1, 2]):
    """Analyze attention weight patterns across layers."""
    print("\n" + "="*50)
    print("ATTENTION WEIGHT ANALYSIS")
    print("="*50)
    
    for layer_idx in layer_indices:
        try:
            print(f"\n--- Layer {layer_idx} Attention Weights ---")
            attention_analysis = weight_analyzer.analyze_attention_weight_patterns(layer_idx)
            
            print(f"Attention Configuration:")
            print(f"  • Number of heads: {attention_analysis['num_heads']}")
            print(f"  • Head dimension: {attention_analysis['head_dim']}")
            
            # Combined QKV analysis
            qkv_stats = attention_analysis['combined_qkv_analysis']
            print(f"\nCombined Q/K/V Matrix:")
            print(f"  • Shape: {qkv_stats['shape']}")
            print(f"  • Frobenius norm: {qkv_stats['frobenius_norm']:.2f}")
            print(f"  • Mean: {qkv_stats['mean']:.6f}")
            print(f"  • Std: {qkv_stats['std']:.6f}")
            
            # Individual Q/K/V analysis
            for matrix_name, matrix_analysis in [
                ("Query", attention_analysis['query_analysis']),
                ("Key", attention_analysis['key_analysis']),
                ("Value", attention_analysis['value_analysis'])
            ]:
                print(f"\n{matrix_name} Matrix:")
                print(f"  • Shape: {matrix_analysis['shape']}")
                print(f"  • Norm: {matrix_analysis['frobenius_norm']:.2f}")
                print(f"  • Mean: {matrix_analysis['mean']:.6f}")
                print(f"  • Std: {matrix_analysis['std']:.6f}")
            
            # Output projection analysis
            output_stats = attention_analysis['output_proj_analysis']
            print(f"\nOutput Projection:")
            print(f"  • Shape: {output_stats['shape']}")
            print(f"  • Norm: {output_stats['frobenius_norm']:.2f}")
            print(f"  • Mean: {output_stats['mean']:.6f}")
            print(f"  • Std: {output_stats['std']:.6f}")
            
        except Exception as e:
            print(f"Error analyzing layer {layer_idx}: {e}")

def analyze_mlp_weights(weight_analyzer, layer_indices=[0, 1, 2]):
    """Analyze MLP weight patterns."""
    print("\n" + "="*50)
    print("MLP WEIGHT ANALYSIS")
    print("="*50)
    
    for layer_idx in layer_indices:
        try:
            print(f"\n--- Layer {layer_idx} MLP Weights ---")
            mlp_analysis = weight_analyzer.analyze_mlp_weights(layer_idx)
            
            print(f"MLP Configuration:")
            print(f"  • Expansion ratio: {mlp_analysis['expansion_ratio']:.1f}x")
            
            # Expansion weights (c_fc)
            exp_stats = mlp_analysis['expansion_weights']
            print(f"\nExpansion Layer (c_fc):")
            print(f"  • Shape: {exp_stats['shape']}")
            print(f"  • Frobenius norm: {exp_stats['frobenius_norm']:.2f}")
            print(f"  • Mean: {exp_stats['mean']:.6f}")
            print(f"  • Std: {exp_stats['std']:.6f}")
            
            # Contraction weights (c_proj)  
            cont_stats = mlp_analysis['contraction_weights']
            print(f"\nContraction Layer (c_proj):")
            print(f"  • Shape: {cont_stats['shape']}")
            print(f"  • Frobenius norm: {cont_stats['frobenius_norm']:.2f}")
            print(f"  • Mean: {cont_stats['mean']:.6f}")
            print(f"  • Std: {cont_stats['std']:.6f}")
            
        except Exception as e:
            print(f"Error analyzing layer {layer_idx} MLP: {e}")

def find_outlier_neurons(weight_analyzer):
    """Find neurons with unusual weight patterns."""
    print("\n" + "="*50)
    print("OUTLIER NEURON ANALYSIS")
    print("="*50)
    
    # Analyze first few layers for outliers
    for layer_idx in range(min(3, weight_analyzer.config.n_layer)):
        try:
            outlier_analysis = weight_analyzer.find_outlier_neurons(layer_idx, threshold=2.0)
            
            print(f"\n--- Layer {layer_idx} Outlier Analysis ---")
            print(f"Outlier threshold: {outlier_analysis['threshold']} standard deviations")
            
            fc_outliers = outlier_analysis['fc_outlier_neurons']
            proj_outliers = outlier_analysis['proj_outlier_neurons']
            
            print(f"Feed-forward outliers: {len(fc_outliers)} neurons")
            if fc_outliers:
                print(f"  • Outlier neuron indices: {fc_outliers[:10]}")  # Show first 10
                if len(fc_outliers) > 10:
                    print(f"  • ... and {len(fc_outliers) - 10} more")
            
            print(f"Projection outliers: {len(proj_outliers)} neurons")
            if proj_outliers:
                print(f"  • Outlier neuron indices: {proj_outliers[:10]}")  # Show first 10
                if len(proj_outliers) > 10:
                    print(f"  • ... and {len(proj_outliers) - 10} more")
            
            # Show statistics
            fc_stats = outlier_analysis['fc_stats']
            proj_stats = outlier_analysis['proj_stats']
            print(f"FC weight norms - Mean: {fc_stats['mean']:.3f}, Std: {fc_stats['std']:.3f}")
            print(f"Proj weight norms - Mean: {proj_stats['mean']:.3f}, Std: {proj_stats['std']:.3f}")
            
        except Exception as e:
            print(f"Error in outlier analysis for layer {layer_idx}: {e}")

def create_weight_visualizations(weight_analyzer, viz_utils):
    """Create visualizations of weight patterns."""
    print("\n" + "="*50)
    print("WEIGHT VISUALIZATION GENERATION")
    print("="*50)
    
    try:
        # Get key weight matrices for visualization
        weights = weight_analyzer.get_all_weight_matrices()
        
        # Select representative weights
        key_weights = {}
        if 'wte.weight' in weights:
            key_weights['Token Embeddings'] = weights['wte.weight']
        if 'wpe.weight' in weights:
            key_weights['Position Embeddings'] = weights['wpe.weight']
        if 'h.0.attn.c_attn.weight' in weights:
            key_weights['Layer 0 Attention'] = weights['h.0.attn.c_attn.weight']
        if 'h.0.mlp.c_fc.weight' in weights:
            key_weights['Layer 0 MLP FC'] = weights['h.0.mlp.c_fc.weight']
        
        print("Creating weight distribution plots...")
        fig = viz_utils.plot_weight_distribution(key_weights)
        
        # Save the plot
        output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
        os.makedirs(output_path, exist_ok=True)
        plt.savefig(os.path.join(output_path, 'weight_distributions.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Weight distribution plots saved to outputs/weight_distributions.png")
        
        # Create layer comparison visualization
        print("Creating cross-layer weight comparison...")
        layer_comparison = weight_analyzer.get_layer_weight_comparison()
        
        plt.figure(figsize=(12, 8))
        plt.plot(layer_comparison['layer_indices'], layer_comparison['attention_norms'], 
                'o-', label='Attention', linewidth=2, markersize=6)
        plt.plot(layer_comparison['layer_indices'], layer_comparison['mlp_fc_norms'], 
                's-', label='MLP FC', linewidth=2, markersize=6)
        plt.plot(layer_comparison['layer_indices'], layer_comparison['mlp_proj_norms'], 
                '^-', label='MLP Proj', linewidth=2, markersize=6)
        
        plt.xlabel('Layer Index')
        plt.ylabel('Frobenius Norm')
        plt.title('Weight Matrix Norms Across Layers')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(output_path, 'layer_weight_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Layer comparison plot saved to outputs/layer_weight_comparison.png")
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")

def main():
    print("=" * 60)
    print("GPT-2 WEIGHT EXPLORATION DEMONSTRATION")
    print("=" * 60)
    
    try:
        # Load model and initialize analyzers
        print("Loading GPT-2 model and initializing analyzers...")
        loader = ModelLoader("gpt2")
        model, tokenizer = loader.load_model_and_tokenizer()
        weight_analyzer = WeightAnalyzer(model)
        viz_utils = VisualizationUtils()
        
        # Comprehensive weight analysis
        analyze_all_weights(weight_analyzer)
        analyze_embedding_weights(weight_analyzer, tokenizer)
        analyze_attention_weights(weight_analyzer, layer_indices=[0, 1, 2])
        analyze_mlp_weights(weight_analyzer, layer_indices=[0, 1, 2])
        find_outlier_neurons(weight_analyzer)
        create_weight_visualizations(weight_analyzer, viz_utils)
        
        print("\n" + "="*60)
        print("WEIGHT EXPLORATION COMPLETE")
        print("="*60)
        print("\nKey Insights:")
        print("• Token embeddings encode vocabulary relationships")
        print("• Position embeddings provide sequence position information")
        print("• Attention weights show learned query/key/value transformations")
        print("• MLP weights provide non-linear transformations with 4x expansion")
        print("• Weight patterns vary across layers showing specialization")
        print("• Some neurons show outlier behavior indicating specialization")
        
        print("\nGenerated Files:")
        print("• outputs/weight_distributions.png - Weight value distributions")
        print("• outputs/layer_weight_comparison.png - Cross-layer weight norms")
        
        print("\nNext steps:")
        print("• Run attention_patterns.py to explore attention mechanisms")
        print("• Run activation_tracking.py to see information flow")
        print("• Check out the Jupyter notebooks for interactive exploration")
        
    except Exception as e:
        print(f"Error during weight exploration: {e}")
        print("\nTroubleshooting:")
        print("• Ensure model loaded successfully")
        print("• Check if matplotlib is properly installed")
        print("• Verify sufficient memory for analysis")

if __name__ == "__main__":
    main()