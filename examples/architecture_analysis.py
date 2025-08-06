#!/usr/bin/env python3
"""
Architecture Analysis Example

This script demonstrates comprehensive analysis of GPT-2's transformer architecture,
including layer structure, parameter counts, and component relationships.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
from model_loader import ModelLoader
from architecture_inspector import ArchitectureInspector

def analyze_layer_structure(inspector, max_layers=3):
    """Analyze the structure of transformer layers in detail."""
    print("\n" + "="*50)
    print("DETAILED LAYER STRUCTURE ANALYSIS")
    print("="*50)
    
    for layer_idx in range(min(max_layers, inspector.config.n_layer)):
        print(f"\n--- LAYER {layer_idx} ANALYSIS ---")
        
        # Get detailed layer information
        layer_details = inspector.get_layer_details(layer_idx)
        
        print("Attention Components:")
        for comp_name, comp_info in layer_details['attention_weights'].items():
            shape = comp_info['shape']
            desc = comp_info['description']
            param_count = np.prod(shape)
            print(f"  • {comp_name}: {shape} ({param_count:,} params) - {desc}")
        
        print("MLP Components:")
        for comp_name, comp_info in layer_details['mlp_weights'].items():
            shape = comp_info['shape']
            desc = comp_info['description']
            param_count = np.prod(shape)
            print(f"  • {comp_name}: {shape} ({param_count:,} params) - {desc}")
        
        print("Layer Normalization:")
        for comp_name, comp_info in layer_details['layer_norms'].items():
            shape = comp_info['weight_shape']
            desc = comp_info['description']
            param_count = np.prod(shape)
            print(f"  • {comp_name}: {shape} ({param_count:,} params) - {desc}")

def analyze_attention_heads(inspector, layer_idx=0):
    """Analyze attention head structure in detail."""
    print(f"\n" + "="*50)
    print(f"ATTENTION HEAD ANALYSIS (Layer {layer_idx})")
    print("="*50)
    
    head_info = inspector.get_attention_head_info(layer_idx)
    
    print(f"Layer {head_info['layer_index']} Attention Heads:")
    print(f"  • Number of heads: {head_info['num_heads']}")
    print(f"  • Head dimension: {head_info['head_dim']}")
    print(f"  • Combined QKV matrix shape: {head_info['combined_qkv_shape']}")
    
    print(f"\nIndividual Q/K/V Matrix Shapes:")
    for matrix_name, shape in head_info['individual_matrices'].items():
        total_params = np.prod(shape)
        print(f"  • {matrix_name.replace('_', ' ').title()}: {shape} ({total_params:,} params)")
    
    print(f"\nPer-Head Matrix Shapes:")
    for shape_name, shape in head_info['per_head_shapes'].items():
        print(f"  • {shape_name.replace('_', ' ').title()}: {shape}")
    
    print(f"\nHead Organization:")
    print(f"  • Each head processes {head_info['head_dim']}-dimensional representations")
    print(f"  • {head_info['num_heads']} heads work in parallel")
    print(f"  • Total attention dimension: {head_info['num_heads'] * head_info['head_dim']}")

def analyze_parameter_distribution(inspector):
    """Analyze parameter distribution across model components."""
    print("\n" + "="*50)
    print("PARAMETER DISTRIBUTION ANALYSIS")
    print("="*50)
    
    summary = inspector.get_model_summary()
    param_counts = summary['parameter_count']
    
    print("Parameter Breakdown:")
    total_params = param_counts['total']
    
    for component, count in param_counts.items():
        if component != 'total':
            percentage = (count / total_params) * 100
            print(f"  • {component.replace('_', ' ').title()}: {count:,} ({percentage:.1f}%)")
    
    print(f"\nTotal Parameters: {total_params:,}")
    
    # Analyze parameter efficiency
    print("\nParameter Efficiency Insights:")
    embedding_ratio = param_counts['embedding'] / total_params
    attention_ratio = param_counts['attention'] / total_params
    ff_ratio = param_counts['feed_forward'] / total_params
    
    print(f"  • Embeddings use {embedding_ratio:.1%} of parameters")
    print(f"  • Attention mechanisms use {attention_ratio:.1%} of parameters")
    print(f"  • Feed-forward networks use {ff_ratio:.1%} of parameters")
    print(f"  • Feed-forward networks are {ff_ratio/attention_ratio:.1f}x larger than attention")

def analyze_embedding_layers(inspector):
    """Analyze embedding layer structure."""
    print("\n" + "="*50)
    print("EMBEDDING LAYER ANALYSIS")
    print("="*50)
    
    summary = inspector.get_model_summary()
    embedding_info = summary['embedding_info']
    
    print("Token Embedding (wte):")
    token_emb = embedding_info['token_embedding']
    print(f"  • Shape: {token_emb['shape']}")
    print(f"  • Vocabulary size: {token_emb['vocab_size']:,} tokens")
    print(f"  • Embedding dimension: {token_emb['embedding_dim']}")
    print(f"  • Total parameters: {np.prod(token_emb['shape']):,}")
    
    print("\nPosition Embedding (wpe):")
    pos_emb = embedding_info['position_embedding']
    print(f"  • Shape: {pos_emb['shape']}")
    print(f"  • Maximum positions: {pos_emb['max_positions']:,}")
    print(f"  • Embedding dimension: {pos_emb['embedding_dim']}")
    print(f"  • Total parameters: {np.prod(pos_emb['shape']):,}")
    
    print(f"\nEmbedding Insights:")
    print(f"  • Context length: {pos_emb['max_positions']} tokens")
    print(f"  • Each token gets {token_emb['embedding_dim']}-dimensional representation")
    print(f"  • Position and token embeddings are added together")

def compare_model_variants():
    """Compare different GPT-2 model variants."""
    print("\n" + "="*60)
    print("GPT-2 MODEL VARIANT COMPARISON")
    print("="*60)
    
    variants = [
        ("gpt2", "GPT-2 Small"),
        ("gpt2-medium", "GPT-2 Medium"),
        ("gpt2-large", "GPT-2 Large"),
        ("gpt2-xl", "GPT-2 XL")
    ]
    
    print(f"{'Variant':<15} {'Parameters':<12} {'Layers':<8} {'Heads':<6} {'Embed Dim':<10} {'Context':<8}")
    print("-" * 65)
    
    for variant_name, display_name in variants:
        try:
            # Load model configuration without downloading weights
            from transformers import GPT2Config
            config = GPT2Config.from_pretrained(variant_name)
            
            # Estimate parameters (approximate)
            vocab_size = config.vocab_size
            n_positions = config.n_positions  
            n_embd = config.n_embd
            n_layer = config.n_layer
            n_head = config.n_head
            n_inner = getattr(config, 'n_inner', None) or 4 * n_embd
            
            # Rough parameter calculation
            embed_params = vocab_size * n_embd + n_positions * n_embd
            layer_params = n_layer * (
                3 * n_embd * n_embd +  # QKV projection
                n_embd * n_embd +      # attention output
                n_embd * n_inner +     # MLP expansion
                n_inner * n_embd +     # MLP contraction
                2 * n_embd             # layer norms
            )
            total_params = embed_params + layer_params
            
            print(f"{display_name:<15} {total_params/1e6:>8.0f}M    {n_layer:<8} {n_head:<6} {n_embd:<10} {n_positions:<8}")
            
        except Exception as e:
            print(f"{display_name:<15} {'Error':<12} {'N/A':<8} {'N/A':<6} {'N/A':<10} {'N/A':<8}")

def main():
    print("=" * 60)
    print("GPT-2 ARCHITECTURE ANALYSIS DEMONSTRATION")
    print("=" * 60)
    
    try:
        # Load model
        print("Loading GPT-2 model...")
        loader = ModelLoader("gpt2")
        model, tokenizer = loader.load_model_and_tokenizer()
        inspector = ArchitectureInspector(model)
        
        # Comprehensive architecture overview
        print("\n1. COMPREHENSIVE ARCHITECTURE OVERVIEW")
        inspector.print_architecture_summary()
        
        # Detailed layer analysis
        analyze_layer_structure(inspector, max_layers=3)
        
        # Attention head analysis
        analyze_attention_heads(inspector, layer_idx=0)
        
        # Parameter distribution
        analyze_parameter_distribution(inspector)
        
        # Embedding analysis
        analyze_embedding_layers(inspector)
        
        # Model variant comparison
        compare_model_variants()
        
        print("\n" + "="*60)
        print("ARCHITECTURE ANALYSIS COMPLETE")
        print("="*60)
        print("\nKey Takeaways:")
        print("• GPT-2 uses a decoder-only transformer architecture")
        print("• Each layer has multi-head attention + position-wise MLP")
        print("• Most parameters are in the MLP feed-forward networks")
        print("• Attention heads work in parallel on different representation subspaces")
        print("• Larger models primarily scale layers, heads, and embedding dimensions")
        
        print("\nNext steps:")
        print("• Run weight_exploration.py to analyze weight matrices")
        print("• Run attention_patterns.py to explore attention mechanisms")
        print("• Check out the Jupyter notebooks for interactive analysis")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        print("\nTroubleshooting:")
        print("• Ensure model is loaded correctly")
        print("• Check internet connection for model download")
        print("• Verify sufficient memory is available")

if __name__ == "__main__":
    main()