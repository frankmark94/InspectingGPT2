#!/usr/bin/env python3
"""
Quick Start Example

This script provides a comprehensive demonstration of all model inspector capabilities
in a single, easy-to-run example. Perfect for getting started quickly.
"""

import sys
import os
import time

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import matplotlib.pyplot as plt
from model_loader import ModelLoader
from architecture_inspector import ArchitectureInspector
from weight_analyzer import WeightAnalyzer
from attention_explorer import AttentionExplorer
from activation_tracer import ActivationTracer
from visualization_utils import VisualizationUtils

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "="*60)
    print(f"{title}")
    print("="*60)

def print_subsection(title):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")

def quick_model_overview(model, tokenizer, inspector):
    """Quick overview of the model."""
    print_section("QUICK MODEL OVERVIEW")
    
    # Basic model info
    print("Basic Model Information:")
    model_info = inspector.get_model_summary()
    basic_info = model_info['basic_info']
    
    print(f"  • Model: {basic_info['model_type']}")
    print(f"  • Parameters: {model_info['parameter_count']['total']:,}")
    print(f"  • Layers: {basic_info['num_layers']}")
    print(f"  • Attention heads: {basic_info['num_attention_heads']}")
    print(f"  • Embedding dimension: {basic_info['embedding_dim']}")
    print(f"  • Context length: {basic_info['context_length']}")
    
    # Quick tokenization test
    sample_text = "GPT-2 is a transformer language model."
    tokens = tokenizer.tokenize(sample_text)
    print(f"\nTokenization Example:")
    print(f"  Text: '{sample_text}'")
    print(f"  Tokens: {tokens}")
    print(f"  Count: {len(tokens)} tokens")

def quick_architecture_analysis(inspector):
    """Quick architecture analysis."""
    print_section("ARCHITECTURE ANALYSIS")
    
    # Layer structure
    print("Layer Structure (first 3 layers):")
    for layer_idx in range(min(3, inspector.config.n_layer)):
        layer_details = inspector.get_layer_details(layer_idx)
        
        print(f"  Layer {layer_idx}:")
        attn_shape = layer_details['attention_weights']['c_attn']['shape']
        mlp_fc_shape = layer_details['mlp_weights']['c_fc']['shape'] 
        mlp_proj_shape = layer_details['mlp_weights']['c_proj']['shape']
        
        attn_params = np.prod(attn_shape)
        mlp_params = np.prod(mlp_fc_shape) + np.prod(mlp_proj_shape)
        
        print(f"    • Attention: {attn_shape} ({attn_params:,} params)")
        print(f"    • MLP FC: {mlp_fc_shape} ({np.prod(mlp_fc_shape):,} params)")
        print(f"    • MLP Proj: {mlp_proj_shape} ({np.prod(mlp_proj_shape):,} params)")
    
    # Parameter breakdown
    summary = inspector.get_model_summary()
    param_counts = summary['parameter_count']
    total = param_counts['total']
    
    print(f"\nParameter Distribution:")
    for component, count in param_counts.items():
        if component != 'total' and count > 0:
            percentage = (count / total) * 100
            print(f"  • {component.replace('_', ' ').title()}: "
                  f"{count:,} ({percentage:.1f}%)")

def quick_weight_analysis(weight_analyzer):
    """Quick weight analysis."""
    print_section("WEIGHT ANALYSIS")
    
    # Get all weights
    weights = weight_analyzer.get_all_weight_matrices()
    print(f"Found {len(weights)} weight matrices")
    
    # Analyze key weights
    key_weights = ['wte.weight', 'wpe.weight', 'h.0.attn.c_attn.weight', 'h.0.mlp.c_fc.weight']
    
    print("\nKey Weight Statistics:")
    for weight_name in key_weights:
        if weight_name in weights:
            analysis = weight_analyzer.analyze_weight_statistics(weight_name)
            stats = analysis[weight_name]
            
            display_name = {
                'wte.weight': 'Token Embeddings',
                'wpe.weight': 'Position Embeddings',
                'h.0.attn.c_attn.weight': 'Layer 0 Attention',
                'h.0.mlp.c_fc.weight': 'Layer 0 MLP FC'
            }[weight_name]
            
            print(f"  {display_name}:")
            print(f"    Shape: {stats['shape']}")
            print(f"    Mean: {stats['mean']:.6f}")
            print(f"    Std: {stats['std']:.6f}")
            print(f"    Norm: {stats['frobenius_norm']:.2f}")
    
    # Embedding similarities
    try:
        print("\nToken Embedding Similarities:")
        similarity_analysis = weight_analyzer.get_embedding_similarities(top_k=5)
        
        print(f"  Mean similarity: {similarity_analysis['mean_similarity']:.4f}")
        print(f"  Top similar pairs:")
        
        # Note: This would need tokenizer access to decode tokens
        for i, pair in enumerate(similarity_analysis['top_similar_pairs'][:3]):
            print(f"    {i+1}. Token {pair['token1_id']} ↔ Token {pair['token2_id']}: "
                  f"{pair['similarity']:.4f}")
            
    except Exception as e:
        print(f"  Similarity analysis error: {e}")

def quick_attention_analysis(explorer):
    """Quick attention analysis."""
    print_section("ATTENTION ANALYSIS")
    
    sample_text = "The quick brown fox jumps over the lazy dog."
    print(f"Analyzing attention for: '{sample_text}'")
    
    try:
        analysis = explorer.analyze_attention_patterns(sample_text)
        
        print(f"\nAttention Summary:")
        print(f"  • Input tokens: {analysis['sequence_length']}")
        print(f"  • Layers analyzed: {len(analysis['layer_analysis'])}")
        
        # Show layer-wise entropy
        print(f"\nLayer Attention Entropy (first 5 layers):")
        for layer_data in analysis['layer_analysis'][:5]:
            layer_idx = layer_data['layer_index']
            mean_entropy = layer_data['layer_mean_entropy']
            print(f"  Layer {layer_idx}: {mean_entropy:.3f}")
        
        # Show global patterns
        global_patterns = analysis['global_patterns']
        print(f"\nMost Attended Tokens:")
        for i, token_info in enumerate(global_patterns['most_attended_tokens'][:3]):
            token = token_info['token']
            attention = token_info['total_attention_received']
            print(f"  {i+1}. '{token}': {attention:.3f}")
            
    except Exception as e:
        print(f"Attention analysis error: {e}")

def quick_activation_analysis(tracer):
    """Quick activation analysis."""
    print_section("ACTIVATION ANALYSIS")
    
    sample_text = "Machine learning transforms data into insights."
    print(f"Analyzing activations for: '{sample_text}'")
    
    try:
        analysis = tracer.analyze_activation_flow(sample_text)
        
        print(f"\nActivation Flow Summary:")
        print(f"  • Input tokens: {len(analysis['tokens'])}")
        print(f"  • Layers analyzed: {len(analysis['layer_statistics'])}")
        
        # Show activation statistics for key layers
        key_layers = [0, len(analysis['layer_statistics'])//2, len(analysis['layer_statistics'])-1]
        
        print(f"\nActivation Statistics (key layers):")
        for layer_idx in key_layers:
            if layer_idx < len(analysis['layer_statistics']):
                layer_stats = analysis['layer_statistics'][layer_idx]
                activation_stats = layer_stats['activation_stats']
                
                print(f"  Layer {layer_stats['layer_index']} ({layer_stats['layer_type']}):")
                print(f"    Mean: {activation_stats['mean']:.6f}")
                print(f"    Std: {activation_stats['std']:.6f}")
                print(f"    Norm: {activation_stats['norm']:.2f}")
                print(f"    Sparsity: {activation_stats['sparsity']:.3%}")
        
        # Flow patterns
        flow_patterns = analysis['activation_flow_patterns']
        norms = flow_patterns['layer_norms']
        
        print(f"\nActivation Flow Patterns:")
        print(f"  • Layer norms range: {min(norms):.2f} - {max(norms):.2f}")
        print(f"  • Norm progression: "
              f"{flow_patterns['norm_progression']['increasing_layers']} increasing, "
              f"{flow_patterns['norm_progression']['decreasing_layers']} decreasing")
              
    except Exception as e:
        print(f"Activation analysis error: {e}")

def create_quick_visualizations(weight_analyzer, explorer, viz_utils):
    """Create some quick visualizations."""
    print_section("QUICK VISUALIZATIONS")
    
    # Create output directory
    output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_path, exist_ok=True)
    
    try:
        print("Creating visualizations...")
        
        # 1. Weight distribution plot
        weights = weight_analyzer.get_all_weight_matrices()
        key_weights = {}
        
        weight_names = ['wte.weight', 'wpe.weight', 'h.0.attn.c_attn.weight']
        display_names = ['Token Embeddings', 'Position Embeddings', 'Layer 0 Attention']
        
        for weight_name, display_name in zip(weight_names, display_names):
            if weight_name in weights:
                key_weights[display_name] = weights[weight_name]
        
        if key_weights:
            fig = viz_utils.plot_weight_distribution(key_weights)
            plt.savefig(os.path.join(output_path, 'quick_weight_distributions.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Created weight distribution plot")
        
        # 2. Attention heatmap
        sample_text = "The transformer processes sequences efficiently."
        tokenizer = explorer.tokenizer
        encoded = tokenizer(sample_text, return_tensors="pt", truncation=True, max_length=16)
        
        attention_data = explorer.get_attention_weights(
            encoded['input_ids'], encoded.get('attention_mask')
        )
        
        if attention_data['attention_weights']:
            # Get first layer, first head
            layer_0_attention = attention_data['attention_weights'][0][0][0]  # [seq, seq]
            tokens = attention_data['tokens']
            
            fig = viz_utils.plot_attention_heatmap(
                layer_0_attention, tokens, 0, 0
            )
            plt.savefig(os.path.join(output_path, 'quick_attention_heatmap.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Created attention heatmap")
        
        # 3. Layer weight comparison
        layer_comparison = weight_analyzer.get_layer_weight_comparison()
        
        plt.figure(figsize=(10, 6))
        plt.plot(layer_comparison['layer_indices'], layer_comparison['attention_norms'], 
                'o-', label='Attention', linewidth=2, markersize=6)
        plt.plot(layer_comparison['layer_indices'], layer_comparison['mlp_fc_norms'], 
                's-', label='MLP FC', linewidth=2, markersize=6)
        
        plt.xlabel('Layer Index')
        plt.ylabel('Frobenius Norm')
        plt.title('Weight Norms Across Layers')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(output_path, 'quick_layer_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Created layer comparison plot")
        
        print(f"\nVisualizations saved to: {output_path}")
        print("Files created:")
        print("  • quick_weight_distributions.png")
        print("  • quick_attention_heatmap.png") 
        print("  • quick_layer_comparison.png")
        
    except Exception as e:
        print(f"Visualization error: {e}")

def print_next_steps():
    """Print suggested next steps."""
    print_section("NEXT STEPS")
    
    print("Congratulations! You've completed the quick start tour.")
    print("\nTo dive deeper, try these examples:")
    print("  • basic_model_loading.py - Detailed model loading")
    print("  • architecture_analysis.py - Comprehensive architecture analysis")
    print("  • weight_exploration.py - In-depth weight analysis")
    print("  • attention_patterns.py - Attention mechanism exploration")
    print("  • activation_tracking.py - Activation flow analysis")
    print("  • visualization_demos.py - Advanced visualization techniques")
    
    print("\nExplore the Jupyter notebooks:")
    print("  • 01_basic_exploration.ipynb - Interactive basic exploration")
    print("  • 02_architecture_deep_dive.ipynb - Detailed architecture analysis")
    print("  • Additional notebooks for attention and visualization")
    
    print("\nKey directories:")
    print("  • examples/ - Standalone demonstration scripts")
    print("  • notebooks/ - Interactive Jupyter notebooks")
    print("  • src/ - Core analysis modules")
    print("  • outputs/ - Generated visualizations and results")
    
    print("\nFor help and guidance:")
    print("  • Read CLAUDE.md for development guidance")
    print("  • Check requirements.txt for dependencies")
    print("  • Run individual examples with -h for help")

def main():
    print("=" * 60)
    print("GPT-2 MODEL INSPECTOR - QUICK START")
    print("=" * 60)
    print("This script demonstrates all major capabilities in one go!")
    print("Perfect for getting started and seeing what's possible.")
    
    start_time = time.time()
    
    try:
        # Initialize everything
        print_section("INITIALIZATION")
        print("Loading GPT-2 model and initializing all components...")
        
        loader = ModelLoader("gpt2")
        model, tokenizer = loader.load_model_and_tokenizer()
        
        inspector = ArchitectureInspector(model)
        weight_analyzer = WeightAnalyzer(model)
        explorer = AttentionExplorer(model, tokenizer)
        tracer = ActivationTracer(model, tokenizer)
        viz_utils = VisualizationUtils()
        
        print("✓ All components initialized successfully!")
        
        # Run all analyses
        quick_model_overview(model, tokenizer, inspector)
        quick_architecture_analysis(inspector)
        quick_weight_analysis(weight_analyzer)
        quick_attention_analysis(explorer)
        quick_activation_analysis(tracer)
        create_quick_visualizations(weight_analyzer, explorer, viz_utils)
        
        # Wrap up
        elapsed = time.time() - start_time
        
        print_section("QUICK START COMPLETE")
        print(f"✓ Analysis completed in {elapsed:.1f} seconds")
        print("\nSummary of what we explored:")
        print("  • Model architecture and parameter distribution")
        print("  • Weight matrices and their statistical properties")
        print("  • Attention patterns and head behavior")
        print("  • Activation flow through the network")
        print("  • Visualizations of key model components")
        
        print_next_steps()
        
    except Exception as e:
        print(f"\n❌ Error during quick start: {e}")
        print("\nTroubleshooting:")
        print("  • Ensure you have internet connection for model download")
        print("  • Check that all dependencies are installed: pip install -r requirements.txt")
        print("  • Verify you have sufficient memory (model needs ~500MB)")
        print("  • Try running individual example scripts to isolate issues")

if __name__ == "__main__":
    main()