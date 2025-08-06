#!/usr/bin/env python3
"""
Activation Tracking Example

This script demonstrates comprehensive analysis of activation flow through GPT-2 layers,
including neuron probing, information flow tracking, and activation pattern analysis.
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
from activation_tracer import ActivationTracer
from visualization_utils import VisualizationUtils

def analyze_activation_flow_single_text(tracer, sample_text):
    """Analyze activation flow for a single input text."""
    print("\n" + "="*50)
    print("SINGLE TEXT ACTIVATION FLOW ANALYSIS")
    print("="*50)
    
    print(f"Analyzing activation flow for: '{sample_text}'")
    
    # Get comprehensive activation flow analysis
    analysis = tracer.analyze_activation_flow(sample_text)
    
    print(f"\nBasic Information:")
    print(f"  • Input text: {analysis['input_text']}")
    print(f"  • Number of tokens: {len(analysis['tokens'])}")
    print(f"  • Tokens: {analysis['tokens']}")
    print(f"  • Number of layers analyzed: {len(analysis['layer_statistics'])}")
    
    print(f"\nLayer-by-Layer Activation Statistics:")
    for layer_stats in analysis['layer_statistics'][:5]:  # Show first 5 layers
        layer_idx = layer_stats['layer_index']
        layer_type = layer_stats['layer_type']
        activation_stats = layer_stats['activation_stats']
        
        print(f"\n  --- Layer {layer_idx} ({layer_type}) ---")
        print(f"  • Mean activation: {activation_stats['mean']:.6f}")
        print(f"  • Std activation: {activation_stats['std']:.6f}")
        print(f"  • Activation range: [{activation_stats['min']:.6f}, {activation_stats['max']:.6f}]")
        print(f"  • Activation norm: {activation_stats['norm']:.2f}")
        print(f"  • Sparsity: {activation_stats['sparsity']:.3%}")
        print(f"  • Positive ratio: {activation_stats['positive_ratio']:.3%}")
        
        # Show token representation analysis
        token_reprs = layer_stats['token_representations'][:3]  # First 3 tokens
        print(f"  • Token representations (first 3):")
        for token_info in token_reprs:
            token = token_info['token']
            repr_stats = token_info['representation_stats']
            print(f"    '{token}' (pos {token_info['position']}): "
                  f"norm={repr_stats['norm']:.3f}, "
                  f"mean={repr_stats['mean']:.6f}")
    
    if len(analysis['layer_statistics']) > 5:
        print(f"\n  ... and {len(analysis['layer_statistics']) - 5} more layers")
    
    # Activation flow patterns
    print(f"\nActivation Flow Patterns:")
    flow_patterns = analysis['activation_flow_patterns']
    
    layer_norms = flow_patterns['layer_norms'][:8]  # Show first 8
    print(f"  • Layer activation norms: {[f'{norm:.2f}' for norm in layer_norms]}")
    
    layer_changes = flow_patterns['layer_changes'][:7]  # Show first 7 changes
    valid_changes = [f'{change:.3f}' if change is not None else 'N/A' for change in layer_changes]
    print(f"  • Layer-to-layer changes: {valid_changes}")
    
    norm_progression = flow_patterns['norm_progression']
    print(f"  • Increasing norm layers: {norm_progression['increasing_layers']}")
    print(f"  • Decreasing norm layers: {norm_progression['decreasing_layers']}")
    
    # Information flow analysis
    print(f"\nInformation Flow Analysis:")
    info_flow = analysis['information_flow']
    
    if 'error' not in info_flow:
        print(f"  • Mean first-to-last similarity: {info_flow['mean_similarity']:.3f}")
        print(f"  • Similarity std: {info_flow['std_similarity']:.3f}")
        
        print(f"  • Token similarity examples:")
        for token_sim in info_flow['token_similarities'][:3]:
            token = token_sim['token']
            similarity = token_sim['similarity']
            print(f"    '{token}': {similarity:.3f}")
    else:
        print(f"  • {info_flow['error']}")
    
    return analysis

def compare_activation_patterns(tracer, sample_texts):
    """Compare activation patterns across different inputs."""
    print("\n" + "="*50)
    print("CROSS-TEXT ACTIVATION COMPARISON")
    print("="*50)
    
    print(f"Comparing activation patterns across {len(sample_texts)} texts...")
    
    comparison = tracer.compare_activation_patterns(sample_texts)
    
    print(f"\nComparison Summary:")
    print(f"  • Number of texts: {comparison['num_comparisons']}")
    print(f"  • Layers compared: {len(comparison['layer_comparisons'])}")
    
    print(f"\nLayer-wise Comparison:")
    for layer_comp in comparison['layer_comparisons'][:5]:  # First 5 layers
        layer_idx = layer_comp['layer_index']
        variance = layer_comp['mean_activation_variance']
        similarity = layer_comp['activation_similarity']
        
        print(f"  Layer {layer_idx}: variance={variance:.6f}, similarity={similarity:.3f}")
    
    if len(comparison['layer_comparisons']) > 5:
        print(f"  ... and {len(comparison['layer_comparisons']) - 5} more layers")
    
    print(f"\nText Samples Analyzed:")
    for i, text in enumerate(comparison['input_texts']):
        print(f"  {i+1}. '{text[:50]}...'")
    
    return comparison

def probe_specific_neurons(tracer, sample_texts, layer_index=1):
    """Probe specific neurons to understand their behavior."""
    print("\n" + "="*50)
    print(f"NEURON PROBING ANALYSIS (Layer {layer_index})")
    print("="*50)
    
    # Note: This is a demonstration of the probing interface
    # The actual implementation would need access to specific neuron activations
    
    print(f"Probing neurons in layer {layer_index} across {len(sample_texts)} texts...")
    
    # Example neuron indices to probe
    neuron_indices = [0, 100, 500, 1000, 2000]  # Sample different neurons
    
    for neuron_idx in neuron_indices[:3]:  # Limit for demo
        try:
            print(f"\n--- Probing Neuron {neuron_idx} ---")
            
            probe_result = tracer.probe_neuron_activations(
                sample_texts, layer_index, neuron_idx
            )
            
            print(f"Neuron {neuron_idx} in Layer {layer_index}:")
            print(f"  • Number of texts analyzed: {probe_result['num_texts']}")
            print(f"  • Activation patterns collected: {len(probe_result['activations_per_text'])}")
            
            # Show summary statistics (would be computed from actual activations)
            summary = probe_result['summary_stats']
            print(f"  • Mean activation: {summary['mean_activation']:.6f}")
            print(f"  • Activation std: {summary['std_activation']:.6f}")
            print(f"  • Max activation: {summary['max_activation']:.6f}")
            print(f"  • Activation frequency: {summary['activation_frequency']:.3%}")
            
        except Exception as e:
            print(f"Error probing neuron {neuron_idx}: {e}")

def find_highly_activated_neurons(tracer, sample_text, layer_index=1):
    """Find neurons with highest activations for given input."""
    print("\n" + "="*50)
    print(f"HIGH ACTIVATION NEURON DISCOVERY (Layer {layer_index})")
    print("="*50)
    
    print(f"Finding highly activated neurons for: '{sample_text[:50]}...'")
    
    try:
        top_neurons = tracer.find_highly_activated_neurons(
            sample_text, layer_index, top_k=10
        )
        
        print(f"\nTop Activated Neurons in Layer {layer_index}:")
        print(f"  • Input text: '{top_neurons['input_text'][:50]}...'")
        print(f"  • Layer analyzed: {top_neurons['layer_index']}")
        
        # Note: The actual implementation would show specific neuron indices and values
        # This is a placeholder showing the structure
        print(f"  • Top neurons found: {len(top_neurons['top_neurons'])}")
        
        # Show activation distribution for the layer
        activation_dist = top_neurons['activation_distribution']
        print(f"  • Layer activation stats:")
        print(f"    Mean: {activation_dist['mean']:.6f}")
        print(f"    Std: {activation_dist['std']:.6f}")
        print(f"    Norm: {activation_dist['norm']:.2f}")
        
    except Exception as e:
        print(f"Error finding highly activated neurons: {e}")

def create_activation_visualizations(tracer, viz_utils, sample_text):
    """Create visualizations of activation patterns."""
    print("\n" + "="*50)
    print("ACTIVATION VISUALIZATION GENERATION")
    print("="*50)
    
    try:
        # Get activation flow analysis
        analysis = tracer.analyze_activation_flow(sample_text)
        
        # Extract layer norms and changes for visualization
        flow_patterns = analysis['activation_flow_patterns']
        layer_norms = flow_patterns['layer_norms']
        layer_changes = flow_patterns['layer_changes']
        
        print(f"Creating activation flow visualizations...")
        
        # Create output directory
        output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
        os.makedirs(output_path, exist_ok=True)
        
        # Create activation flow plot
        fig = viz_utils.plot_activation_flow(layer_norms, layer_changes)
        plt.savefig(os.path.join(output_path, 'activation_flow.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved activation flow plot: activation_flow.png")
        
        # Create layer statistics comparison
        layer_stats = analysis['layer_statistics']
        
        # Extract statistics for plotting
        layer_indices = [stats['layer_index'] for stats in layer_stats]
        mean_activations = [stats['activation_stats']['mean'] for stats in layer_stats]
        std_activations = [stats['activation_stats']['std'] for stats in layer_stats]
        norms = [stats['activation_stats']['norm'] for stats in layer_stats]
        sparsity = [stats['activation_stats']['sparsity'] for stats in layer_stats]
        
        # Create multi-panel plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Mean activations
        ax1.plot(layer_indices, mean_activations, 'o-', linewidth=2, markersize=6)
        ax1.set_title('Mean Activation by Layer')
        ax1.set_xlabel('Layer Index')
        ax1.set_ylabel('Mean Activation')
        ax1.grid(True, alpha=0.3)
        
        # Standard deviations
        ax2.plot(layer_indices, std_activations, 's-', linewidth=2, markersize=6, color='orange')
        ax2.set_title('Activation Standard Deviation by Layer')
        ax2.set_xlabel('Layer Index')
        ax2.set_ylabel('Std Deviation')
        ax2.grid(True, alpha=0.3)
        
        # Norms
        ax3.plot(layer_indices, norms, '^-', linewidth=2, markersize=6, color='green')
        ax3.set_title('Activation Norm by Layer')
        ax3.set_xlabel('Layer Index')
        ax3.set_ylabel('L2 Norm')
        ax3.grid(True, alpha=0.3)
        
        # Sparsity
        ax4.plot(layer_indices, sparsity, 'd-', linewidth=2, markersize=6, color='red')
        ax4.set_title('Activation Sparsity by Layer')
        ax4.set_xlabel('Layer Index')
        ax4.set_ylabel('Sparsity Ratio')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'Activation Statistics Across Layers\nInput: "{sample_text[:50]}..."', 
                     fontsize=14)
        plt.tight_layout()
        
        plt.savefig(os.path.join(output_path, 'layer_activation_statistics.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved layer statistics plot: layer_activation_statistics.png")
        
        # Create token representation evolution plot
        if len(layer_stats) >= 2:
            first_layer = layer_stats[0]
            last_layer = layer_stats[-1]
            
            first_token_norms = [tr['representation_stats']['norm'] 
                               for tr in first_layer['token_representations'][:10]]
            last_token_norms = [tr['representation_stats']['norm'] 
                              for tr in last_layer['token_representations'][:10]]
            tokens = [tr['token'] for tr in first_layer['token_representations'][:10]]
            
            plt.figure(figsize=(12, 6))
            x = range(len(tokens))
            width = 0.35
            
            plt.bar([i - width/2 for i in x], first_token_norms, width, 
                   label=f'Layer {first_layer["layer_index"]}', alpha=0.7)
            plt.bar([i + width/2 for i in x], last_token_norms, width, 
                   label=f'Layer {last_layer["layer_index"]}', alpha=0.7)
            
            plt.xlabel('Token Position')
            plt.ylabel('Representation Norm')
            plt.title('Token Representation Norms: First vs Last Layer')
            plt.xticks(x, [f"'{t}'" for t in tokens], rotation=45, ha='right')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            plt.savefig(os.path.join(output_path, 'token_representation_evolution.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            print("✓ Saved token evolution plot: token_representation_evolution.png")
        
    except Exception as e:
        print(f"Error creating activation visualizations: {e}")

def main():
    print("=" * 60)
    print("GPT-2 ACTIVATION TRACKING DEMONSTRATION")
    print("=" * 60)
    
    # Sample texts for analysis
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models process information through layers.",
        "Natural language processing enables human-computer communication.",
        "Transformers revolutionized the field of artificial intelligence.",
        "Deep neural networks learn complex patterns from data."
    ]
    
    try:
        # Load model and initialize tracer
        print("Loading GPT-2 model and initializing activation tracer...")
        loader = ModelLoader("gpt2")
        model, tokenizer = loader.load_model_and_tokenizer()
        tracer = ActivationTracer(model, tokenizer)
        viz_utils = VisualizationUtils()
        
        print("\n" + "="*60)
        print("STARTING ACTIVATION TRACKING ANALYSIS")
        print("="*60)
        
        # Single text activation flow analysis
        main_text = sample_texts[0]
        single_analysis = analyze_activation_flow_single_text(tracer, main_text)
        
        # Cross-text comparison
        comparison_analysis = compare_activation_patterns(tracer, sample_texts)
        
        # Neuron probing
        probe_specific_neurons(tracer, sample_texts[:3], layer_index=1)
        
        # High activation neuron discovery
        find_highly_activated_neurons(tracer, main_text, layer_index=1)
        
        # Create visualizations
        create_activation_visualizations(tracer, viz_utils, main_text)
        
        print("\n" + "="*60)
        print("ACTIVATION TRACKING ANALYSIS COMPLETE")
        print("="*60)
        print("\nKey Insights:")
        print("• Activations evolve significantly as information flows through layers")
        print("• Different layers show distinct activation patterns and statistics")
        print("• Token representations transform and specialize across layers")
        print("• Activation sparsity and norms vary systematically through the network")
        print("• Individual neurons can be probed to understand their specialization")
        
        print("\nGenerated Files:")
        print("• outputs/activation_flow.png - Layer-by-layer activation flow")
        print("• outputs/layer_activation_statistics.png - Comprehensive layer statistics")
        print("• outputs/token_representation_evolution.png - How token representations evolve")
        
        print("\nNext steps:")
        print("• Run visualization_demos.py for advanced plotting capabilities")
        print("• Explore the Jupyter notebooks for interactive activation analysis")
        print("• Try different input texts to see how activations vary")
        
    except Exception as e:
        print(f"Error during activation tracking: {e}")
        print("\nTroubleshooting:")
        print("• Ensure model loaded successfully")
        print("• Check if activation hooks are working properly")
        print("• Verify sufficient memory for activation computation")
        print("• Try with shorter input texts if memory issues occur")

if __name__ == "__main__":
    main()