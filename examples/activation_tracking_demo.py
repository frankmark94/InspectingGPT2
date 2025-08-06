#!/usr/bin/env python3
"""
Enhanced Activation Tracking Example

This script demonstrates comprehensive activation tracing capabilities
including information flow analysis, neuron probing, and gradient-based attribution.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import matplotlib.pyplot as plt

from model_loader import ModelLoader
from activation_tracer import ActivationTracer

def main():
    print("="*60)
    print("ENHANCED ACTIVATION TRACKING DEMONSTRATION")
    print("="*60)
    
    # Load model and initialize tracer
    print("\n🔧 Loading GPT-2 model...")
    loader = ModelLoader("gpt2")
    model, tokenizer = loader.load_model_and_tokenizer()
    tracer = ActivationTracer(model, tokenizer)
    
    print(f"✓ Model loaded: {model.config.n_layer} layers, {model.config.n_embd} dimensions")
    
    # Example 1: Basic activation flow analysis
    print("\n📊 1. ACTIVATION FLOW ANALYSIS")
    sample_text = "The artificial intelligence system learns complex patterns from data."
    print(f"Analyzing: '{sample_text}'")
    
    flow_analysis = tracer.analyze_activation_flow(sample_text)
    
    print(f"✓ Flow analysis complete:")
    print(f"  • Tokens: {len(flow_analysis['tokens'])}")
    print(f"  • Layers analyzed: {len(flow_analysis['layer_statistics'])}")
    
    # Show layer statistics
    layer_stats = flow_analysis['layer_statistics']
    print(f"  • Activation ranges:")
    for i in [0, len(layer_stats)//2, len(layer_stats)-1]:  # First, middle, last
        stats = layer_stats[i]['activation_stats']
        layer_type = "Embedding" if i == 0 else f"Layer {i}"
        print(f"    {layer_type}: mean={stats['mean']:.4f}, norm={stats['norm']:.2f}")
    
    # Information flow analysis
    info_flow = flow_analysis['information_flow']
    print(f"  • Information flow similarity: {info_flow['mean_similarity']:.3f}")
    
    # Example 2: Gradient-based attribution
    print("\n🎯 2. GRADIENT-BASED ATTRIBUTION")
    attribution_text = "Machine learning algorithms process natural language efficiently."
    print(f"Computing attributions for: '{attribution_text}'")
    
    # Tokenize input
    encoded = tokenizer(attribution_text, return_tensors="pt", truncation=True, max_length=32)
    
    # Trace gradients for last token prediction
    grad_result = tracer.trace_gradients(encoded['input_ids'])
    
    tokens = grad_result['tokens']
    attributions = grad_result['attribution_scores']['token_attributions']
    
    print(f"✓ Attribution analysis complete:")
    print(f"  • Target token: '{grad_result['target_token']}'")
    print(f"  • Total attribution: {grad_result['attribution_scores']['total_attribution']:.3f}")
    
    # Show top attributed tokens
    token_attr_pairs = list(zip(tokens, attributions))
    sorted_pairs = sorted(token_attr_pairs, key=lambda x: x[1], reverse=True)
    
    print(f"  • Top 3 most important tokens:")
    for i, (token, score) in enumerate(sorted_pairs[:3]):
        print(f"    {i+1}. '{token}': {score:.4f}")
    
    # Example 3: Neuron probing
    print("\n🔍 3. NEURON PROBING ANALYSIS")
    probe_texts = [
        "Scientists develop new machine learning methods.",
        "Researchers create advanced artificial intelligence systems.",
        "Engineers build sophisticated neural network architectures."
    ]
    
    print(f"Probing neurons across {len(probe_texts)} similar texts...")
    
    # Probe specific neurons in middle layer
    layer_to_probe = model.config.n_layer // 2  # Middle layer
    neurons_to_probe = [50, 100, 200, 300]  # Sample neurons
    
    neuron_analysis = tracer.probe_neuron_activations(
        probe_texts,
        layer_index=layer_to_probe,
        neuron_indices=neurons_to_probe,
        neuron_type='hidden'
    )
    
    print(f"✓ Neuron probing complete:")
    print(f"  • Layer probed: {layer_to_probe}")
    print(f"  • Neurons analyzed: {len(neuron_analysis['neuron_indices'])}")
    
    # Show consistency analysis
    cross_text = neuron_analysis['cross_text_analysis']
    if cross_text:
        most_consistent = max(cross_text.items(), key=lambda x: x[1]['consistency'])
        least_consistent = min(cross_text.items(), key=lambda x: x[1]['consistency'])
        
        print(f"  • Most consistent neuron: {most_consistent[0]} (score: {most_consistent[1]['consistency']:.3f})")
        print(f"  • Least consistent neuron: {least_consistent[0]} (score: {least_consistent[1]['consistency']:.3f})")
    
    # Example 4: Comparative analysis
    print("\n📈 4. COMPARATIVE ACTIVATION ANALYSIS")
    text_types = {
        'Technical': "Neural networks optimize parameters using gradient descent algorithms.",
        'Literary': "The golden sunset painted the sky with brilliant colors.",
        'Conversational': "How are you feeling today? Everything going well?"
    }
    
    print("Comparing activation patterns across text types...")
    comparison_results = {}
    
    for text_type, text in text_types.items():
        analysis = tracer.analyze_activation_flow(text, max_length=32)
        
        # Extract key metrics
        layer_stats = analysis['layer_statistics']
        metrics = {
            'mean_activation': np.mean([layer['activation_stats']['mean'] for layer in layer_stats]),
            'mean_norm': np.mean([layer['activation_stats']['norm'] for layer in layer_stats]),
            'info_flow_similarity': analysis['information_flow']['mean_similarity']
        }
        comparison_results[text_type] = metrics
    
    print("✓ Comparative analysis complete:")
    for text_type, metrics in comparison_results.items():
        print(f"  • {text_type:13s}: activation={metrics['mean_activation']:.4f}, "
              f"norm={metrics['mean_norm']:.2f}, similarity={metrics['info_flow_similarity']:.3f}")
    
    # Create visualizations
    print("\n📊 5. CREATING VISUALIZATIONS")
    
    try:
        # Activation heatmap
        print("Creating activation flow heatmap...")
        fig1 = tracer.create_activation_heatmap(flow_analysis)
        
        # Gradient visualization
        print("Creating gradient attribution plot...")
        fig2 = tracer.create_gradient_visualization(grad_result)
        
        # Save visualizations
        output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        fig1.savefig(os.path.join(output_dir, 'activation_flow_example.png'), dpi=150, bbox_inches='tight')
        fig2.savefig(os.path.join(output_dir, 'gradient_attribution_example.png'), dpi=150, bbox_inches='tight')
        
        print(f"✓ Visualizations saved to {output_dir}/")
        
        # Close figures to free memory
        plt.close(fig1)
        plt.close(fig2)
        
    except Exception as e:
        print(f"Note: Visualization creation encountered: {e}")
    
    print("\n" + "="*60)
    print("ACTIVATION TRACKING DEMONSTRATION COMPLETE")
    print("="*60)
    print("\nKey capabilities demonstrated:")
    print("• Comprehensive activation flow analysis through all layers")
    print("• Gradient-based token attribution for interpretability")
    print("• Individual neuron probing and consistency analysis")
    print("• Comparative analysis across different text types")
    print("• Rich visualizations of activation patterns and attributions")
    print("\nFor more detailed analysis, run the Jupyter notebook:")
    print("jupyter notebook notebooks/05_activation_tracing.ipynb")

if __name__ == "__main__":
    main()