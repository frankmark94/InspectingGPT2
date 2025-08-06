#!/usr/bin/env python3
"""
Attention Patterns Example

This script demonstrates comprehensive analysis of attention mechanisms in GPT-2,
including attention head behavior, pattern analysis, and specialization detection.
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
from attention_explorer import AttentionExplorer
from visualization_utils import VisualizationUtils

def analyze_single_text_attention(explorer, sample_text):
    """Analyze attention patterns for a single input text."""
    print("\n" + "="*50)
    print("SINGLE TEXT ATTENTION ANALYSIS")
    print("="*50)
    
    print(f"Analyzing text: '{sample_text}'")
    
    # Get comprehensive attention analysis
    analysis = explorer.analyze_attention_patterns(sample_text)
    
    print(f"\nBasic Information:")
    print(f"  • Input text: {analysis['input_text']}")
    print(f"  • Number of tokens: {analysis['sequence_length']}")
    print(f"  • Tokens: {analysis['tokens']}")
    
    print(f"\nLayer-by-Layer Analysis:")
    for layer_data in analysis['layer_analysis'][:3]:  # Show first 3 layers
        layer_idx = layer_data['layer_index']
        print(f"\n  --- Layer {layer_idx} ---")
        print(f"  • Mean entropy across heads: {layer_data['layer_mean_entropy']:.3f}")
        
        # Show head statistics
        print(f"  • Head statistics:")
        for head_data in layer_data['heads'][:4]:  # Show first 4 heads
            head_idx = head_data['head_index']
            print(f"    Head {head_idx}: entropy={head_data['entropy']:.3f}, "
                  f"max_attn={head_data['max_attention']:.3f}")
        
        if len(layer_data['heads']) > 4:
            print(f"    ... and {len(layer_data['heads']) - 4} more heads")
        
        # Show attention distribution info
        attn_dist = layer_data['layer_attention_distribution']
        print(f"  • Attention distribution:")
        print(f"    Diagonal attention: {attn_dist['diagonal_attention']:.3f}")
        print(f"    Off-diagonal attention: {attn_dist['off_diagonal_attention']:.3f}")
        print(f"    Average attention distance: {attn_dist['avg_attention_distance']:.3f}")
    
    # Show global patterns
    print(f"\nGlobal Attention Patterns:")
    global_patterns = analysis['global_patterns']
    
    print(f"  • Most attended tokens:")
    for i, token_info in enumerate(global_patterns['most_attended_tokens'][:3]):
        token = token_info['token']
        attention = token_info['total_attention_received']
        print(f"    {i+1}. '{token}' (pos {token_info['position']}): {attention:.3f}")
    
    print(f"  • Most attending tokens:")
    for i, token_info in enumerate(global_patterns['most_attending_tokens'][:3]):
        token = token_info['token']
        attention = token_info['total_attention_given']
        print(f"    {i+1}. '{token}' (pos {token_info['position']}): {attention:.3f}")
    
    return analysis

def analyze_head_specialization(explorer, sample_texts):
    """Analyze how attention heads specialize across different inputs."""
    print("\n" + "="*50)
    print("ATTENTION HEAD SPECIALIZATION ANALYSIS")
    print("="*50)
    
    print(f"Analyzing head specialization across {len(sample_texts)} texts...")
    
    specialization_analysis = explorer.get_head_specialization(sample_texts)
    
    print(f"\nSpecialization Summary:")
    print(f"  • Number of texts analyzed: {specialization_analysis['num_texts_analyzed']}")
    print(f"  • Total attention heads: {len(specialization_analysis['head_specialization'])}")
    
    # Show most consistent heads
    print(f"\nMost Consistent Heads (stable behavior across inputs):")
    for i, head_info in enumerate(specialization_analysis['most_consistent_heads'][:5]):
        layer = head_info['layer_index']
        head = head_info['head_index']
        consistency = head_info['consistency_score']
        mean_entropy = head_info['mean_entropy']
        print(f"  {i+1}. Layer {layer}, Head {head}: "
              f"consistency={consistency:.3f}, entropy={mean_entropy:.3f}")
    
    # Show most focused heads
    print(f"\nMost Focused Heads (high maximum attention):")
    for i, head_info in enumerate(specialization_analysis['most_focused_heads'][:5]):
        layer = head_info['layer_index']
        head = head_info['head_index']
        max_attention = head_info['mean_max_attention']
        consistency = head_info['consistency_score']
        print(f"  {i+1}. Layer {layer}, Head {head}: "
              f"max_attention={max_attention:.3f}, consistency={consistency:.3f}")
    
    return specialization_analysis

def analyze_attention_to_special_tokens(explorer, sample_texts):
    """Analyze how attention focuses on special token types."""
    print("\n" + "="*50)
    print("SPECIAL TOKEN ATTENTION ANALYSIS")
    print("="*50)
    
    # Analyze a representative text
    sample_text = sample_texts[0] if sample_texts else "The quick brown fox jumps over the lazy dog."
    print(f"Analyzing special token attention in: '{sample_text}'")
    
    special_analysis = explorer.analyze_attention_to_special_tokens(sample_text)
    
    print(f"\nToken Classification:")
    tokens = special_analysis['tokens']
    token_types = special_analysis['token_types']
    
    # Count token types
    type_counts = {}
    for token_type in token_types:
        type_counts[token_type] = type_counts.get(token_type, 0) + 1
    
    print(f"  • Token type distribution:")
    for token_type, count in type_counts.items():
        print(f"    {token_type}: {count} tokens")
    
    print(f"\nToken-by-Token Classification:")
    for i, (token, token_type) in enumerate(zip(tokens[:10], token_types[:10])):
        print(f"  {i:2d}. '{token}' -> {token_type}")
    if len(tokens) > 10:
        print(f"  ... and {len(tokens) - 10} more tokens")

def create_attention_visualizations(explorer, viz_utils, sample_text):
    """Create attention visualizations."""
    print("\n" + "="*50)
    print("ATTENTION VISUALIZATION GENERATION")
    print("="*50)
    
    try:
        # Get attention weights for visualization
        from transformers import GPT2Tokenizer
        tokenizer = explorer.tokenizer
        
        # Tokenize the sample text
        encoded = tokenizer(
            sample_text,
            return_tensors="pt",
            truncation=True,
            max_length=64,  # Keep manageable for visualization
            padding=True
        )
        
        attention_data = explorer.get_attention_weights(
            encoded['input_ids'], 
            encoded.get('attention_mask')
        )
        
        tokens = attention_data['tokens']
        attention_weights = attention_data['attention_weights']
        
        print(f"Creating attention heatmaps for: '{sample_text}'")
        print(f"Tokens: {tokens}")
        
        # Create output directory
        output_path = os.path.join(os.path.dirname(__file__), '..', 'outputs')
        os.makedirs(output_path, exist_ok=True)
        
        # Create heatmaps for first few layers and heads
        for layer_idx in range(min(2, len(attention_weights))):
            layer_attention = attention_weights[layer_idx][0]  # Remove batch dimension
            
            for head_idx in range(min(3, layer_attention.shape[0])):
                head_attention = layer_attention[head_idx]
                
                # Create heatmap
                fig = viz_utils.plot_attention_heatmap(
                    head_attention, tokens, layer_idx, head_idx
                )
                
                # Save the plot
                filename = f'attention_heatmap_l{layer_idx}_h{head_idx}.png'
                filepath = os.path.join(output_path, filename)
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"✓ Saved attention heatmap: {filename}")
        
        # Create attention statistics visualization
        analysis = explorer.analyze_attention_patterns(sample_text)
        
        # Extract entropy data across layers and heads
        layer_indices = []
        head_indices = []
        entropies = []
        max_attentions = []
        
        for layer_data in analysis['layer_analysis']:
            layer_idx = layer_data['layer_index']
            for head_data in layer_data['heads']:
                layer_indices.append(layer_idx)
                head_indices.append(head_data['head_index'])
                entropies.append(head_data['entropy'])
                max_attentions.append(head_data['max_attention'])
        
        # Create scatter plot of entropy vs max attention
        plt.figure(figsize=(12, 8))
        
        # Color by layer
        scatter = plt.scatter(entropies, max_attentions, c=layer_indices, 
                           cmap='viridis', s=60, alpha=0.7)
        plt.colorbar(scatter, label='Layer Index')
        
        plt.xlabel('Attention Entropy')
        plt.ylabel('Maximum Attention')
        plt.title(f'Attention Head Characteristics\nInput: "{sample_text[:50]}..."')
        plt.grid(True, alpha=0.3)
        
        # Add annotations for some extreme points
        for i in range(len(entropies)):
            if entropies[i] < 0.5 or max_attentions[i] > 0.8:
                plt.annotate(f'L{layer_indices[i]}H{head_indices[i]}', 
                           (entropies[i], max_attentions[i]), 
                           xytext=(5, 5), textcoords='offset points', 
                           fontsize=8, alpha=0.8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'attention_head_characteristics.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved attention characteristics plot: attention_head_characteristics.png")
        
    except Exception as e:
        print(f"Error creating attention visualizations: {e}")

def compare_attention_across_texts(explorer, sample_texts):
    """Compare attention patterns across different text types."""
    print("\n" + "="*50)
    print("CROSS-TEXT ATTENTION COMPARISON")
    print("="*50)
    
    text_analyses = []
    
    for i, text in enumerate(sample_texts[:3]):  # Limit to 3 texts for clarity
        print(f"\nAnalyzing text {i+1}: '{text[:40]}...'")
        
        analysis = explorer.analyze_attention_patterns(text)
        text_analyses.append(analysis)
        
        # Extract key metrics
        total_entropy = 0
        total_max_attention = 0
        head_count = 0
        
        for layer_data in analysis['layer_analysis']:
            for head_data in layer_data['heads']:
                total_entropy += head_data['entropy']
                total_max_attention += head_data['max_attention']
                head_count += 1
        
        avg_entropy = total_entropy / head_count if head_count > 0 else 0
        avg_max_attention = total_max_attention / head_count if head_count > 0 else 0
        
        print(f"  • Average entropy: {avg_entropy:.3f}")
        print(f"  • Average max attention: {avg_max_attention:.3f}")
        print(f"  • Sequence length: {analysis['sequence_length']} tokens")
    
    # Compare global attention patterns
    print(f"\nAttention Pattern Comparison:")
    for i, analysis in enumerate(text_analyses):
        print(f"\nText {i+1} Most Attended Tokens:")
        global_patterns = analysis['global_patterns']
        for j, token_info in enumerate(global_patterns['most_attended_tokens'][:2]):
            token = token_info['token']
            attention = token_info['total_attention_received']
            print(f"  {j+1}. '{token}': {attention:.3f}")

def main():
    print("=" * 60)
    print("GPT-2 ATTENTION PATTERNS DEMONSTRATION")
    print("=" * 60)
    
    # Sample texts for analysis
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "In the beginning was the Word, and the Word was with God.",
        "Machine learning and artificial intelligence are transforming technology.",
        "She sells seashells by the seashore while the waves crash.",
        "The function returns a tensor of shape (batch_size, sequence_length)."
    ]
    
    try:
        # Load model and initialize explorer
        print("Loading GPT-2 model and initializing attention explorer...")
        loader = ModelLoader("gpt2")
        model, tokenizer = loader.load_model_and_tokenizer()
        explorer = AttentionExplorer(model, tokenizer)
        viz_utils = VisualizationUtils()
        
        # Comprehensive attention analysis
        print("\n" + "="*60)
        print("STARTING ATTENTION PATTERN ANALYSIS")
        print("="*60)
        
        # Single text analysis
        main_text = sample_texts[0]
        single_analysis = analyze_single_text_attention(explorer, main_text)
        
        # Head specialization analysis
        specialization_analysis = analyze_head_specialization(explorer, sample_texts)
        
        # Special token analysis
        analyze_attention_to_special_tokens(explorer, sample_texts)
        
        # Cross-text comparison
        compare_attention_across_texts(explorer, sample_texts)
        
        # Create visualizations
        create_attention_visualizations(explorer, viz_utils, main_text)
        
        print("\n" + "="*60)
        print("ATTENTION PATTERN ANALYSIS COMPLETE")
        print("="*60)
        print("\nKey Insights:")
        print("• Different attention heads show specialized behavior patterns")
        print("• Some heads focus on specific token types (punctuation, boundaries)")
        print("• Attention entropy varies significantly across heads and layers")
        print("• Early layers often show more focused attention patterns")
        print("• Attention patterns vary with input text characteristics")
        
        print("\nGenerated Files:")
        print("• outputs/attention_heatmap_l*_h*.png - Individual head attention patterns")
        print("• outputs/attention_head_characteristics.png - Head behavior analysis")
        
        print("\nNext steps:")
        print("• Run activation_tracking.py to see information flow")
        print("• Run visualization_demos.py for more advanced plots")
        print("• Explore the Jupyter notebooks for interactive attention analysis")
        
    except Exception as e:
        print(f"Error during attention analysis: {e}")
        print("\nTroubleshooting:")
        print("• Ensure model loaded successfully")
        print("• Check if attention extraction is working properly")
        print("• Verify sufficient memory for attention computation")

if __name__ == "__main__":
    main()