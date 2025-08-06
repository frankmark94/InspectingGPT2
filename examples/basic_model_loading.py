#!/usr/bin/env python3
"""
Basic Model Loading Example

This script demonstrates how to load GPT-2 models and get basic information about them.
It's the simplest starting point for exploring the model inspector functionality.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from model_loader import ModelLoader
from architecture_inspector import ArchitectureInspector

def main():
    print("=" * 60)
    print("GPT-2 MODEL LOADING DEMONSTRATION")
    print("=" * 60)
    
    # Initialize model loader
    print("\n1. Loading GPT-2 small model...")
    loader = ModelLoader("gpt2")
    
    try:
        model, tokenizer = loader.load_model_and_tokenizer()
        print("✓ Model loaded successfully!")
        print(f"Model type: {type(model).__name__}")
        print(f"Tokenizer type: {type(tokenizer).__name__}")
        
        # Get basic model information
        print("\n2. Basic Model Information:")
        model_info = loader.get_model_info()
        for key, value in model_info.items():
            if isinstance(value, int):
                print(f"   {key}: {value:,}")
            else:
                print(f"   {key}: {value}")
        
        # Test tokenization
        print("\n3. Testing Tokenization:")
        sample_text = "The quick brown fox jumps over the lazy dog."
        print(f"Input text: '{sample_text}'")
        
        tokenized = loader.tokenize_text(sample_text)
        print(f"Tokens: {tokenized['tokens']}")
        print(f"Number of tokens: {len(tokenized['tokens'])}")
        print(f"Input IDs: {tokenized['input_ids'][0].tolist()}")
        
        # Get model outputs
        print("\n4. Testing Model Forward Pass:")
        outputs = loader.get_model_outputs(
            tokenized['input_ids'], 
            tokenized['attention_mask']
        )
        print(f"Last hidden state shape: {outputs['last_hidden_state'].shape}")
        print(f"Number of hidden layers: {len(outputs['hidden_states'])}")
        print(f"Number of attention layers: {len(outputs['attentions'])}")
        
        # Initialize architecture inspector for basic analysis
        print("\n5. Basic Architecture Analysis:")
        inspector = ArchitectureInspector(model)
        inspector.print_architecture_summary()
        
        print("\n6. Memory Usage Information:")
        if torch.cuda.is_available():
            print(f"CUDA available: Yes")
            print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"GPU memory cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
        else:
            print("CUDA available: No (using CPU)")
        
        print("\n✓ Basic model loading demonstration completed successfully!")
        print("\nNext steps:")
        print("- Run architecture_analysis.py for detailed architecture inspection")
        print("- Run weight_exploration.py for weight matrix analysis")
        print("- Explore the Jupyter notebooks for interactive analysis")
        
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("\nTroubleshooting tips:")
        print("- Ensure you have internet connection for model download")
        print("- Check if you have enough memory (model requires ~500MB)")
        print("- Try running: pip install -r requirements.txt")
        
if __name__ == "__main__":
    main()