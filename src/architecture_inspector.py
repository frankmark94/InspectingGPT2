import torch
from transformers import GPT2Model
from typing import Dict, List, Tuple, Any
import numpy as np

class ArchitectureInspector:
    """Utility class for inspecting GPT-2 model architecture and structure."""
    
    def __init__(self, model: GPT2Model):
        """
        Initialize the architecture inspector.
        
        Args:
            model: Loaded GPT-2 model
        """
        self.model = model
        self.config = model.config
        
    def get_model_summary(self) -> Dict[str, Any]:
        """Get comprehensive model architecture summary."""
        config = self.config
        
        summary = {
            'basic_info': {
                'model_type': config.model_type,
                'vocab_size': config.vocab_size,
                'context_length': config.n_positions,
                'embedding_dim': config.n_embd,
                'num_layers': config.n_layer,
                'num_attention_heads': config.n_head,
                'head_dim': config.n_embd // config.n_head,
                'intermediate_size': config.n_inner or 4 * config.n_embd,
            },
            'parameter_count': self._count_parameters(),
            'layer_structure': self._analyze_layer_structure(),
            'embedding_info': self._analyze_embeddings(),
            'attention_info': self._analyze_attention_structure()
        }
        
        return summary
    
    def _count_parameters(self) -> Dict[str, int]:
        """Count parameters in different components."""
        param_counts = {
            'total': 0,
            'trainable': 0,
            'embedding': 0,
            'transformer_blocks': 0,
            'layer_norm': 0,
            'attention': 0,
            'feed_forward': 0
        }
        
        for name, param in self.model.named_parameters():
            param_count = param.numel()
            param_counts['total'] += param_count
            
            if param.requires_grad:
                param_counts['trainable'] += param_count
            
            # Categorize parameters
            if 'wte' in name or 'wpe' in name:
                param_counts['embedding'] += param_count
            elif 'ln' in name:
                param_counts['layer_norm'] += param_count
            elif 'attn' in name:
                param_counts['attention'] += param_count
            elif 'mlp' in name:
                param_counts['feed_forward'] += param_count
            elif 'h.' in name:  # transformer blocks
                param_counts['transformer_blocks'] += param_count
                
        return param_counts
    
    def _analyze_layer_structure(self) -> List[Dict[str, Any]]:
        """Analyze the structure of each transformer layer."""
        layer_info = []
        
        for i, layer in enumerate(self.model.h):
            layer_params = {
                'layer_index': i,
                'attention': {
                    'type': type(layer.attn).__name__,
                    'c_attn_shape': layer.attn.c_attn.weight.shape,
                    'c_proj_shape': layer.attn.c_proj.weight.shape,
                },
                'mlp': {
                    'c_fc_shape': layer.mlp.c_fc.weight.shape,
                    'c_proj_shape': layer.mlp.c_proj.weight.shape,
                    'activation': getattr(layer.mlp, 'act', 'gelu')
                },
                'layer_norms': {
                    'ln_1_shape': layer.ln_1.weight.shape,
                    'ln_2_shape': layer.ln_2.weight.shape,
                }
            }
            layer_info.append(layer_params)
            
        return layer_info
    
    def _analyze_embeddings(self) -> Dict[str, Any]:
        """Analyze embedding layers."""
        return {
            'token_embedding': {
                'shape': self.model.wte.weight.shape,
                'vocab_size': self.model.wte.weight.shape[0],
                'embedding_dim': self.model.wte.weight.shape[1]
            },
            'position_embedding': {
                'shape': self.model.wpe.weight.shape,
                'max_positions': self.model.wpe.weight.shape[0],
                'embedding_dim': self.model.wpe.weight.shape[1]
            }
        }
    
    def _analyze_attention_structure(self) -> Dict[str, Any]:
        """Analyze attention mechanism structure."""
        return {
            'num_heads': self.config.n_head,
            'head_dim': self.config.n_embd // self.config.n_head,
            'total_attention_dim': self.config.n_embd,
            'attention_dropout': getattr(self.config, 'attn_pdrop', 0.1),
            'residual_dropout': getattr(self.config, 'resid_pdrop', 0.1)
        }
    
    def get_layer_details(self, layer_index: int) -> Dict[str, Any]:
        """Get detailed information about a specific layer."""
        if layer_index >= len(self.model.h):
            raise ValueError(f"Layer index {layer_index} out of range. Model has {len(self.model.h)} layers.")
        
        layer = self.model.h[layer_index]
        
        return {
            'layer_index': layer_index,
            'attention_weights': {
                'c_attn': {
                    'shape': layer.attn.c_attn.weight.shape,
                    'bias_shape': layer.attn.c_attn.bias.shape if hasattr(layer.attn.c_attn, 'bias') else None,
                    'description': 'Combined Query, Key, Value projection'
                },
                'c_proj': {
                    'shape': layer.attn.c_proj.weight.shape,
                    'bias_shape': layer.attn.c_proj.bias.shape if hasattr(layer.attn.c_proj, 'bias') else None,
                    'description': 'Output projection'
                }
            },
            'mlp_weights': {
                'c_fc': {
                    'shape': layer.mlp.c_fc.weight.shape,
                    'bias_shape': layer.mlp.c_fc.bias.shape if hasattr(layer.mlp.c_fc, 'bias') else None,
                    'description': 'First fully connected layer (expand)'
                },
                'c_proj': {
                    'shape': layer.mlp.c_proj.weight.shape,
                    'bias_shape': layer.mlp.c_proj.bias.shape if hasattr(layer.mlp.c_proj, 'bias') else None,
                    'description': 'Second fully connected layer (contract)'
                }
            },
            'layer_norms': {
                'ln_1': {
                    'weight_shape': layer.ln_1.weight.shape,
                    'bias_shape': layer.ln_1.bias.shape if hasattr(layer.ln_1, 'bias') else None,
                    'description': 'Pre-attention layer norm'
                },
                'ln_2': {
                    'weight_shape': layer.ln_2.weight.shape,
                    'bias_shape': layer.ln_2.bias.shape if hasattr(layer.ln_2, 'bias') else None,
                    'description': 'Pre-MLP layer norm'
                }
            }
        }
    
    def get_attention_head_info(self, layer_index: int) -> Dict[str, Any]:
        """Get information about attention heads in a specific layer."""
        if layer_index >= len(self.model.h):
            raise ValueError(f"Layer index {layer_index} out of range.")
        
        layer = self.model.h[layer_index]
        c_attn_weight = layer.attn.c_attn.weight
        
        embed_dim = self.config.n_embd
        num_heads = self.config.n_head
        head_dim = embed_dim // num_heads
        
        # Split the combined QKV matrix into individual components
        query_weight = c_attn_weight[:embed_dim]
        key_weight = c_attn_weight[embed_dim:2*embed_dim]
        value_weight = c_attn_weight[2*embed_dim:3*embed_dim]
        
        return {
            'layer_index': layer_index,
            'num_heads': num_heads,
            'head_dim': head_dim,
            'combined_qkv_shape': c_attn_weight.shape,
            'individual_matrices': {
                'query_shape': query_weight.shape,
                'key_shape': key_weight.shape,
                'value_shape': value_weight.shape
            },
            'per_head_shapes': {
                'query_per_head': (head_dim, embed_dim),
                'key_per_head': (head_dim, embed_dim),
                'value_per_head': (head_dim, embed_dim)
            }
        }
    
    def print_architecture_summary(self):
        """Print a formatted summary of the model architecture."""
        summary = self.get_model_summary()
        
        print("="*60)
        print("GPT-2 MODEL ARCHITECTURE SUMMARY")
        print("="*60)
        
        print("\nBASIC INFORMATION:")
        for key, value in summary['basic_info'].items():
            print(f"  {key.replace('_', ' ').title()}: {value}")
        
        print(f"\nPARAMETER COUNT:")
        for key, value in summary['parameter_count'].items():
            print(f"  {key.replace('_', ' ').title()}: {value:,}")
        
        print(f"\nEMBEDDING LAYERS:")
        for emb_type, info in summary['embedding_info'].items():
            print(f"  {emb_type.replace('_', ' ').title()}: {info['shape']}")
        
        print(f"\nATTENTION STRUCTURE:")
        for key, value in summary['attention_info'].items():
            print(f"  {key.replace('_', ' ').title()}: {value}")
        
        print(f"\nLAYER STRUCTURE: {len(summary['layer_structure'])} transformer blocks")
        print("="*60)