import torch
import numpy as np
from transformers import GPT2Model
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns

class WeightAnalyzer:
    """Utility class for analyzing weight matrices in GPT-2 models."""
    
    def __init__(self, model: GPT2Model):
        """
        Initialize the weight analyzer.
        
        Args:
            model: Loaded GPT-2 model
        """
        self.model = model
        self.config = model.config
        
    def get_all_weight_matrices(self) -> Dict[str, torch.Tensor]:
        """Get all weight matrices from the model."""
        weights = {}
        
        for name, param in self.model.named_parameters():
            if 'weight' in name:
                weights[name] = param.detach().clone()
                
        return weights
    
    def analyze_weight_statistics(self, weight_name: str = None) -> Dict[str, Any]:
        """
        Analyze statistical properties of weight matrices.
        
        Args:
            weight_name: Specific weight to analyze, or None for all weights
            
        Returns:
            Dictionary with statistical analysis
        """
        weights = self.get_all_weight_matrices()
        
        if weight_name and weight_name in weights:
            weights = {weight_name: weights[weight_name]}
        elif weight_name:
            raise ValueError(f"Weight '{weight_name}' not found in model")
        
        analysis = {}
        
        for name, weight in weights.items():
            w = weight.numpy()
            
            analysis[name] = {
                'shape': w.shape,
                'total_params': w.size,
                'mean': float(np.mean(w)),
                'std': float(np.std(w)),
                'min': float(np.min(w)),
                'max': float(np.max(w)),
                'norm': float(np.linalg.norm(w)),
                'frobenius_norm': float(np.linalg.norm(w, 'fro')),
                'rank': np.linalg.matrix_rank(w) if w.ndim == 2 else None,
                'condition_number': float(np.linalg.cond(w)) if w.ndim == 2 and min(w.shape) > 0 else None,
                'sparsity': float(np.sum(np.abs(w) < 1e-6) / w.size)
            }
            
        return analysis
    
    def get_embedding_similarities(self, top_k: int = 10) -> Dict[str, Any]:
        """
        Analyze similarities between token embeddings.
        
        Args:
            top_k: Number of most similar tokens to return for each analysis
            
        Returns:
            Dictionary with embedding similarity analysis
        """
        token_embeddings = self.model.wte.weight.detach()
        
        # Compute cosine similarity matrix
        normalized = torch.nn.functional.normalize(token_embeddings, p=2, dim=1)
        similarity_matrix = torch.mm(normalized, normalized.t())
        
        # Find most similar token pairs
        similarity_np = similarity_matrix.numpy()
        np.fill_diagonal(similarity_np, -1)  # Ignore self-similarity
        
        # Get top similar pairs
        flat_indices = np.argpartition(similarity_np.flatten(), -top_k)[-top_k:]
        top_pairs = np.unravel_index(flat_indices, similarity_np.shape)
        top_similarities = similarity_np[top_pairs]
        
        # Sort by similarity
        sorted_indices = np.argsort(top_similarities)[::-1]
        
        similar_pairs = []
        for idx in sorted_indices:
            token1_id = top_pairs[0][idx]
            token2_id = top_pairs[1][idx]
            similarity = top_similarities[idx]
            
            similar_pairs.append({
                'token1_id': int(token1_id),
                'token2_id': int(token2_id),
                'similarity': float(similarity)
            })
        
        return {
            'embedding_shape': token_embeddings.shape,
            'similarity_matrix_shape': similarity_matrix.shape,
            'mean_similarity': float(torch.mean(similarity_matrix)),
            'std_similarity': float(torch.std(similarity_matrix)),
            'top_similar_pairs': similar_pairs[:top_k]
        }
    
    def analyze_attention_weight_patterns(self, layer_index: int) -> Dict[str, Any]:
        """
        Analyze patterns in attention weight matrices.
        
        Args:
            layer_index: Index of the transformer layer to analyze
            
        Returns:
            Dictionary with attention weight analysis
        """
        if layer_index >= len(self.model.h):
            raise ValueError(f"Layer index {layer_index} out of range")
        
        layer = self.model.h[layer_index]
        
        # Get attention weights
        c_attn_weight = layer.attn.c_attn.weight.detach()
        c_proj_weight = layer.attn.c_proj.weight.detach()
        
        embed_dim = self.config.n_embd
        num_heads = self.config.n_head
        head_dim = embed_dim // num_heads
        
        # Split QKV matrix
        q_weight = c_attn_weight[:embed_dim]
        k_weight = c_attn_weight[embed_dim:2*embed_dim]
        v_weight = c_attn_weight[2*embed_dim:3*embed_dim]
        
        analysis = {
            'layer_index': layer_index,
            'num_heads': num_heads,
            'head_dim': head_dim,
            'combined_qkv_analysis': self._analyze_single_weight(c_attn_weight),
            'query_analysis': self._analyze_single_weight(q_weight),
            'key_analysis': self._analyze_single_weight(k_weight),
            'value_analysis': self._analyze_single_weight(v_weight),
            'output_proj_analysis': self._analyze_single_weight(c_proj_weight),
        }
        
        # Analyze individual attention heads
        head_analyses = []
        for head in range(num_heads):
            start_idx = head * head_dim
            end_idx = (head + 1) * head_dim
            
            q_head = q_weight[start_idx:end_idx]
            k_head = k_weight[start_idx:end_idx]
            v_head = v_weight[start_idx:end_idx]
            
            head_analysis = {
                'head_index': head,
                'query_head_analysis': self._analyze_single_weight(q_head),
                'key_head_analysis': self._analyze_single_weight(k_head),
                'value_head_analysis': self._analyze_single_weight(v_head),
            }
            head_analyses.append(head_analysis)
        
        analysis['per_head_analysis'] = head_analyses
        return analysis
    
    def analyze_mlp_weights(self, layer_index: int) -> Dict[str, Any]:
        """
        Analyze MLP weight matrices in a specific layer.
        
        Args:
            layer_index: Index of the transformer layer to analyze
            
        Returns:
            Dictionary with MLP weight analysis
        """
        if layer_index >= len(self.model.h):
            raise ValueError(f"Layer index {layer_index} out of range")
        
        layer = self.model.h[layer_index]
        
        c_fc_weight = layer.mlp.c_fc.weight.detach()
        c_proj_weight = layer.mlp.c_proj.weight.detach()
        
        return {
            'layer_index': layer_index,
            'expansion_weights': self._analyze_single_weight(c_fc_weight),
            'contraction_weights': self._analyze_single_weight(c_proj_weight),
            'expansion_ratio': c_fc_weight.shape[0] / c_fc_weight.shape[1]
        }
    
    def _analyze_single_weight(self, weight: torch.Tensor) -> Dict[str, Any]:
        """Analyze a single weight matrix."""
        w = weight.numpy()
        
        analysis = {
            'shape': w.shape,
            'mean': float(np.mean(w)),
            'std': float(np.std(w)),
            'min': float(np.min(w)),
            'max': float(np.max(w)),
            'norm': float(np.linalg.norm(w)),
            'frobenius_norm': float(np.linalg.norm(w, 'fro'))
        }
        
        if w.ndim == 2:
            analysis.update({
                'rank': np.linalg.matrix_rank(w),
                'condition_number': float(np.linalg.cond(w)) if min(w.shape) > 0 else None,
                'determinant': float(np.linalg.det(w)) if w.shape[0] == w.shape[1] else None
            })
            
        return analysis
    
    def get_layer_weight_comparison(self) -> Dict[str, List[float]]:
        """Compare weight statistics across all layers."""
        comparison = {
            'layer_indices': [],
            'attention_norms': [],
            'mlp_fc_norms': [],
            'mlp_proj_norms': [],
            'layer_norm1_norms': [],
            'layer_norm2_norms': []
        }
        
        for i, layer in enumerate(self.model.h):
            comparison['layer_indices'].append(i)
            comparison['attention_norms'].append(
                float(torch.norm(layer.attn.c_attn.weight))
            )
            comparison['mlp_fc_norms'].append(
                float(torch.norm(layer.mlp.c_fc.weight))
            )
            comparison['mlp_proj_norms'].append(
                float(torch.norm(layer.mlp.c_proj.weight))
            )
            comparison['layer_norm1_norms'].append(
                float(torch.norm(layer.ln_1.weight))
            )
            comparison['layer_norm2_norms'].append(
                float(torch.norm(layer.ln_2.weight))
            )
            
        return comparison
    
    def find_outlier_neurons(self, layer_index: int, threshold: float = 3.0) -> Dict[str, List[int]]:
        """
        Find neurons with unusually large or small weights.
        
        Args:
            layer_index: Layer to analyze
            threshold: Number of standard deviations for outlier detection
            
        Returns:
            Dictionary with outlier neuron indices
        """
        if layer_index >= len(self.model.h):
            raise ValueError(f"Layer index {layer_index} out of range")
        
        layer = self.model.h[layer_index]
        
        # Analyze MLP weights
        c_fc_weight = layer.mlp.c_fc.weight.detach().numpy()
        c_proj_weight = layer.mlp.c_proj.weight.detach().numpy()
        
        # Find neurons with outlier norms
        fc_norms = np.linalg.norm(c_fc_weight, axis=1)
        proj_norms = np.linalg.norm(c_proj_weight, axis=0)
        
        fc_mean, fc_std = np.mean(fc_norms), np.std(fc_norms)
        proj_mean, proj_std = np.mean(proj_norms), np.std(proj_norms)
        
        fc_outliers = np.where(np.abs(fc_norms - fc_mean) > threshold * fc_std)[0]
        proj_outliers = np.where(np.abs(proj_norms - proj_mean) > threshold * proj_std)[0]
        
        return {
            'layer_index': layer_index,
            'fc_outlier_neurons': fc_outliers.tolist(),
            'proj_outlier_neurons': proj_outliers.tolist(),
            'fc_stats': {'mean': float(fc_mean), 'std': float(fc_std)},
            'proj_stats': {'mean': float(proj_mean), 'std': float(proj_std)},
            'threshold': threshold
        }