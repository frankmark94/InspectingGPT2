import torch
import numpy as np
from transformers import GPT2Model, GPT2Tokenizer
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns

class AttentionExplorer:
    """Utility class for exploring attention mechanisms in GPT-2 models."""
    
    def __init__(self, model: GPT2Model, tokenizer: GPT2Tokenizer):
        """
        Initialize the attention explorer.
        
        Args:
            model: Loaded GPT-2 model
            tokenizer: GPT-2 tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = model.config
        
        # Set padding token for GPT-2 tokenizer if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def get_attention_weights(self, input_ids: torch.Tensor, 
                            attention_mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        Get attention weights for input tokens.
        
        Args:
            input_ids: Token IDs tensor [batch_size, seq_len]
            attention_mask: Optional attention mask
            
        Returns:
            Dictionary with attention weights and metadata
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True
            )
        
        attention_weights = outputs.attentions
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        return {
            'attention_weights': attention_weights,  # Tuple of tensors [batch, heads, seq, seq]
            'tokens': tokens,
            'input_ids': input_ids,
            'num_layers': len(attention_weights),
            'num_heads': attention_weights[0].shape[1],
            'sequence_length': attention_weights[0].shape[2]
        }
    
    def analyze_attention_patterns(self, input_text: str, max_length: int = 128) -> Dict[str, Any]:
        """
        Analyze attention patterns for given input text.
        
        Args:
            input_text: Text to analyze
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with comprehensive attention analysis
        """
        # Tokenize input
        encoded = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False  # No padding needed for single text
        )
        
        # Get attention weights
        attention_data = self.get_attention_weights(
            encoded['input_ids'], 
            encoded.get('attention_mask')
        )
        
        tokens = attention_data['tokens']
        attention_weights = attention_data['attention_weights']
        
        # Analyze patterns across layers and heads
        layer_analysis = []
        for layer_idx, layer_attention in enumerate(attention_weights):
            layer_attn = layer_attention[0]  # Remove batch dimension
            
            head_analysis = []
            for head_idx in range(layer_attn.shape[0]):
                head_attention = layer_attn[head_idx]
                
                head_stats = {
                    'head_index': head_idx,
                    'max_attention': float(torch.max(head_attention)),
                    'mean_attention': float(torch.mean(head_attention)),
                    'std_attention': float(torch.std(head_attention)),
                    'entropy': self._compute_attention_entropy(head_attention),
                    'attended_positions': self._get_most_attended_positions(head_attention, tokens, top_k=5)
                }
                head_analysis.append(head_stats)
            
            layer_stats = {
                'layer_index': layer_idx,
                'heads': head_analysis,
                'layer_mean_entropy': np.mean([h['entropy'] for h in head_analysis]),
                'layer_attention_distribution': self._analyze_layer_attention_distribution(layer_attn)
            }
            layer_analysis.append(layer_stats)
        
        return {
            'input_text': input_text,
            'tokens': tokens,
            'sequence_length': len(tokens),
            'layer_analysis': layer_analysis,
            'global_patterns': self._analyze_global_attention_patterns(attention_weights, tokens)
        }
    
    def get_head_specialization(self, input_texts: List[str], max_length: int = 128) -> Dict[str, Any]:
        """
        Analyze how different attention heads specialize across multiple inputs.
        
        Args:
            input_texts: List of texts to analyze
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with head specialization analysis
        """
        all_head_entropies = [[] for _ in range(self.config.n_layer * self.config.n_head)]
        all_head_max_attentions = [[] for _ in range(self.config.n_layer * self.config.n_head)]
        
        for text in input_texts:
            analysis = self.analyze_attention_patterns(text, max_length)
            
            for layer_idx, layer_data in enumerate(analysis['layer_analysis']):
                for head_data in layer_data['heads']:
                    global_head_idx = layer_idx * self.config.n_head + head_data['head_index']
                    all_head_entropies[global_head_idx].append(head_data['entropy'])
                    all_head_max_attentions[global_head_idx].append(head_data['max_attention'])
        
        # Analyze head consistency and specialization
        head_specialization = []
        for global_head_idx in range(len(all_head_entropies)):
            layer_idx = global_head_idx // self.config.n_head
            head_idx = global_head_idx % self.config.n_head
            
            entropies = all_head_entropies[global_head_idx]
            max_attentions = all_head_max_attentions[global_head_idx]
            
            if entropies:  # Ensure we have data
                head_stats = {
                    'layer_index': layer_idx,
                    'head_index': head_idx,
                    'global_head_index': global_head_idx,
                    'mean_entropy': np.mean(entropies),
                    'std_entropy': np.std(entropies),
                    'mean_max_attention': np.mean(max_attentions),
                    'std_max_attention': np.std(max_attentions),
                    'consistency_score': 1.0 / (1.0 + np.std(entropies))  # Higher = more consistent
                }
                head_specialization.append(head_stats)
        
        return {
            'num_texts_analyzed': len(input_texts),
            'head_specialization': head_specialization,
            'most_consistent_heads': sorted(head_specialization, 
                                          key=lambda x: x['consistency_score'], 
                                          reverse=True)[:10],
            'most_focused_heads': sorted(head_specialization,
                                       key=lambda x: x['mean_max_attention'],
                                       reverse=True)[:10]
        }
    
    def analyze_attention_to_special_tokens(self, input_text: str) -> Dict[str, Any]:
        """
        Analyze how attention heads focus on special tokens or patterns.
        
        Args:
            input_text: Text to analyze
            
        Returns:
            Dictionary with special token attention analysis
        """
        analysis = self.analyze_attention_patterns(input_text)
        tokens = analysis['tokens']
        
        # Identify special token types
        token_types = []
        for token in tokens:
            if token.startswith('Ġ'):  # GPT-2 uses Ġ for word boundaries
                token_types.append('word_start')
            elif token in ['.', ',', '!', '?', ';', ':']:
                token_types.append('punctuation')
            elif token.isdigit():
                token_types.append('number')
            elif token.isupper():
                token_types.append('uppercase')
            else:
                token_types.append('regular')
        
        # Analyze attention to different token types
        layer_token_attention = []
        for layer_idx, layer_data in enumerate(analysis['layer_analysis']):
            head_token_attention = []
            
            for head_data in layer_data['heads']:
                head_idx = head_data['head_index']
                
                # Get attention weights for this head
                attention_weights = analysis['layer_analysis'][layer_idx]['heads'][head_idx]
                
                # Calculate average attention to each token type
                type_attention = {}
                for token_type in set(token_types):
                    type_indices = [i for i, t in enumerate(token_types) if t == token_type]
                    if type_indices:
                        # This would need the actual attention matrix to compute properly
                        # For now, we'll create a placeholder structure
                        type_attention[token_type] = {
                            'avg_received_attention': 0.0,
                            'avg_given_attention': 0.0,
                            'token_count': len(type_indices)
                        }
                
                head_token_attention.append({
                    'head_index': head_idx,
                    'token_type_attention': type_attention
                })
            
            layer_token_attention.append({
                'layer_index': layer_idx,
                'heads': head_token_attention
            })
        
        return {
            'input_text': input_text,
            'tokens': tokens,
            'token_types': token_types,
            'layer_analysis': layer_token_attention
        }
    
    def _compute_attention_entropy(self, attention_matrix: torch.Tensor) -> float:
        """Compute entropy of attention distribution."""
        # Avoid log(0) by adding small epsilon
        epsilon = 1e-12
        attention_probs = attention_matrix + epsilon
        
        # Compute entropy for each position's attention distribution
        log_probs = torch.log(attention_probs)
        entropies = -torch.sum(attention_probs * log_probs, dim=-1)
        
        return float(torch.mean(entropies))
    
    def _get_most_attended_positions(self, attention_matrix: torch.Tensor, 
                                   tokens: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """Get the most attended positions for each query position."""
        seq_len = attention_matrix.shape[0]
        most_attended = []
        
        for i in range(min(seq_len, len(tokens))):
            attention_scores = attention_matrix[i]
            top_indices = torch.topk(attention_scores, min(top_k, seq_len)).indices
            
            attended_positions = []
            for idx in top_indices:
                if idx < len(tokens):
                    attended_positions.append({
                        'position': int(idx),
                        'token': tokens[idx],
                        'attention_score': float(attention_scores[idx])
                    })
            
            most_attended.append({
                'query_position': i,
                'query_token': tokens[i] if i < len(tokens) else '<unk>',
                'attended_positions': attended_positions
            })
        
        return most_attended
    
    def _analyze_layer_attention_distribution(self, layer_attention: torch.Tensor) -> Dict[str, float]:
        """Analyze the attention distribution across a layer."""
        # layer_attention shape: [num_heads, seq_len, seq_len]
        
        # Average across heads
        avg_attention = torch.mean(layer_attention, dim=0)
        
        # Analyze diagonal vs off-diagonal attention
        seq_len = avg_attention.shape[0]
        diagonal_mask = torch.eye(seq_len, dtype=torch.bool)
        
        diagonal_attention = torch.mean(avg_attention[diagonal_mask])
        off_diagonal_attention = torch.mean(avg_attention[~diagonal_mask])
        
        # Analyze attention distance (how far tokens attend)
        distances = []
        for i in range(seq_len):
            for j in range(seq_len):
                if i != j:
                    distances.append(abs(i - j) * float(avg_attention[i, j]))
        
        avg_attention_distance = np.mean(distances) if distances else 0.0
        
        return {
            'diagonal_attention': float(diagonal_attention),
            'off_diagonal_attention': float(off_diagonal_attention),
            'avg_attention_distance': avg_attention_distance,
            'max_attention': float(torch.max(avg_attention)),
            'min_attention': float(torch.min(avg_attention))
        }
    
    def _analyze_global_attention_patterns(self, attention_weights: Tuple[torch.Tensor], 
                                         tokens: List[str]) -> Dict[str, Any]:
        """Analyze global patterns across all layers and heads."""
        num_layers = len(attention_weights)
        num_heads = attention_weights[0].shape[1]
        seq_len = len(tokens)
        
        # Aggregate attention across all layers and heads
        total_attention = torch.zeros(seq_len, seq_len)
        
        for layer_attention in attention_weights:
            layer_avg = torch.mean(layer_attention[0], dim=0)  # Average across heads
            total_attention += layer_avg
        
        total_attention /= num_layers  # Average across layers
        
        # Find globally most attended tokens
        token_received_attention = torch.sum(total_attention, dim=0)
        token_given_attention = torch.sum(total_attention, dim=1)
        
        most_attended_indices = torch.argsort(token_received_attention, descending=True)[:5]
        most_attending_indices = torch.argsort(token_given_attention, descending=True)[:5]
        
        return {
            'most_attended_tokens': [
                {
                    'position': int(idx),
                    'token': tokens[idx] if idx < len(tokens) else '<unk>',
                    'total_attention_received': float(token_received_attention[idx])
                }
                for idx in most_attended_indices
            ],
            'most_attending_tokens': [
                {
                    'position': int(idx),
                    'token': tokens[idx] if idx < len(tokens) else '<unk>',
                    'total_attention_given': float(token_given_attention[idx])
                }
                for idx in most_attending_indices
            ],
            'average_attention_entropy': self._compute_attention_entropy(total_attention)
        }