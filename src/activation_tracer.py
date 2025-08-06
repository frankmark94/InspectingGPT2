import torch
import torch.nn.functional as F
import numpy as np
from transformers import GPT2Model, GPT2Tokenizer
from typing import Dict, List, Tuple, Any, Optional, Callable, Union
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import pandas as pd

class ActivationTracer:
    """Utility class for tracing and analyzing activations through GPT-2 layers."""
    
    def __init__(self, model: GPT2Model, tokenizer: GPT2Tokenizer):
        """
        Initialize the activation tracer.
        
        Args:
            model: Loaded GPT-2 model
            tokenizer: GPT-2 tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = model.config
        self.hooks = []
        self.activations = {}
        self.gradients = {}
        self.cached_results = {}
        self.device = next(model.parameters()).device
        
        # Set padding token for GPT-2 tokenizer if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def trace_activations(self, input_ids: torch.Tensor, 
                         attention_mask: Optional[torch.Tensor] = None,
                         layers_to_trace: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Trace activations through the model.
        
        Args:
            input_ids: Token IDs tensor
            attention_mask: Optional attention mask
            layers_to_trace: List of layer types to trace ('embedding', 'attention', 'mlp', 'layer_norm')
            
        Returns:
            Dictionary with traced activations
        """
        if layers_to_trace is None:
            layers_to_trace = ['embedding', 'attention', 'mlp', 'layer_norm']
        
        self.activations = {}
        self._register_hooks(layers_to_trace)
        
        try:
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_attentions=True
                )
            
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
            
            result = {
                'tokens': tokens,
                'input_ids': input_ids,
                'final_hidden_states': outputs.last_hidden_state,
                'all_hidden_states': outputs.hidden_states,
                'attention_weights': outputs.attentions,
                'traced_activations': self.activations.copy()
            }
            
        finally:
            self._remove_hooks()
            
        return result
    
    def trace_gradients(self, input_ids: torch.Tensor, 
                       attention_mask: Optional[torch.Tensor] = None,
                       target_token_idx: int = -1) -> Dict[str, Any]:
        """
        Trace gradients through the model for interpretability.
        
        Args:
            input_ids: Token IDs tensor
            attention_mask: Optional attention mask
            target_token_idx: Token position to compute gradients for (-1 for last token)
            
        Returns:
            Dictionary with gradient information
        """
        self.model.train()  # Enable gradient computation
        self.gradients = {}
        
        # Register gradient hooks
        self._register_gradient_hooks()
        
        try:
            input_ids.requires_grad_(False)
            embeddings = self.model.wte(input_ids) + self.model.wpe(torch.arange(input_ids.size(1), device=input_ids.device))
            embeddings.requires_grad_(True)
            
            # Forward pass with custom embeddings
            outputs = self.model.transformer(
                inputs_embeds=embeddings,
                attention_mask=attention_mask
            )
            
            # Get logits
            logits = self.model.lm_head(outputs.last_hidden_state)
            
            # Compute gradient for target token
            seq_len = logits.size(1)
            if target_token_idx < 0:
                target_token_idx = seq_len + target_token_idx
                
            target_logits = logits[0, target_token_idx]
            
            # Backward pass on max logit value
            target_value = torch.max(target_logits)
            target_value.backward(retain_graph=True)
            
            # Store embedding gradients
            self.gradients['embedding_gradients'] = embeddings.grad.detach().clone()
            
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
            
            result = {
                'tokens': tokens,
                'target_token_idx': target_token_idx,
                'target_token': tokens[target_token_idx] if target_token_idx < len(tokens) else None,
                'gradients': self.gradients.copy(),
                'gradient_norms': self._compute_gradient_norms(),
                'attribution_scores': self._compute_attribution_scores()
            }
            
        finally:
            self._remove_gradient_hooks()
            self.model.eval()
            
        return result
    
    def analyze_activation_flow(self, input_text: str, max_length: int = 128) -> Dict[str, Any]:
        """
        Analyze how activations flow through the network for given input.
        
        Args:
            input_text: Text to analyze
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with activation flow analysis
        """
        # Tokenize input
        encoded = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False  # No padding needed for single text
        )
        
        # Trace activations
        trace_result = self.trace_activations(
            encoded['input_ids'], 
            encoded.get('attention_mask')
        )
        
        # Analyze activation statistics per layer
        layer_stats = []
        hidden_states = trace_result['all_hidden_states']
        
        for layer_idx, hidden_state in enumerate(hidden_states):
            h = hidden_state[0]  # Remove batch dimension [seq_len, hidden_dim]
            
            stats = {
                'layer_index': layer_idx,
                'layer_type': 'embedding' if layer_idx == 0 else 'transformer',
                'activation_stats': self._compute_activation_stats(h),
                'token_representations': self._analyze_token_representations(h, trace_result['tokens']),
                'activation_magnitudes': self._compute_activation_magnitudes(h)
            }
            layer_stats.append(stats)
        
        return {
            'input_text': input_text,
            'tokens': trace_result['tokens'],
            'layer_statistics': layer_stats,
            'activation_flow_patterns': self._analyze_flow_patterns(hidden_states),
            'information_flow': self._analyze_information_flow(hidden_states, trace_result['tokens'])
        }
    
    def probe_neuron_activations(self, input_texts: List[str], 
                               layer_index: int, neuron_indices: Union[int, List[int]] = None,
                               neuron_type: str = 'hidden') -> Dict[str, Any]:
        """
        Probe specific neurons' activations across multiple inputs.
        
        Args:
            input_texts: List of input texts
            layer_index: Index of the layer to probe
            neuron_indices: Neuron index or list of indices to probe (None for all)
            neuron_type: Type of neurons ('hidden', 'mlp_intermediate', 'attention_head')
            
        Returns:
            Dictionary with neuron activation analysis
        """
        if layer_index > self.config.n_layer:
            raise ValueError(f"Layer index {layer_index} out of range")
        
        if isinstance(neuron_indices, int):
            neuron_indices = [neuron_indices]
        
        neuron_activations = []
        
        for text in input_texts:
            # Get raw activations for this text
            encoded = self.tokenizer(
                text, return_tensors="pt", truncation=True, 
                max_length=128, padding=False
            )
            
            # Trace with specific layer focus
            trace_result = self.trace_activations(
                encoded['input_ids'], 
                encoded.get('attention_mask'),
                layers_to_trace=['attention', 'mlp']
            )
            
            tokens = trace_result['tokens']
            
            # Extract specific neuron activations
            if neuron_type == 'hidden':
                if layer_index < len(trace_result['all_hidden_states']):
                    hidden_states = trace_result['all_hidden_states'][layer_index][0]  # Remove batch dim
                    
                    if neuron_indices is None:
                        neuron_indices = list(range(hidden_states.shape[-1]))
                    
                    per_token_activations = []
                    for token_idx, token in enumerate(tokens):
                        if token_idx < hidden_states.shape[0]:
                            token_activations = {}
                            for neuron_idx in neuron_indices:
                                if neuron_idx < hidden_states.shape[-1]:
                                    token_activations[neuron_idx] = float(hidden_states[token_idx, neuron_idx])
                            per_token_activations.append({
                                'token': token,
                                'position': token_idx,
                                'activations': token_activations
                            })
                    
                    neuron_activations.append({
                        'text': text,
                        'tokens': tokens,
                        'per_token_activations': per_token_activations,
                        'summary_stats': self._compute_neuron_summary_stats(per_token_activations, neuron_indices)
                    })
            
            elif neuron_type == 'mlp_intermediate':
                # Probe MLP intermediate activations
                mlp_key = f'mlp_layer_{layer_index}'
                if mlp_key in trace_result['traced_activations']:
                    mlp_output = trace_result['traced_activations'][mlp_key]
                    # This would need more sophisticated MLP probing
                    pass
        
        return {
            'layer_index': layer_index,
            'neuron_indices': neuron_indices,
            'neuron_type': neuron_type,
            'num_texts': len(input_texts),
            'activations_per_text': neuron_activations,
            'cross_text_analysis': self._analyze_cross_text_patterns(neuron_activations),
            'top_activating_contexts': self._find_top_activating_contexts(neuron_activations)
        }
    
    def find_highly_activated_neurons(self, input_text: str, 
                                    layer_index: int, 
                                    top_k: int = 10) -> Dict[str, Any]:
        """
        Find neurons with highest activations for given input.
        
        Args:
            input_text: Input text
            layer_index: Layer to analyze
            top_k: Number of top neurons to return
            
        Returns:
            Dictionary with top activated neurons
        """
        analysis = self.analyze_activation_flow(input_text)
        
        if layer_index >= len(analysis['layer_statistics']):
            raise ValueError(f"Layer index {layer_index} out of range")
        
        # This is a simplified version - in practice you'd need the actual hidden states
        layer_stats = analysis['layer_statistics'][layer_index]
        
        return {
            'input_text': input_text,
            'layer_index': layer_index,
            'top_neurons': [],  # Would contain neuron indices and activation values
            'activation_distribution': layer_stats['activation_stats']
        }
    
    def compare_activation_patterns(self, input_texts: List[str]) -> Dict[str, Any]:
        """
        Compare activation patterns across different inputs.
        
        Args:
            input_texts: List of texts to compare
            
        Returns:
            Dictionary with comparison analysis
        """
        analyses = []
        for text in input_texts:
            analysis = self.analyze_activation_flow(text)
            analyses.append(analysis)
        
        # Compare layer-wise statistics
        layer_comparisons = []
        max_layers = min(len(analysis['layer_statistics']) for analysis in analyses)
        
        for layer_idx in range(max_layers):
            layer_stats_across_inputs = []
            for analysis in analyses:
                layer_stats_across_inputs.append(analysis['layer_statistics'][layer_idx])
            
            layer_comparison = {
                'layer_index': layer_idx,
                'mean_activation_variance': self._compute_activation_variance(layer_stats_across_inputs),
                'activation_similarity': self._compute_activation_similarity(layer_stats_across_inputs)
            }
            layer_comparisons.append(layer_comparison)
        
        return {
            'input_texts': input_texts,
            'num_comparisons': len(input_texts),
            'layer_comparisons': layer_comparisons,
            'global_patterns': self._identify_global_activation_patterns(analyses)
        }
    
    def _register_hooks(self, layers_to_trace: List[str]):
        """Register forward hooks for activation tracing."""
        def make_hook(name):
            def hook(module, input, output):
                self.activations[name] = output.detach().clone() if torch.is_tensor(output) else output
            return hook
        
        # Register hooks based on requested layers
        if 'embedding' in layers_to_trace:
            self.hooks.append(self.model.wte.register_forward_hook(make_hook('token_embedding')))
            self.hooks.append(self.model.wpe.register_forward_hook(make_hook('position_embedding')))
        
        if any(layer_type in layers_to_trace for layer_type in ['attention', 'mlp', 'layer_norm']):
            for i, layer in enumerate(self.model.h):
                if 'attention' in layers_to_trace:
                    self.hooks.append(layer.attn.register_forward_hook(make_hook(f'attention_layer_{i}')))
                if 'mlp' in layers_to_trace:
                    self.hooks.append(layer.mlp.register_forward_hook(make_hook(f'mlp_layer_{i}')))
                if 'layer_norm' in layers_to_trace:
                    self.hooks.append(layer.ln_1.register_forward_hook(make_hook(f'layer_norm1_{i}')))
                    self.hooks.append(layer.ln_2.register_forward_hook(make_hook(f'layer_norm2_{i}')))
    
    def _remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def _compute_activation_stats(self, hidden_states: torch.Tensor) -> Dict[str, float]:
        """Compute statistics for hidden states."""
        h = hidden_states.numpy()
        
        return {
            'mean': float(np.mean(h)),
            'std': float(np.std(h)),
            'min': float(np.min(h)),
            'max': float(np.max(h)),
            'norm': float(np.linalg.norm(h)),
            'sparsity': float(np.sum(np.abs(h) < 1e-6) / h.size),
            'positive_ratio': float(np.sum(h > 0) / h.size)
        }
    
    def _analyze_token_representations(self, hidden_states: torch.Tensor, 
                                     tokens: List[str]) -> List[Dict[str, Any]]:
        """Analyze representations for each token."""
        h = hidden_states.numpy()  # [seq_len, hidden_dim]
        
        token_analyses = []
        for i, token in enumerate(tokens):
            if i < h.shape[0]:
                token_repr = h[i]
                
                analysis = {
                    'token': token,
                    'position': i,
                    'representation_stats': {
                        'norm': float(np.linalg.norm(token_repr)),
                        'mean': float(np.mean(token_repr)),
                        'std': float(np.std(token_repr)),
                        'max_activation': float(np.max(token_repr)),
                        'min_activation': float(np.min(token_repr))
                    }
                }
                token_analyses.append(analysis)
        
        return token_analyses
    
    def _compute_activation_magnitudes(self, hidden_states: torch.Tensor) -> Dict[str, Any]:
        """Compute activation magnitude statistics."""
        h = hidden_states.numpy()
        
        # Compute norms for each token
        token_norms = np.linalg.norm(h, axis=1)
        
        # Compute norms for each dimension
        dim_norms = np.linalg.norm(h, axis=0)
        
        return {
            'token_norms': {
                'mean': float(np.mean(token_norms)),
                'std': float(np.std(token_norms)),
                'max': float(np.max(token_norms)),
                'min': float(np.min(token_norms))
            },
            'dimension_norms': {
                'mean': float(np.mean(dim_norms)),
                'std': float(np.std(dim_norms)),
                'max': float(np.max(dim_norms)),
                'min': float(np.min(dim_norms))
            },
            'total_magnitude': float(np.linalg.norm(h))
        }
    
    def _analyze_flow_patterns(self, hidden_states: Tuple[torch.Tensor]) -> Dict[str, Any]:
        """Analyze how information flows between layers."""
        layer_norms = []
        layer_changes = []
        
        for i, h in enumerate(hidden_states):
            layer_norm = float(torch.norm(h))
            layer_norms.append(layer_norm)
            
            if i > 0:
                # Compute change from previous layer
                prev_h = hidden_states[i-1]
                if prev_h.shape == h.shape:
                    change = torch.norm(h - prev_h)
                    layer_changes.append(float(change))
                else:
                    layer_changes.append(None)
        
        return {
            'layer_norms': layer_norms,
            'layer_changes': layer_changes,
            'norm_progression': {
                'increasing_layers': sum(1 for i in range(1, len(layer_norms)) 
                                       if layer_norms[i] > layer_norms[i-1]),
                'decreasing_layers': sum(1 for i in range(1, len(layer_norms)) 
                                       if layer_norms[i] < layer_norms[i-1])
            }
        }
    
    def _analyze_information_flow(self, hidden_states: Tuple[torch.Tensor], 
                                tokens: List[str]) -> Dict[str, Any]:
        """Analyze how information about specific tokens flows through layers."""
        # Simplified analysis - track how token representations change
        if len(hidden_states) < 2:
            return {'error': 'Need at least 2 layers for flow analysis'}
        
        first_layer = hidden_states[0][0]  # Remove batch dim
        last_layer = hidden_states[-1][0]
        
        if first_layer.shape != last_layer.shape:
            return {'error': 'Layer shapes incompatible for comparison'}
        
        # Compute cosine similarities between first and last layer
        similarities = []
        for i in range(min(len(tokens), first_layer.shape[0])):
            first_repr = first_layer[i]
            last_repr = last_layer[i]
            
            similarity = float(torch.cosine_similarity(first_repr, last_repr, dim=0))
            similarities.append(similarity)
        
        return {
            'token_similarities': [
                {'token': tokens[i], 'similarity': similarities[i]}
                for i in range(len(similarities))
            ],
            'mean_similarity': float(np.mean(similarities)),
            'std_similarity': float(np.std(similarities))
        }
    
    def _compute_activation_variance(self, layer_stats_list: List[Dict]) -> float:
        """Compute variance in activation statistics across inputs."""
        means = [stats['activation_stats']['mean'] for stats in layer_stats_list]
        return float(np.var(means))
    
    def _compute_activation_similarity(self, layer_stats_list: List[Dict]) -> float:
        """Compute similarity in activation patterns across inputs."""
        # Simplified similarity based on mean activations
        means = [stats['activation_stats']['mean'] for stats in layer_stats_list]
        if len(means) < 2:
            return 1.0
        
        # Compute pairwise similarities and average
        similarities = []
        for i in range(len(means)):
            for j in range(i + 1, len(means)):
                sim = 1.0 / (1.0 + abs(means[i] - means[j]))
                similarities.append(sim)
        
        return float(np.mean(similarities))
    
    def _identify_global_activation_patterns(self, analyses: List[Dict]) -> Dict[str, Any]:
        """Identify patterns that occur across multiple inputs."""
        return {
            'consistent_high_activation_layers': [],
            'consistent_low_activation_layers': [],
            'variable_activation_layers': []
        }
    
    def _summarize_neuron_activations(self, neuron_activations: List[Dict]) -> Dict[str, Any]:
        """Summarize neuron activation patterns across inputs."""
        return {
            'mean_activation': 0.0,
            'std_activation': 0.0,
            'max_activation': 0.0,
            'activation_frequency': 0.0
        }
    
    def _register_gradient_hooks(self):
        """Register backward hooks for gradient tracing."""
        def make_gradient_hook(name):
            def hook(module, grad_input, grad_output):
                if grad_output[0] is not None:
                    self.gradients[name] = grad_output[0].detach().clone()
            return hook
        
        # Register gradient hooks for key layers
        for i, layer in enumerate(self.model.h):
            self.hooks.append(
                layer.register_backward_hook(make_gradient_hook(f'layer_{i}_gradient'))
            )
    
    def _remove_gradient_hooks(self):
        """Remove gradient hooks."""
        self._remove_hooks()
    
    def _compute_gradient_norms(self) -> Dict[str, float]:
        """Compute norms of gradients for analysis."""
        gradient_norms = {}
        for name, grad in self.gradients.items():
            if torch.is_tensor(grad):
                gradient_norms[name] = float(torch.norm(grad))
        return gradient_norms
    
    def _compute_attribution_scores(self) -> Dict[str, Any]:
        """Compute input attribution scores from gradients."""
        if 'embedding_gradients' not in self.gradients:
            return {}
        
        embed_grads = self.gradients['embedding_gradients'][0]  # Remove batch dim
        
        # Compute L2 norm of gradients for each token
        token_attributions = torch.norm(embed_grads, dim=1)
        
        return {
            'token_attributions': token_attributions.cpu().numpy().tolist(),
            'total_attribution': float(torch.sum(token_attributions)),
            'max_attribution': float(torch.max(token_attributions)),
            'attribution_distribution': {
                'mean': float(torch.mean(token_attributions)),
                'std': float(torch.std(token_attributions))
            }
        }
    
    def _compute_neuron_summary_stats(self, per_token_activations: List[Dict], 
                                    neuron_indices: List[int]) -> Dict[str, Any]:
        """Compute summary statistics for neuron activations."""
        stats_per_neuron = {}
        
        for neuron_idx in neuron_indices:
            activations = []
            for token_data in per_token_activations:
                if neuron_idx in token_data['activations']:
                    activations.append(token_data['activations'][neuron_idx])
            
            if activations:
                stats_per_neuron[neuron_idx] = {
                    'mean': float(np.mean(activations)),
                    'std': float(np.std(activations)),
                    'max': float(np.max(activations)),
                    'min': float(np.min(activations)),
                    'positive_ratio': float(np.sum(np.array(activations) > 0) / len(activations))
                }
        
        return stats_per_neuron
    
    def _analyze_cross_text_patterns(self, neuron_activations: List[Dict]) -> Dict[str, Any]:
        """Analyze patterns across different input texts."""
        if not neuron_activations:
            return {}
        
        # Collect all neuron indices
        all_neuron_indices = set()
        for text_data in neuron_activations:
            if 'summary_stats' in text_data:
                all_neuron_indices.update(text_data['summary_stats'].keys())
        
        cross_text_stats = {}
        for neuron_idx in all_neuron_indices:
            means_across_texts = []
            for text_data in neuron_activations:
                if 'summary_stats' in text_data and neuron_idx in text_data['summary_stats']:
                    means_across_texts.append(text_data['summary_stats'][neuron_idx]['mean'])
            
            if means_across_texts:
                cross_text_stats[neuron_idx] = {
                    'consistency': 1.0 / (1.0 + np.std(means_across_texts)),
                    'mean_activation': float(np.mean(means_across_texts)),
                    'activation_variance': float(np.var(means_across_texts))
                }
        
        return cross_text_stats
    
    def _find_top_activating_contexts(self, neuron_activations: List[Dict], 
                                    top_k: int = 5) -> Dict[str, List[Dict]]:
        """Find contexts that most strongly activate specific neurons."""
        top_contexts = {}
        
        # Collect all activations with context
        all_activations = []
        for text_data in neuron_activations:
            text = text_data['text']
            for token_data in text_data.get('per_token_activations', []):
                for neuron_idx, activation in token_data['activations'].items():
                    all_activations.append({
                        'neuron_idx': neuron_idx,
                        'activation': activation,
                        'text': text,
                        'token': token_data['token'],
                        'position': token_data['position']
                    })
        
        # Group by neuron and find top activations
        neuron_groups = defaultdict(list)
        for activation_data in all_activations:
            neuron_groups[activation_data['neuron_idx']].append(activation_data)
        
        for neuron_idx, activations in neuron_groups.items():
            # Sort by activation value and take top k
            sorted_activations = sorted(activations, key=lambda x: x['activation'], reverse=True)
            top_contexts[neuron_idx] = sorted_activations[:top_k]
        
        return top_contexts
    
    def create_activation_heatmap(self, analysis_result: Dict[str, Any]) -> plt.Figure:
        """Create heatmap visualization of activation patterns."""
        if 'layer_statistics' not in analysis_result:
            raise ValueError("Analysis result must contain layer statistics")
        
        # Extract activation data for heatmap
        layer_means = []
        layer_stds = []
        layer_indices = []
        
        for layer_stat in analysis_result['layer_statistics']:
            layer_indices.append(layer_stat['layer_index'])
            layer_means.append(layer_stat['activation_stats']['mean'])
            layer_stds.append(layer_stat['activation_stats']['std'])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Mean activations heatmap
        ax1.bar(layer_indices, layer_means, alpha=0.7, color='blue')
        ax1.set_xlabel('Layer Index')
        ax1.set_ylabel('Mean Activation')
        ax1.set_title('Mean Activations Across Layers')
        ax1.grid(True, alpha=0.3)
        
        # Standard deviation heatmap
        ax2.bar(layer_indices, layer_stds, alpha=0.7, color='orange')
        ax2.set_xlabel('Layer Index')
        ax2.set_ylabel('Activation Std Dev')
        ax2.set_title('Activation Standard Deviations')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f"Activation Analysis: {analysis_result.get('input_text', 'Unknown Input')[:40]}...")
        plt.tight_layout()
        
        return fig
    
    def create_gradient_visualization(self, gradient_result: Dict[str, Any]) -> plt.Figure:
        """Create visualization of gradient-based attributions."""
        if 'attribution_scores' not in gradient_result:
            raise ValueError("Gradient result must contain attribution scores")
        
        tokens = gradient_result['tokens']
        attributions = gradient_result['attribution_scores']['token_attributions']
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Token attribution bar plot
        token_positions = range(len(tokens))
        bars = ax1.bar(token_positions, attributions, alpha=0.7)
        ax1.set_xlabel('Token Position')
        ax1.set_ylabel('Attribution Score')
        ax1.set_title('Token Attribution Scores')
        ax1.set_xticks(token_positions)
        ax1.set_xticklabels(tokens, rotation=45, ha='right')
        
        # Color bars by magnitude
        max_attr = max(attributions) if attributions else 1
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.Reds(attributions[i] / max_attr))
        
        # Attribution distribution
        ax2.hist(attributions, bins=min(20, len(attributions)), alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Attribution Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Attribution Score Distribution')
        ax2.axvline(np.mean(attributions), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(attributions):.3f}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig