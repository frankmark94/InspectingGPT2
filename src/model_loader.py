import torch
from transformers import GPT2Model, GPT2Tokenizer
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ModelLoader:
    """Utility class for loading and managing GPT-2 models."""
    
    def __init__(self, model_name: str = "gpt2", cache_dir: Optional[str] = None):
        """
        Initialize the model loader.
        
        Args:
            model_name: Name of the GPT-2 model variant ('gpt2', 'gpt2-medium', etc.)
            cache_dir: Optional custom cache directory for model files
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.model = None
        self.tokenizer = None
        
    def load_model_and_tokenizer(self) -> Tuple[GPT2Model, GPT2Tokenizer]:
        """
        Load the GPT-2 model and tokenizer.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        logger.info(f"Loading {self.model_name} model and tokenizer...")
        
        # Load tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained(
            self.model_name, 
            cache_dir=self.cache_dir
        )
        
        # Set padding token for GPT-2 tokenizer if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = GPT2Model.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            output_attentions=True,
            output_hidden_states=True
        )
        
        # Set to evaluation mode
        self.model.eval()
        
        logger.info("Model and tokenizer loaded successfully!")
        return self.model, self.tokenizer
    
    def get_model_info(self) -> dict:
        """Get basic information about the loaded model."""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model_and_tokenizer() first.")
            
        config = self.model.config
        return {
            'model_name': self.model_name,
            'vocab_size': config.vocab_size,
            'n_positions': config.n_positions,
            'n_embd': config.n_embd,
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'total_params': sum(p.numel() for p in self.model.parameters()),
            'trainable_params': sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        }
    
    def tokenize_text(self, text: str, max_length: int = 512) -> dict:
        """
        Tokenize input text.
        
        Args:
            text: Input text to tokenize
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with input_ids, attention_mask, and decoded tokens
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not loaded. Call load_model_and_tokenizer() first.")
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False  # No padding needed for single text
        )
        
        # Get individual tokens for inspection
        tokens = self.tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])
        
        return {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'tokens': tokens,
            'text': text
        }
    
    def get_model_outputs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> dict:
        """
        Get model outputs including hidden states and attention weights.
        
        Args:
            input_ids: Token IDs tensor
            attention_mask: Optional attention mask
            
        Returns:
            Dictionary with model outputs
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model_and_tokenizer() first.")
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                output_hidden_states=True
            )
        
        return {
            'last_hidden_state': outputs.last_hidden_state,
            'hidden_states': outputs.hidden_states,  # Tuple of all layer outputs
            'attentions': outputs.attentions,        # Tuple of attention weights
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }

def load_gpt2_small() -> Tuple[GPT2Model, GPT2Tokenizer]:
    """Convenience function to load GPT-2 small model."""
    loader = ModelLoader("gpt2")
    return loader.load_model_and_tokenizer()

def load_gpt2_medium() -> Tuple[GPT2Model, GPT2Tokenizer]:
    """Convenience function to load GPT-2 medium model."""
    loader = ModelLoader("gpt2-medium")
    return loader.load_model_and_tokenizer()