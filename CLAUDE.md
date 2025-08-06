# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a model inspection project focused on exploring and analyzing GPT-2 transformer architecture. The project provides educational tools and interactive notebooks for understanding transformer internals, attention mechanisms, and weight matrices.

## Essential Commands

### Environment Setup
```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start Jupyter notebook server
jupyter notebook

# Launch specific notebook
jupyter notebook notebooks/01_basic_exploration.ipynb
```

### Development Workflow
```bash
# Test individual components (from project root)
python -c "
import sys; sys.path.append('src')
from model_loader import ModelLoader
loader = ModelLoader('gpt2')
model, tokenizer = loader.load_model_and_tokenizer()
print('Model loaded successfully')
"

# Quick architecture inspection
python -c "
import sys; sys.path.append('src')
from model_loader import ModelLoader
from architecture_inspector import ArchitectureInspector
loader = ModelLoader('gpt2')
model, tokenizer = loader.load_model_and_tokenizer()
inspector = ArchitectureInspector(model)
inspector.print_architecture_summary()
"

# Memory usage check for different models
python -c "
import torch
print(f'GPU available: {torch.cuda.is_available()}')
print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB' if torch.cuda.is_available() else 'CPU only')
"
```

## Architecture Overview

### Component Interdependencies
The project follows a layered analysis approach where components build upon each other:

1. **ModelLoader** → Provides the foundation by loading GPT-2 models and tokenizers
2. **ArchitectureInspector** → Analyzes the loaded model's structural properties
3. **WeightAnalyzer** → Examines parameter matrices and statistical properties
4. **AttentionExplorer** → Focuses specifically on attention mechanisms and head behavior
5. **ActivationTracer** → Tracks information flow through the network layers
6. **VisualizationUtils** → Creates plots and charts from all analysis results

### Analysis Workflow Pattern
The intended progression follows this pattern:
```
Basic Model Loading → Architecture Summary → Weight Analysis → Attention Analysis → Activation Tracing → Visualization
```

Each notebook demonstrates this progression:
- `01_basic_exploration.ipynb`: ModelLoader + ArchitectureInspector
- `02_architecture_deep_dive.ipynb`: WeightAnalyzer + cross-layer comparisons
- Future notebooks: AttentionExplorer + ActivationTracer integration

### Key Design Patterns

**Inspector Pattern**: Each analyzer class takes a loaded model and provides specialized analysis methods. This allows for focused exploration while maintaining consistent interfaces.

**Progressive Analysis**: Components are designed to work independently but build comprehensive understanding when used together. Start with basic summaries, then dive deeper into specific aspects.

**Stateful vs Stateless**: ModelLoader maintains state (cached model/tokenizer), while analyzer classes are stateless and can be recreated as needed.

## Model Variants and Memory Considerations

### Available Models
- `gpt2` (124M params): Default, works on most hardware
- `gpt2-medium` (355M params): Requires ~2GB GPU memory  
- `gpt2-large` (774M params): Requires ~4GB GPU memory
- `gpt2-xl` (1.5B params): Requires ~8GB GPU memory

### Loading Strategy
```python
# For memory-constrained environments
loader = ModelLoader("gpt2")  # Start small

# For comprehensive analysis
loader = ModelLoader("gpt2-medium")  # Better for pattern detection

# Models auto-cache to ~/.cache/huggingface/transformers/
```

## Integration Patterns

### Cross-Component Analysis
```python
# Typical analysis workflow
loader = ModelLoader("gpt2")
model, tokenizer = loader.load_model_and_tokenizer()

# Sequential analysis
inspector = ArchitectureInspector(model)
weight_analyzer = WeightAnalyzer(model) 
attention_explorer = AttentionExplorer(model, tokenizer)

# Cross-reference results
summary = inspector.get_model_summary()
weight_stats = weight_analyzer.analyze_weight_statistics()
attention_patterns = attention_explorer.analyze_attention_patterns("Sample text")
```

### Notebook Development Pattern
1. Import analysis modules via `sys.path.append('../src')`
2. Load model once per notebook, reuse across cells
3. Create progressive analysis sections building complexity
4. Use visualization_utils for consistent plotting style
5. End with insights linking to next notebook in sequence

## Troubleshooting

### Common Issues
- **CUDA out of memory**: Use smaller model variant or CPU-only mode
- **Module import errors**: Ensure `sys.path.append('../src')` in notebook cells
- **Slow model loading**: Models download once and cache automatically
- **Visualization issues**: Install matplotlib/seaborn with `pip install -r requirements.txt`

### Performance Tips
- Load model once per session, reuse analyzer instances
- Use GPU when available for faster tensor operations
- Start with shorter text samples for attention analysis