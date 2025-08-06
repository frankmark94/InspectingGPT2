# GPT-2 Model Inspector

A comprehensive toolkit for exploring, analyzing, and visualizing GPT-2 transformer architecture and internals. This educational project provides interactive tools and notebooks for understanding transformer mechanisms, attention patterns, weight matrices, and activation flows.

## 🚀 Features

- **Model Loading & Management**: Easy loading of GPT-2 variants with automatic caching
- **Architecture Analysis**: Detailed inspection of model structure and parameters
- **Attention Exploration**: Visualization and analysis of attention mechanisms and head behaviors
- **Activation Tracking**: Comprehensive information flow monitoring and neural activation analysis
- **Gradient-Based Attribution**: Token importance analysis through gradient tracing
- **Neuron Probing**: Individual neuron activation patterns and specialization analysis
- **Weight Analysis**: Statistical analysis of parameter matrices and distributions
- **Rich Visualizations**: Interactive plots, heatmaps, and charts using matplotlib, seaborn, and plotly
- **Educational Notebooks**: Progressive tutorials from basic concepts to advanced analysis

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Core Components](#core-components)
- [Notebooks](#notebooks)
- [Examples](#examples)
- [Model Variants](#model-variants)
- [Usage Patterns](#usage-patterns)
- [Contributing](#contributing)
- [License](#license)

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- PyTorch (CPU or GPU)
- Sufficient memory for model variants (see [Model Variants](#model-variants))

### Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd modelInspector
```

2. **Create and activate virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Verify installation:**
```bash
python -c "
import sys; sys.path.append('src')
from model_loader import ModelLoader
loader = ModelLoader('gpt2')
model, tokenizer = loader.load_model_and_tokenizer()
print('✓ Installation successful!')
"
```

## 🚀 Quick Start

### Basic Model Loading
```python
import sys
sys.path.append('src')

from model_loader import ModelLoader
from architecture_inspector import ArchitectureInspector

# Load GPT-2 model
loader = ModelLoader("gpt2")
model, tokenizer = loader.load_model_and_tokenizer()

# Get model information
inspector = ArchitectureInspector(model)
summary = inspector.get_model_summary()
print(f"Model has {summary['parameter_count']['total']:,} parameters")
```

### Attention Analysis
```python
from attention_explorer import AttentionExplorer

explorer = AttentionExplorer(model, tokenizer)
sample_text = "The transformer attention mechanism focuses on relevant tokens."

# Analyze attention patterns
attention_data = explorer.get_attention_weights(
    tokenizer(sample_text, return_tensors="pt")["input_ids"]
)

# Visualize attention heatmap for layer 6, head 0
explorer.plot_attention_heatmap(attention_data, layer_idx=6, head_idx=0)
```

### Activation Tracing
```python
from activation_tracer import ActivationTracer

tracer = ActivationTracer(model, tokenizer)
text = "Deep learning transforms artificial intelligence capabilities."

# Analyze activation flow through layers
flow_analysis = tracer.analyze_activation_flow(text)

# Create activation visualization
fig = tracer.create_activation_heatmap(flow_analysis)

# Gradient-based token attribution
grad_result = tracer.trace_gradients(tokenizer(text, return_tensors="pt")["input_ids"])
attribution_fig = tracer.create_gradient_visualization(grad_result)
```

### Launch Jupyter Notebooks
```bash
jupyter notebook notebooks/01_basic_exploration.ipynb
```

## 📁 Project Structure

```
modelInspector/
├── src/                           # Core analysis modules
│   ├── model_loader.py           # Model loading and management
│   ├── architecture_inspector.py # Architecture analysis
│   ├── attention_explorer.py     # Attention mechanism analysis
│   ├── activation_tracer.py      # Activation flow tracking
│   ├── weight_analyzer.py        # Weight matrix analysis
│   └── visualization_utils.py    # Plotting and visualization
├── notebooks/                     # Educational Jupyter notebooks
│   ├── 01_basic_exploration.ipynb
│   ├── 02_architecture_deep_dive.ipynb
│   ├── 03_attention_analysis.ipynb
│   └── 04_weight_visualization.ipynb
├── examples/                      # Standalone example scripts
│   ├── basic_model_loading.py
│   ├── architecture_analysis.py
│   ├── attention_patterns.py
│   ├── activation_tracking.py
│   ├── weight_exploration.py
│   └── visualization_demos.py
├── outputs/                       # Generated plots and analysis results
├── requirements.txt               # Python dependencies
└── CLAUDE.md                     # Development guidance
```

## 🧩 Core Components

### ModelLoader
Central hub for loading and managing GPT-2 models from Hugging Face:
- Supports all GPT-2 variants (gpt2, gpt2-medium, gpt2-large, gpt2-xl)
- Automatic model caching for faster subsequent loads
- Tokenization utilities and model information extraction

### ArchitectureInspector
Comprehensive analysis of model structure:
- Parameter counting and categorization
- Layer-by-layer architecture breakdown
- Model configuration analysis
- Memory usage estimation

### AttentionExplorer
Deep dive into attention mechanisms:
- Attention weight extraction and analysis
- Head-specific pattern identification
- Token-to-token attention visualization
- Cross-layer attention comparison

### ActivationTracer
Comprehensive activation and information flow analysis:
- Hook-based activation tracking and gradient tracing
- Layer-wise activation pattern analysis and statistics  
- Neuron-level probing and specialization detection
- Token attribution through gradient-based methods
- Cross-input consistency analysis and visualization
- Information flow monitoring throughout the network

### WeightAnalyzer
Statistical analysis of model parameters:
- Weight matrix analysis and visualization
- Parameter distribution analysis
- Layer comparison and patterns
- Weight magnitude and gradient analysis

### VisualizationUtils
Rich plotting and visualization tools:
- Attention heatmaps and pattern plots
- Weight distribution visualizations
- Activation flow diagrams
- Interactive plotly charts

## 📚 Notebooks

The project includes progressive educational notebooks:

1. **01_basic_exploration.ipynb**: Introduction to model loading and basic architecture analysis
2. **02_architecture_deep_dive.ipynb**: Detailed examination of transformer structure and parameters
3. **03_attention_analysis.ipynb**: Comprehensive attention mechanism exploration
4. **04_weight_visualization.ipynb**: Weight matrix analysis and pattern visualization
5. **05_activation_tracing.ipynb**: Information flow tracking and activation pattern analysis

Each notebook builds on previous concepts and can be run independently.

## 🔧 Examples

Standalone scripts demonstrating specific functionality:

- `basic_model_loading.py`: Simple model loading and information extraction
- `architecture_analysis.py`: Detailed architecture inspection workflow
- `attention_patterns.py`: Attention mechanism analysis examples
- `activation_tracking.py`: Activation flow monitoring demonstrations
- `weight_exploration.py`: Weight matrix analysis examples
- `visualization_demos.py`: Comprehensive visualization showcase

Run any example:
```bash
python examples/basic_model_loading.py
```

## 🤖 Model Variants

The toolkit supports all GPT-2 variants with different memory requirements:

| Model | Parameters | Memory (GPU) | Use Case |
|-------|------------|--------------|----------|
| `gpt2` | 124M | ~1GB | Learning, quick analysis |
| `gpt2-medium` | 355M | ~2GB | Balanced analysis |
| `gpt2-large` | 774M | ~4GB | Detailed patterns |
| `gpt2-xl` | 1.5B | ~8GB | Comprehensive research |

### Memory Considerations
```python
# For memory-constrained environments
loader = ModelLoader("gpt2")

# For comprehensive analysis
loader = ModelLoader("gpt2-medium")

# Check GPU availability
import torch
print(f"GPU available: {torch.cuda.is_available()}")
```

## 🔄 Usage Patterns

### Progressive Analysis Workflow
```python
# 1. Load model
loader = ModelLoader("gpt2")
model, tokenizer = loader.load_model_and_tokenizer()

# 2. Architecture overview
inspector = ArchitectureInspector(model)
summary = inspector.get_model_summary()

# 3. Weight analysis
weight_analyzer = WeightAnalyzer(model)
weight_stats = weight_analyzer.analyze_weight_statistics()

# 4. Attention exploration
attention_explorer = AttentionExplorer(model, tokenizer)
attention_data = attention_explorer.analyze_attention_patterns("Sample text")

# 5. Activation tracking
tracer = ActivationTracer(model, tokenizer)
activations = tracer.trace_activations("Sample text")

# 6. Visualization
viz = VisualizationUtils()
viz.plot_comprehensive_analysis(summary, weight_stats, attention_data)
```

### Cross-Component Integration
All components are designed to work together seamlessly:
```python
# Shared model instance across analyzers
model, tokenizer = ModelLoader("gpt2").load_model_and_tokenizer()

analyzers = {
    'architecture': ArchitectureInspector(model),
    'weights': WeightAnalyzer(model),
    'attention': AttentionExplorer(model, tokenizer),
    'activations': ActivationTracer(model, tokenizer)
}

# Coordinated analysis
results = {}
for name, analyzer in analyzers.items():
    results[name] = analyzer.analyze(sample_text)
```

## 🎯 Key Features

- **Educational Focus**: Designed for learning transformer internals
- **Modular Design**: Independent components that work together
- **Interactive Visualizations**: Rich plots and charts for better understanding
- **Progressive Complexity**: From basic concepts to advanced analysis
- **Memory Efficient**: Support for different hardware configurations
- **Well Documented**: Comprehensive examples and tutorials

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional visualization types
- Support for other transformer models
- Performance optimizations
- Educational content expansion
- Bug fixes and improvements

## 📄 License

This project is intended for educational purposes. Please respect the licensing terms of the underlying models and libraries used.

## 🔗 Dependencies

- PyTorch: Deep learning framework
- Transformers (Hugging Face): Pre-trained model access
- Matplotlib/Seaborn: Static visualizations
- Plotly: Interactive visualizations
- NumPy/Pandas: Data manipulation
- Jupyter: Interactive notebooks

## 🎓 Educational Value

This toolkit is perfect for:
- Students learning about transformer architecture
- Researchers exploring attention mechanisms
- Developers understanding model internals
- Anyone curious about how GPT-2 works under the hood

Start with the basic notebooks and progressively explore more advanced analysis techniques!
