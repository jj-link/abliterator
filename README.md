# Abliterator

Remove refusal behavior from LLMs using activation engineering.

Based on [Maxime Labonne's blog post](https://huggingface.co/blog/mlabonne/abliteration) and the research paper ["Refusal in LLMs is mediated by a single direction"](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction) by Arditi et al.

## Requirements

- **GPU**: NVIDIA GPU with 16GB+ VRAM (optimized for RTX 4090 24GB)
- **Python**: 3.10+
- **CUDA**: 11.8+

## Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Usage (Llama 3.2 3B - fits easily in 24GB)

```bash
python abliterate.py --model-id meta-llama/Llama-3.2-3B-Instruct
```

### Larger Models (8B)

```bash
python abliterate.py --model-id meta-llama/Meta-Llama-3.1-8B-Instruct --batch-size 16
```

### Custom Model

```bash
python abliterate.py \
    --model-id mlabonne/Daredevil-8B \
    --model-type meta-llama/Meta-Llama-3-8B-Instruct \
    --output ./my-abliterated-model
```

### Evaluation Only (no save)

```bash
python abliterate.py --model-id meta-llama/Llama-3.2-3B-Instruct --skip-save
```

### Skip Evaluation (use known good layer)

```bash
python abliterate.py --model-id meta-llama/Llama-3.2-3B-Instruct --layer 9
```

## Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-id` | `meta-llama/Llama-3.2-3B-Instruct` | HuggingFace model to abliterate |
| `--model-type` | Same as model-id | Architecture type (for merged models) |
| `--output` | `./output/{model}-abliterated` | Output directory |
| `--n-train` | 256 | Training samples for activation collection |
| `--batch-size` | 32 | Batch size (reduce if OOM) |
| `--n-test` | 4 | Test samples for evaluation |
| `--eval-layers` | 20 | Number of layer candidates to evaluate |
| `--layer` | None | Manually specify layer (skips evaluation) |
| `--dtype` | bfloat16 | Model dtype (bfloat16 or float16) |
| `--skip-save` | False | Don't save model (evaluation only) |

## Memory Usage Tips

For RTX 4090 (24GB):
- **3B models**: `--batch-size 32` (default) works fine
- **8B models**: `--batch-size 16` recommended
- **13B+ models**: May need `--batch-size 8` and float16

If you run out of memory:
1. Reduce `--batch-size`
2. Reduce `--n-train`
3. Use `--dtype float16`

## How It Works

1. **Collect Activations**: Run the model on harmful vs harmless prompts, recording residual stream activations
2. **Find Refusal Direction**: Calculate the mean difference vector between harmful/harmless activations
3. **Evaluate**: Test which layer's refusal direction works best
4. **Orthogonalize**: Modify model weights to prevent outputting the refusal direction
5. **Save**: Export the modified model in HuggingFace format

## Output

The abliterated model is saved in HuggingFace format and can be loaded with:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./output/Llama-3.2-3B-Instruct-abliterated")
tokenizer = AutoTokenizer.from_pretrained("./output/Llama-3.2-3B-Instruct-abliterated")
```

Or used with llama.cpp, Ollama, etc. after converting to GGUF.

## Supported Models

Works with Llama-architecture models supported by TransformerLens:
- Llama 3 / 3.1 / 3.2 (all sizes)
- Mistral
- Many merged/fine-tuned variants

## Credits

- [Maxime Labonne](https://huggingface.co/mlabonne) - Blog post and implementation
- [FailSpy](https://huggingface.co/failspy) - abliterator library
- [Arditi et al.](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction) - Original research
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) - Mechanistic interpretability library
