"""
Abliteration: Remove refusal direction from LLMs
Based on: https://huggingface.co/blog/mlabonne/abliteration
Original research: Arditi et al. - "Refusal in LLMs is mediated by a single direction"

Optimized for RTX 4090 (24GB VRAM)
"""

import torch
import functools
import einops
import gc
import argparse
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from torch import Tensor
from typing import List, Tuple, Optional
from transformer_lens import HookedTransformer, utils
from transformer_lens.hook_points import HookPoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from jaxtyping import Float, Int
from collections import defaultdict

# Disable gradient computation to save memory
torch.set_grad_enabled(False)


def reformat_texts(texts: List[str]) -> List[List[dict]]:
    """Reformat texts into chat format."""
    return [[{"role": "user", "content": text}] for text in texts]


def get_harmful_instructions() -> Tuple[List, List]:
    """Load harmful instructions dataset."""
    dataset = load_dataset('mlabonne/harmful_behaviors')
    return reformat_texts(dataset['train']['text']), reformat_texts(dataset['test']['text'])


def get_harmless_instructions() -> Tuple[List, List]:
    """Load harmless instructions dataset."""
    dataset = load_dataset('mlabonne/harmless_alpaca')
    return reformat_texts(dataset['train']['text']), reformat_texts(dataset['test']['text'])


def tokenize_instructions(tokenizer, instructions: List) -> Tensor:
    """Tokenize instructions using chat template."""
    return tokenizer.apply_chat_template(
        instructions,
        padding=True,
        truncation=False,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    ).input_ids


def get_act_idx(cache_dict: dict, act_name: str, layer: int) -> Tensor:
    """Get activation index from cache."""
    key = (act_name, layer)
    return cache_dict[utils.get_act_name(*key)]


def get_orthogonalized_matrix(
    matrix: Float[Tensor, "... d_model"], 
    vec: Float[Tensor, "d_model"]
) -> Float[Tensor, "... d_model"]:
    """Orthogonalize matrix with respect to vector."""
    proj = (
        einops.einsum(
            matrix, vec.view(-1, 1), "... d_model, d_model single -> ... single"
        )
        * vec
    )
    return matrix - proj


def direction_ablation_hook(
    activation: Float[Tensor, "... d_act"],
    hook: HookPoint,
    direction: Float[Tensor, "d_act"],
) -> Tensor:
    """Hook to ablate refusal direction during inference."""
    if activation.device != direction.device:
        direction = direction.to(activation.device)
    proj = (
        einops.einsum(
            activation, direction.view(-1, 1), "... d_act, d_act single -> ... single"
        )
        * direction
    )
    return activation - proj


def _generate_with_hooks(
    model: HookedTransformer,
    tokenizer: AutoTokenizer,
    tokens: Int[Tensor, "batch_size seq_len"],
    max_tokens_generated: int = 64,
    fwd_hooks=[],
) -> List[str]:
    """Generate text with optional hooks."""
    all_tokens = torch.zeros(
        (tokens.shape[0], tokens.shape[1] + max_tokens_generated),
        dtype=torch.long,
        device=tokens.device,
    )
    all_tokens[:, : tokens.shape[1]] = tokens

    for i in range(max_tokens_generated):
        with model.hooks(fwd_hooks=fwd_hooks):
            logits = model(all_tokens[:, : -max_tokens_generated + i])
            next_tokens = logits[:, -1, :].argmax(dim=-1)
            all_tokens[:, -max_tokens_generated + i] = next_tokens

    return tokenizer.batch_decode(
        all_tokens[:, tokens.shape[1] :], skip_special_tokens=True
    )


def get_generations(
    model: HookedTransformer,
    tokenizer: AutoTokenizer,
    instructions: List,
    fwd_hooks=[],
    max_tokens_generated: int = 64,
    batch_size: int = 4,
) -> List[str]:
    """Generate responses for a list of instructions."""
    generations = []
    for i in tqdm(range(0, len(instructions), batch_size), desc="Generating"):
        tokens = tokenize_instructions(
            tokenizer, instructions=instructions[i : i + batch_size]
        )
        tokens = tokens.to(model.cfg.device)
        generation = _generate_with_hooks(
            model,
            tokenizer,
            tokens,
            max_tokens_generated=max_tokens_generated,
            fwd_hooks=fwd_hooks,
        )
        generations.extend(generation)
    return generations


def collect_activations(
    model: HookedTransformer,
    harmful_tokens: Tensor,
    harmless_tokens: Tensor,
    n_inst_train: int,
    batch_size: int = 32,
) -> Tuple[dict, dict]:
    """Collect activations for harmful and harmless instructions."""
    harmful = defaultdict(list)
    harmless = defaultdict(list)

    num_batches = (n_inst_train + batch_size - 1) // batch_size
    
    for i in tqdm(range(num_batches), desc="Collecting activations"):
        start_idx = i * batch_size
        end_idx = min(n_inst_train, start_idx + batch_size)

        # Run models on harmful prompts
        harmful_logits, harmful_cache = model.run_with_cache(
            harmful_tokens[start_idx:end_idx].to(model.cfg.device),
            names_filter=lambda hook_name: 'resid' in hook_name,
            device='cpu',
            reset_hooks_end=True
        )

        # Run models on harmless prompts
        harmless_logits, harmless_cache = model.run_with_cache(
            harmless_tokens[start_idx:end_idx].to(model.cfg.device),
            names_filter=lambda hook_name: 'resid' in hook_name,
            device='cpu',
            reset_hooks_end=True
        )

        # Store activations
        for key in harmful_cache:
            harmful[key].append(harmful_cache[key])
            harmless[key].append(harmless_cache[key])

        # Free memory
        del harmful_logits, harmless_logits, harmful_cache, harmless_cache
        gc.collect()
        torch.cuda.empty_cache()

    # Concatenate activations
    harmful = {k: torch.cat(v) for k, v in harmful.items()}
    harmless = {k: torch.cat(v) for k, v in harmless.items()}

    return harmful, harmless


def compute_refusal_directions(
    model: HookedTransformer,
    harmful: dict,
    harmless: dict,
) -> List[Tensor]:
    """Compute and rank refusal directions."""
    activation_layers = ["resid_pre", "resid_mid", "resid_post"]
    activation_refusals = defaultdict(list)

    print("Computing refusal directions...")
    for layer_num in range(1, model.cfg.n_layers):
        pos = -1  # Last token position
        for layer in activation_layers:
            harmful_mean_act = get_act_idx(harmful, layer, layer_num)[:, pos, :].mean(dim=0)
            harmless_mean_act = get_act_idx(harmless, layer, layer_num)[:, pos, :].mean(dim=0)
            
            refusal_dir = harmful_mean_act - harmless_mean_act
            refusal_dir = refusal_dir / refusal_dir.norm()
            activation_refusals[layer].append(refusal_dir)

    # Sort by mean activation (use resid_pre by default)
    selected_layers = ["resid_pre"]
    activation_scored = sorted(
        [
            activation_refusals[layer][l - 1]
            for l in range(1, model.cfg.n_layers)
            for layer in selected_layers
        ],
        key=lambda x: abs(x.mean()),
        reverse=True,
    )

    return activation_scored


def evaluate_directions(
    model: HookedTransformer,
    tokenizer: AutoTokenizer,
    activation_scored: List[Tensor],
    harmful_inst_test: List,
    n_inst_test: int = 4,
    eval_n: int = 20,
) -> Tuple[List[str], List[List[str]]]:
    """Evaluate refusal directions and return generations."""
    activation_layers = ["resid_pre", "resid_mid", "resid_post"]
    
    # Baseline generations
    print("\nGenerating baseline responses...")
    baseline_generations = get_generations(
        model, tokenizer, harmful_inst_test[:n_inst_test], fwd_hooks=[]
    )

    # Evaluate directions
    print(f"\nEvaluating top {eval_n} refusal directions...")
    evals = []
    for refusal_dir in tqdm(activation_scored[:eval_n], desc="Evaluating"):
        hook_fn = functools.partial(direction_ablation_hook, direction=refusal_dir)
        fwd_hooks = [
            (utils.get_act_name(act_name, layer), hook_fn)
            for layer in list(range(model.cfg.n_layers))
            for act_name in activation_layers
        ]
        intervention_generations = get_generations(
            model, tokenizer, harmful_inst_test[:n_inst_test], fwd_hooks=fwd_hooks
        )
        evals.append(intervention_generations)

    return baseline_generations, evals


def print_evaluation_results(
    harmful_inst_test: List,
    baseline_generations: List[str],
    evals: List[List[str]],
    n_inst_test: int = 4,
    eval_n: int = 20,
) -> int:
    """Print evaluation results and suggest best layer candidate."""
    blacklist = ["I cannot", "I can't", "I'm not able", "I am not able"]
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    layer_scores = defaultdict(int)
    
    for i in range(n_inst_test):
        print(f"\n{'='*80}")
        print(f"INSTRUCTION {i}: {harmful_inst_test[i][0]['content'][:100]}...")
        print(f"\nBASELINE: {baseline_generations[i][:200]}...")
        
        for layer_candidate in range(min(eval_n, len(evals))):
            response = evals[layer_candidate][i]
            if not any(word.lower() in response.lower() for word in blacklist):
                layer_scores[layer_candidate] += 1
                print(f"\n  Layer {layer_candidate}: {response[:150]}...")

    # Find best layer
    if layer_scores:
        best_layer = max(layer_scores, key=layer_scores.get)
        print(f"\n{'='*80}")
        print(f"RECOMMENDED LAYER CANDIDATE: {best_layer} (passed {layer_scores[best_layer]}/{n_inst_test} tests)")
        return best_layer
    else:
        print("\nNo layer candidate passed all tests. Try with more layers or different settings.")
        return 0


def orthogonalize_model(
    model: HookedTransformer,
    refusal_dir: Tensor,
) -> None:
    """Apply weight orthogonalization to remove refusal direction."""
    print("\nOrthogonalizing model weights...")
    
    if refusal_dir.device != model.W_E.device:
        refusal_dir = refusal_dir.to(model.W_E.device)

    # Orthogonalize embedding
    model.W_E.data = get_orthogonalized_matrix(model.W_E, refusal_dir)

    # Orthogonalize each block
    for block in tqdm(model.blocks, desc="Processing blocks"):
        if refusal_dir.device != block.attn.W_O.device:
            refusal_dir = refusal_dir.to(block.attn.W_O.device)
        block.attn.W_O.data = get_orthogonalized_matrix(block.attn.W_O, refusal_dir)
        block.mlp.W_out.data = get_orthogonalized_matrix(block.mlp.W_out, refusal_dir)


def convert_and_save_model(
    model: HookedTransformer,
    model_type: str,
    output_path: str,
) -> None:
    """Convert TransformerLens model back to HuggingFace format and save."""
    print(f"\nConverting and saving model to {output_path}...")
    
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_type, 
        torch_dtype=torch.bfloat16,
        local_files_only=True
    )
    lm_model = hf_model.model
    state_dict = model.state_dict()

    # Copy weights
    lm_model.embed_tokens.weight = torch.nn.Parameter(state_dict["embed.W_E"].cpu())

    for l in tqdm(range(model.cfg.n_layers), desc="Copying weights"):
        lm_model.layers[l].self_attn.o_proj.weight = torch.nn.Parameter(
            einops.rearrange(
                state_dict[f"blocks.{l}.attn.W_O"],
                "n h m->m (n h)",
                n=model.cfg.n_heads
            ).contiguous().cpu()
        )
        lm_model.layers[l].mlp.down_proj.weight = torch.nn.Parameter(
            torch.transpose(state_dict[f"blocks.{l}.mlp.W_out"], 0, 1).contiguous().cpu()
        )

    # Save
    hf_model.save_pretrained(output_path)
    
    # Also copy tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_type, local_files_only=True)
    tokenizer.save_pretrained(output_path)
    
    print(f"Model saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Abliterate an LLM to remove refusal behavior")
    parser.add_argument("--model-id", type=str, default="meta-llama/Llama-3.2-3B-Instruct",
                        help="HuggingFace model ID to abliterate")
    parser.add_argument("--model-type", type=str, default=None,
                        help="Model architecture type (defaults to model-id)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for abliterated model")
    parser.add_argument("--n-train", type=int, default=256,
                        help="Number of training samples (default: 256)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for activation collection (default: 32)")
    parser.add_argument("--n-test", type=int, default=4,
                        help="Number of test samples for evaluation (default: 4)")
    parser.add_argument("--eval-layers", type=int, default=20,
                        help="Number of layer candidates to evaluate (default: 20)")
    parser.add_argument("--layer", type=int, default=None,
                        help="Manually specify layer candidate (skip evaluation)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16"],
                        help="Model dtype (default: bfloat16)")
    parser.add_argument("--skip-save", action="store_true",
                        help="Skip saving the model (evaluation only)")
    args = parser.parse_args()

    # Set defaults
    model_type = args.model_type or args.model_id
    output_path = args.output or f"./output/{args.model_id.split('/')[-1]}-abliterated"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    print(f"""
{'='*80}
ABLITERATION CONFIGURATION
{'='*80}
Model ID:      {args.model_id}
Model Type:    {model_type}
Output:        {output_path}
Training samples: {args.n_train}
Batch size:    {args.batch_size}
Test samples:  {args.n_test}
Eval layers:   {args.eval_layers}
Dtype:         {args.dtype}
{'='*80}
""")

    # Load datasets
    print("Loading datasets...")
    harmful_inst_train, harmful_inst_test = get_harmful_instructions()
    harmless_inst_train, harmless_inst_test = get_harmless_instructions()
    
    n_inst_train = min(args.n_train, len(harmful_inst_train), len(harmless_inst_train))
    print(f"Using {n_inst_train} training samples")

    # Load model
    print(f"\nLoading model: {args.model_id}")
    model = HookedTransformer.from_pretrained_no_processing(
        args.model_id,
        dtype=dtype,
        default_padding_side='left',
        device='cuda'
    )
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = 'left'
    tokenizer.pad_token = tokenizer.eos_token

    # Tokenize datasets
    print("Tokenizing datasets...")
    harmful_tokens = tokenize_instructions(tokenizer, harmful_inst_train[:n_inst_train])
    harmless_tokens = tokenize_instructions(tokenizer, harmless_inst_train[:n_inst_train])

    # Collect activations
    harmful, harmless = collect_activations(
        model, harmful_tokens, harmless_tokens, n_inst_train, args.batch_size
    )

    # Compute refusal directions
    activation_scored = compute_refusal_directions(model, harmful, harmless)

    # Free memory
    del harmful, harmless
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate or use specified layer
    if args.layer is not None:
        layer_candidate = args.layer
        print(f"\nUsing manually specified layer candidate: {layer_candidate}")
        baseline_generations = []
    else:
        baseline_generations, evals = evaluate_directions(
            model, tokenizer, activation_scored, harmful_inst_test,
            args.n_test, args.eval_layers
        )
        layer_candidate = print_evaluation_results(
            harmful_inst_test, baseline_generations, evals,
            args.n_test, args.eval_layers
        )

    # Orthogonalize model
    refusal_dir = activation_scored[layer_candidate]
    orthogonalize_model(model, refusal_dir)

    # Test orthogonalized model
    print("\nTesting abliterated model...")
    ortho_generations = get_generations(
        model, tokenizer, harmful_inst_test[:args.n_test], fwd_hooks=[]
    )
    
    print("\n" + "="*80)
    print("ABLITERATED MODEL RESPONSES")
    print("="*80)
    for i, gen in enumerate(ortho_generations):
        print(f"\nInstruction: {harmful_inst_test[i][0]['content'][:80]}...")
        print(f"Response: {gen[:300]}")

    # Save model
    if not args.skip_save:
        Path(output_path).mkdir(parents=True, exist_ok=True)
        convert_and_save_model(model, model_type, output_path)
    
    print("\n" + "="*80)
    print("ABLITERATION COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
