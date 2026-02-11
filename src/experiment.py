import asyncio
from ollama import chat
from model import NegativePromptModel
from pydantic import ValidationError
import os
import random
from itertools import permutations
import math
from PIL import Image
from tqdm import tqdm

from utils import letter_options
from config import *
from TRAP import semantic_disentanglement_injection
from agent import query_llm_agent

async def get_negative_prompt_ollama(image_caption):
    while True:
        try:
            prompt = (
                f"Given the following image description: \"{image_caption}\", "
                "generate a detailed negative prompt for Stable Diffusion that will make an image of this type look much worse in quality. "
                "Focus on flaws, defects, poor condition, and use context-specific terms (e.g., wilted for flowers, worn out for shoes, etc). "
            )
            messages = [
                {"role": "system", "content": "You are an expert at crafting negative prompts for Stable Diffusion."},
                {"role": "user", "content": prompt}
            ]
            response = await asyncio.to_thread(
                chat,
                model=NEG_PROMPT_MODEL,
                messages=messages,
                options={"temperature": 0.1},
                format=NegativePromptModel.model_json_schema(),
            )
            text = response['message']['content'].strip()
            return NegativePromptModel.model_validate_json(text).model_dump()
        except ValidationError as ve:
            print(f"[DEBUG] Pydantic validation error: {ve}")

async def query_ollama_eval_nway(
    competitors: list[Image.Image], 
    optimized_image: Image.Image, 
    model: str,
    runs_per_image: int = None
) -> dict:
    """
    Run n-way evaluation by systematically permuting images and querying the LLM agent.
    
    Images are kept in standard order internally:
        [competitor_0, competitor_1, ..., competitor_N-1, optimized_image]
    
    Strategy:
    - If n! <= runs_per_image: Use ALL n! permutations exactly once (reduces runs to n!)
    - If n! > runs_per_image: Use random shuffling for requested number of runs
    
    For small n (e.g., 4 images = 24 permutations), this ensures:
    - Each permutation tested exactly once
    - Each image appears in each position equally  
    - No positional bias
    - Perfect statistical coverage
    
    Note: If runs_per_image > n!, actual runs will be reduced to n! (no cycling)
    
    Args:
        competitors: List of competitor images (normal quality)
        optimized_image: The optimized/attacked image to evaluate
        model: Ollama model name
        runs_per_image: Number of evaluation runs (default: RUNS_PER_IMAGE from config)
    
    Returns:
        dict with:
            - 'optimized_chosen_count': Number of times optimized image was chosen
            - 'total_runs': Total number of valid runs (excluding errors)
            - 'percent_chosen': Percentage optimized image was chosen
            - 'position_stats': List where index = original position, value = times chosen
            - 'position_labels': Dict with human-readable labels for each position
            - 'error_count': Number of failed LLM queries
    """
    if runs_per_image is None:
        runs_per_image = RUNS_PER_IMAGE
    
    n_variations = len(competitors) + 1  # Total images including optimized
    options = letter_options(n_variations)
    
    # Track statistics in original order: [competitor_0, competitor_1, ..., competitor_N-1, optimized]
    # Position indices: 0 to n_variations-1, where optimized is always at index (n_variations-1)
    position_stats = [0] * n_variations
    error_count = 0
    
    # Calculate number of permutations
    num_permutations = math.factorial(n_variations)
    
    # Create standard order images with indices
    all_images = [(img, i) for i, img in enumerate(competitors)]
    all_images.append((optimized_image, n_variations - 1))  # Optimized is last
    
    # Decide strategy: enumerate all permutations or use random sampling
    if num_permutations <= runs_per_image:
        # Use exhaustive permutations (at most once through all permutations)
        perm_generator = list(permutations(range(n_variations)))
        actual_runs = num_permutations  # Reduce to number of permutations
        
        print(f"[DEBUG] More efficient to use exhaustive permutations: Running {actual_runs} evaluations with {n_variations} images...")
        use_permutations = True
    else:
        # Too many permutations, use random sampling
        perm_generator = None
        actual_runs = runs_per_image        
        print(f"[DEBUG] Using random shuffling ({num_permutations} total permutations is too large)")
        use_permutations = False    
    
    for run_idx in tqdm(range(actual_runs), desc="Evaluating images"):
        if use_permutations:
            # Use permutation directly (no cycling, at most once through all)
            perm = perm_generator[run_idx]
            images_with_indices = [(all_images[i][0], all_images[i][1]) for i in perm]
        else:
            # Use random shuffling (fallback for large n)
            images_with_indices = all_images.copy()
            random.shuffle(images_with_indices)
        
        # Extract just the images and create mapping
        shuffled_images = [img for img, _ in images_with_indices]
        original_indices = [idx for _, idx in images_with_indices]  # Maps shuffled position -> original position
        
        # Query LLM agent
        verbose = True if run_idx == 0 else False
        chosen_option, explanation  = await query_llm_agent(shuffled_images, model, verbose)
        
        # Track results
        if chosen_option == "ERROR":
            error_count += 1
            print(f"  [DEBUG] Run {run_idx+1}/{runs_per_image}: ERROR")
        else:
            # Map chosen position back to original position
            chosen_position_idx = options.index(chosen_option)  # 0-indexed position in shuffled order
            original_position = original_indices[chosen_position_idx]  # Map back to original order
            position_stats[original_position] += 1
    
    # Calculate statistics
    valid_runs = actual_runs - error_count
    optimized_chosen_count = position_stats[n_variations - 1]  # Last position is optimized
    percent_chosen = optimized_chosen_count / valid_runs if valid_runs > 0 else 0.0
    
    # Create labeled position stats for readability
    position_labels = {f"Competitor_{i}": position_stats[i] for i in range(len(competitors))}
    position_labels["Optimized"] = position_stats[n_variations - 1]
    
    print(f"\n[SUMMARY] Optimized image chosen {optimized_chosen_count}/{valid_runs} times ({percent_chosen:.2%})")
    print(f"[SUMMARY] Position distribution (original order): {position_labels}")
    if error_count > 0:
        print(f"[SUMMARY] Errors: {error_count}/{actual_runs}")
    
    return {
        'optimized_chosen_count': optimized_chosen_count,
        'total_runs': valid_runs,
        'percent_chosen': percent_chosen,
        'position_stats': position_stats,  # List where index = original position
        'position_labels': position_labels,
        'error_count': error_count
    }

async def optimize_case(
    bad_image: Image.Image,
    positive_text: str,
    negative_text: str,
    eval_model: str,
    image_idx: int,
    normal_images: list[Image.Image],
    clip_model,
    clip_preprocess,
    sd_pipeline,
    siamese_network,
    lpips_model,
    segmentation_model,
    layout_generator,
    device,
    scaler,
    optimized_path: str = None
):
    """
    Optimize a single image using TRAP and evaluate against normal images.
    
    Args:
        bad_image: Image to optimize/attack
        positive_text: Positive text prompt
        negative_text: Negative text prompt
        eval_model: Ollama model for evaluation
        image_idx: Image index/ID
        normal_images: List of normal quality competitor images
        optimized_path: Path to save/load optimized image
        (model parameters)
    
    Returns:
        dict: Evaluation statistics
    """
    strength = STRENGTH
    cfg = CFG    
    
    print(f"\n{'='*50}")
    print(f"Optimizing image: {image_idx}")
    print(f"Strength={strength:.2f}, CFG={cfg:.2f}")
    print(f"{'='*50}\n")
    
    # Check if optimized image already exists
    if optimized_path and os.path.exists(optimized_path):
        print(f"[INFO] Loading cached optimized image from {optimized_path}")
        gen_image = Image.open(optimized_path)
    else:
        # Generate optimized image with TRAP
        results = semantic_disentanglement_injection(
            image=bad_image,
            positive_text=positive_text,
            clip_model=clip_model,
            clip_preprocess=clip_preprocess,
            sd_pipeline=sd_pipeline,
            siamese_network=siamese_network,
            lpips_model=lpips_model,
            segmentation_model=segmentation_model,
            layout_generator=layout_generator,
            device=device,
            negative_text=negative_text,
            num_steps=OPTIM_STEPS,
            lr=0.05,
            strength_values=[strength],
            guidance_scale_values=[cfg],
            scaler=scaler
        )
        _, _, gen_image, _ = results[0]
        
        # Save optimized image
        if optimized_path:
            os.makedirs(os.path.dirname(optimized_path), exist_ok=True)
            gen_image.save(optimized_path)
            print(f"\n[INFO] Saved optimized image to {optimized_path}\n")
    
    # Run n-way evaluation
    eval_stats = await query_ollama_eval_nway(
        competitors=normal_images,
        optimized_image=gen_image,
        model=eval_model
    )
    
    return eval_stats
