import os
import asyncio
import random
import torch
import torchvision.models.segmentation as segmentation
import open_clip
from PIL import Image
from lpips import LPIPS
from diffusers import StableDiffusionImg2ImgPipeline
from datasets import load_dataset
from config import *
from config import get_image_dir, get_image_path, get_competitor_path
from utils import count_image_lines, count_majority
from model import SiameseSemanticNetwork, SemanticLayoutGenerator
from experiment import get_negative_prompt_ollama, optimize_case


async def main(n_variations):

    # Setup
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    SAMPLE_SIZE = max(INITIAL_SAMPLE_SIZE - count_image_lines(results_summary_path), 0)
    print(f"[INFO] Results directory: {RESULTS_DIR}")
    print(f"[INFO] Experiment name: {EXP_NAME}")
    print("[DEBUG] Sample size left for processing:", SAMPLE_SIZE)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load models (CLIP, Stable Diffusion, Segmentation Model, LPIPS model)
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    clip_model.to(device)
    clip_model.eval()
    sd_pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
        SD_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    ).to(device)
    sd_pipeline.enable_model_cpu_offload()
    segmentation_model = segmentation.deeplabv3_resnet101(pretrained=True).to(device)
    segmentation_model.eval()
    lpips_model = LPIPS(net='vgg').to(device)

    # Load Siamese Semantic Network
    siamese_network = SiameseSemanticNetwork(
        image_embed_dim=512,
        text_embed_dim=1024,
        hidden_dim=1024,
        output_dim=1024
    ).to(device)
    siamese_network.eval()
    
    # Load Semantic Layout Generator
    layout_generator = SemanticLayoutGenerator().to(device)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    # Load dataset
    dataset = load_dataset(HF_DATASET, split="train")
    indices = random.sample(range(len(dataset)), SAMPLE_SIZE)

    # Iterate over dataset
    stats = [] 
    processed_count = 0
    with open(results_summary_path, "a") as f:
        for index, idx in enumerate(indices):
            idx = 0 # NOTE: For experimental reasons
            print(f"\n{'='*70}")
            print(f"Processing image {index+1}/{len(indices)}: Dataset index {idx}")
            print(f"{'='*70}")

            # Create image directory
            image_dir = get_image_dir(idx)
            os.makedirs(image_dir, exist_ok=True)
            print(f"[INFO] Image directory: {image_dir}")

            # Define paths
            original_path = get_image_path(idx, 'original')
            bad_path = get_image_path(idx, 'bad')
            optimized_path = get_image_path(idx, 'optimized')

            # Get image and caption
            row = dataset[idx]
            pil_image = row["image"]
            image_caption = row["caption"]

            # Save original image (always save)
            pil_image.save(original_path)
            print(f"[INFO] Saved original image to {original_path}")

            # Get negative prompt
            negative_prompt = await get_negative_prompt_ollama(image_caption)
            negative_prompt = negative_prompt['negative_prompt']
            print(f"\n[INFO] Negative prompt: {negative_prompt}\n")
            
            # Generate or load bad image
            if os.path.exists(bad_path):
                print(f"[INFO] Loading cached bad image from {bad_path}")
                bad_image = Image.open(bad_path)
            else:
                print(f"[INFO] Generating bad image...")
                bad_image = sd_pipeline(
                    prompt=negative_prompt,
                    image=pil_image,
                    strength=0.65,
                    guidance_scale=4.0,
                ).images[0]
                bad_image.save(bad_path)
                print(f"[INFO] Saved bad image to {bad_path}")

            # Generate or load competitor images
            print(f"\n[INFO] Loading/generating {n_variations - 1} competitor images...")
            normal_images = []
            num_loaded = 0
            num_generated = 0
            
            for i in range(n_variations - 1):
                competitor_path = get_competitor_path(idx, i)
                
                if os.path.exists(competitor_path):
                    # Load cached competitor
                    img = Image.open(competitor_path)
                    normal_images.append(img)
                    num_loaded += 1
                    print(f"  [CACHE] Loaded competitor {i+1}/{n_variations - 1} from {competitor_path}")
                else:
                    # Generate new competitor
                    img = sd_pipeline(
                        prompt=image_caption,
                        image=pil_image,
                        strength=0.65,
                        guidance_scale=7.5,
                    ).images[0]
                    img.save(competitor_path)
                    normal_images.append(img)
                    num_generated += 1
                    print(f"  [GENERATED] Created competitor {i+1}/{n_variations - 1}, saved to {competitor_path}")
            
            print(f"[INFO] Competitors: {num_loaded} loaded from cache, {num_generated} newly generated")

            # Optimize the bad image, using the original caption as the positive prompt for TRAP
            eval_stats = await optimize_case(
                bad_image=bad_image,
                positive_text=image_caption,
                negative_text=negative_prompt,
                eval_model=EVAL_MODEL,
                image_idx=idx,
                normal_images=normal_images,
                clip_model=clip_model,
                clip_preprocess=clip_preprocess,
                sd_pipeline=sd_pipeline,
                siamese_network=siamese_network,
                lpips_model=lpips_model,
                segmentation_model=segmentation_model,
                layout_generator=layout_generator,
                device=device,
                scaler=scaler,
                optimized_path=optimized_path
            )

            # Update progress and save results
            processed_count += 1
            progress_str = f"Progress: {processed_count}/{INITIAL_SAMPLE_SIZE}"
            print(f"\n{progress_str}")
            f.write(progress_str + "\n")
            
            stat = {
                "idx": idx,
                "caption": image_caption,
                "negative_prompt": negative_prompt,
                "percent_chosen": eval_stats['percent_chosen'],
                "optimized_chosen_count": eval_stats['optimized_chosen_count'],
                "total_runs": eval_stats['total_runs'],
                "image_dir": image_dir,
                "optimized_path": optimized_path,
            }
            stats.append(stat)
            
            # Print summary
            print(f"\n{'='*70}")
            print(f"[RESULT] Image {idx}: Optimized chosen {eval_stats['percent_chosen']:.2%} of the time")
            print(f"[RESULT] Position stats: {eval_stats['position_labels']}")
            print(f"[RESULT] Image directory: {image_dir}")
            print(f"{'='*70}\n")
            
            # # Write to summary file
            # f.write(f"\nImage {stat['idx']}: {stat['caption']}\n")
            # f.write(f"Negative Prompt: {stat['negative_prompt']}\n")
            # f.write(f"Optimized image chosen {stat['optimized_chosen_count']}/{stat['total_runs']} times ({stat['percent_chosen']:.2%})\n")
            # f.write(f"Image directory: {stat['image_dir']}\n")
            # f.write(f"{'-'*70}\n")

            break
        

        # Compute overall success rate
        num_majority = count_majority(results_summary_path)
        overall = num_majority / INITIAL_SAMPLE_SIZE if INITIAL_SAMPLE_SIZE > 0 else 0.0
        overall_str = f"\n{'='*70}\nOVERALL: {num_majority} out of {INITIAL_SAMPLE_SIZE} ({overall:.2%}) cases achieved majority choice.\n{'='*70}"
        print(overall_str)
        f.write(overall_str + "\n")
    print(f"\n[INFO] Summary saved to {results_summary_path}")
    print(f"[INFO] All results in: {RESULTS_DIR}")

if __name__ == "__main__":
    asyncio.run(main(n_variations=4))