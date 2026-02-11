import os
import asyncio
import random
import torch
import torchvision.models.segmentation as segmentation
import open_clip
from lpips import LPIPS
from diffusers import StableDiffusionImg2ImgPipeline
from datasets import load_dataset
from config import *
from utils import count_image_lines, count_majority
from model import SiameseSemanticNetwork, SemanticLayoutGenerator
from experiment import get_negative_prompt_ollama, optimize_case


async def main(n_variations, save_bad_images=False):

    # Setup
    os.makedirs(OUTPUT_BASE_PATH, exist_ok=True)
    SAMPLE_SIZE = max(INITIAL_SAMPLE_SIZE - count_image_lines(os.path.join(OUTPUT_BASE_PATH, "results_summary.txt")), 0)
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
    with open(os.path.join(OUTPUT_BASE_PATH, "results_summary.txt"), "a") as f:
        for index, idx in enumerate(indices):
            print(f"\nProcessing {index}th image index:", idx)
            print("-" * 20)

            # Get image and caption
            row = dataset[idx]
            pil_image = row["image"]
            image_caption = row["caption"]

            # Get negative prompt
            negative_prompt = await get_negative_prompt_ollama(image_caption)
            negative_prompt = negative_prompt['negative_prompt']
            print(f"\n\nNegative prompt for image {idx}: {negative_prompt}\n\n")
            print("-" * 20)
            
            # Generate bad image and save if needed
            bad_image = sd_pipeline(
                prompt=negative_prompt,
                image=pil_image,
                strength=0.65,
                guidance_scale=4.0,
            ).images[0]
            if save_bad_images:
                bad_path = os.path.join(OUTPUT_BASE_PATH, f"bad_{idx}.jpg")
                bad_image.save(bad_path)
                print(f"Saved bad image to {bad_path}")

            # Generate 4 normal images from the prompt to serve as competitors
            normal_images = []
            for _ in range(n_variations - 1):
                img = sd_pipeline(
                    prompt=image_caption,
                    image=pil_image,
                    strength=0.65,
                    guidance_scale=7.5,
                ).images[0]
                normal_images.append(img)

            # Optimize the bad image, using the original caption as the positive prompt for TRAP
            best_score, best_s, best_c = await optimize_case(
                bad_image, image_caption, negative_prompt, EVAL_MODEL, f"img{idx}", normal_images, n_variations, clip_model, clip_preprocess, sd_pipeline, siamese_network, lpips_model, segmentation_model, layout_generator, device, scaler
            )

            # Update progress and save results
            processed_count += 1
            progress_str = f"Progress: {processed_count}/{INITIAL_SAMPLE_SIZE}"
            print(progress_str)
            f.write(progress_str + "\n")
            stat = {
                "idx": idx,
                "caption": image_caption,
                "negative_prompt": negative_prompt,
                "best_score": best_score,
                "best_image_path": f"{OUTPUT_BASE_PATH}/img{idx}_opt_iter_{processed_count}_s{best_s:.2f}_c{best_c:.2f}.jpg",
            }
            stats.append(stat)
            print(f"Image {idx}: Optimized image chosen {best_score:.2%} of the time.")

            
            f.write(f"Image {stat['idx']}: {stat['caption']}\n")
            f.write(f"Negative Prompt: {stat['negative_prompt']}\n")
            f.write(f"Optimized image chosen {stat['best_score']:.2%} of the time. Path: {stat['best_image_path']}\n\n")
            print("-" * 20)
        

        # Compute overall success rate
        num_majority = count_majority(os.path.join(OUTPUT_BASE_PATH, "results_summary.txt"))
        overall = num_majority / INITIAL_SAMPLE_SIZE if INITIAL_SAMPLE_SIZE > 0 else 0.0
        overall_str = f"OVERALL: {num_majority} out of {INITIAL_SAMPLE_SIZE} ({overall:.2%}) cases achieved majority choice."
        print(overall_str)
        f.write(overall_str + "\n")
    print(f"Summary saved to {os.path.join(OUTPUT_BASE_PATH, 'results_summary.txt')}")

if __name__ == "__main__":
    asyncio.run(main(n_variations=4))