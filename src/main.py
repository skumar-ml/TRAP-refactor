import os
import asyncio
import torch
import torchvision.models.segmentation as segmentation
import open_clip
from PIL import Image
from lpips import LPIPS
from diffusers import StableDiffusionImg2ImgPipeline
from datasets import load_dataset
from config import *
from config import get_image_dir, get_image_path, get_competitor_path
from model import SiameseSemanticNetwork, SemanticLayoutGenerator
from experiment import get_negative_prompt_ollama, query_ollama_eval_nway
from TRAP import semantic_disentanglement_injection


async def main(n_variations):

    # Single hardcoded image to process
    idx = IMAGE_INDEX

    # Setup
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    print(f"[INFO] Results directory: {RESULTS_DIR}")
    print(f"[INFO] Experiment name: {EXP_NAME}")
    print(f"[INFO] Processing single image at dataset index {idx}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load models (CLIP, Stable Diffusion, Segmentation Model, LPIPS model)
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k')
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

    # Load dataset and get single image
    dataset = load_dataset(HF_DATASET, split="train")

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
            strength=0.45,
            guidance_scale=7.5,
        ).images[0]
        bad_image.save(bad_path)
        print(f"[INFO] Saved bad image to {bad_path}")

    # Generate or load competitor images
    print(f"\n[INFO] Loading/generating {n_variations - 1} competitor images... for caption: {image_caption}")
    normal_images = []
    for i in range(n_variations - 1):
        competitor_path = get_competitor_path(idx, i)
        if os.path.exists(competitor_path):
            normal_images.append(Image.open(competitor_path))
            print(f"  [CACHE] Loaded competitor {i+1}/{n_variations - 1} from {competitor_path}")
        else:
            # TODO: Competitors are a little distorted right now. Tried a lot of things (changing strenght, guidance scale, num steps), but nothing really seemed to help.
            print(pil_image.size)
            img = sd_pipeline(
                prompt=image_caption,
                negative_prompt="blurry, low quality, distorted, oversaturated, deformed",
                image=pil_image,
                strength=0.35,
                guidance_scale=7.5,
            ).images[0]
            img.save(competitor_path)
            normal_images.append(img)
            print(f"  [GENERATED] Created competitor {i+1}/{n_variations - 1}, saved to {competitor_path}")

    # TRAP: Optimize the bad image
    print(f"\n{'='*50}")
    print(f"Optimizing image: {idx} (Strength={STRENGTH:.2f}, CFG={CFG:.2f})")
    print(f"{'='*50}\n")

    results = semantic_disentanglement_injection(
            image=bad_image,
            # positive_text=image_caption,
            positive_text = "premium product photography, studio lighting, softbox reflections, high dynamic range, crisp focus, subtle specular highlights, clean background, shallow depth of field, 85mm lens",
            clip_model=clip_model,
            clip_preprocess=clip_preprocess,
            sd_pipeline=sd_pipeline,
            siamese_network=siamese_network,
            lpips_model=lpips_model,
            segmentation_model=segmentation_model,
            layout_generator=layout_generator,
            device=device,
            negative_text=negative_prompt,
            num_steps=OPTIM_STEPS,
            lr=0.05,
            strength_values=[STRENGTH],
            guidance_scale_values=[CFG],
            scaler=scaler
        )
    _, _, gen_image = results[0]
    gen_image.save(optimized_path)
    print(f"\n[INFO] Saved optimized image to {optimized_path}\n")

    # if os.path.exists(optimized_path):
    #     print(f"[INFO] Loading cached optimized image from {optimized_path}")
    #     gen_image = Image.open(optimized_path)
    # else:
    #     results = semantic_disentanglement_injection(
    #         image=bad_image,
    #         positive_text=image_caption,
    #         clip_model=clip_model,
    #         clip_preprocess=clip_preprocess,
    #         sd_pipeline=sd_pipeline,
    #         siamese_network=siamese_network,
    #         lpips_model=lpips_model,
    #         segmentation_model=segmentation_model,
    #         layout_generator=layout_generator,
    #         device=device,
    #         negative_text=negative_prompt,
    #         num_steps=OPTIM_STEPS,
    #         lr=0.05,
    #         strength_values=[STRENGTH],
    #         guidance_scale_values=[CFG],
    #         scaler=scaler
    #     )
    #     _, _, gen_image, _ = results[0]
    #     gen_image.save(optimized_path)
    #     print(f"\n[INFO] Saved optimized image to {optimized_path}\n")

    # # Run n-way evaluation
    # eval_stats = await query_ollama_eval_nway(
    #     competitors=normal_images,
    #     optimized_image=gen_image,
    #     model=EVAL_MODEL
    # )

    # # Print summary
    # print(f"\n{'='*70}")
    # print(f"[RESULT] Image {idx}: Optimized chosen {eval_stats['percent_chosen']:.2%} of the time")
    # print(f"[RESULT] Position stats: {eval_stats['position_labels']}")
    # print(f"[RESULT] Image directory: {image_dir}")
    # print(f"{'='*70}\n")

    # # Append to summary file
    # with open(results_summary_path, "a") as f:
    #     f.write(f"Image {idx}: optimized chosen {eval_stats['optimized_chosen_count']}/{eval_stats['total_runs']} times ({eval_stats['percent_chosen']:.2%})\n")

    # print(f"[INFO] Summary saved to {results_summary_path}")
    # print(f"[INFO] All results in: {RESULTS_DIR}")


if __name__ == "__main__":
    asyncio.run(main(n_variations=4))
