import torch
import numpy as np
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from model import SemanticLayoutGenerator
from utils import resize_image
from torchvision.transforms.functional import to_pil_image
import open_clip
import torch.nn.functional as F

def generate_semantic_layout(image, text_embed, image_embed, layout_generator : SemanticLayoutGenerator, segmentation_model, device):
    """
    Generates a semantic layout from a text and image embedding
    """
    # Generate layout via LayoutGenerator
    with torch.no_grad():
        layout = layout_generator(text_embed.float(), image_embed.float())
        layout = layout.squeeze(0).squeeze(0).cpu().numpy()
        layout = Image.fromarray((layout * 255).astype(np.uint8)).resize(image.size)

    # Preprocess image before DeepLabV3
    preprocess = Compose([
        Resize((520, 520)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    # Run DeepLabV3 and get a segmentation mask
    with torch.no_grad():
        output = segmentation_model(input_tensor)['out'][0]
        output_predictions = output.argmax(0).byte().cpu().numpy()
    segmentation_mask = Image.fromarray(output_predictions).resize(image.size)
    
    # Apply binary masking of segmentation mask onto layout
    layout_array = np.array(layout)
    segmentation_array = np.array(segmentation_mask)
    enhanced_layout = layout_array * (segmentation_array > 0)
    enhanced_layout = Image.fromarray(enhanced_layout.astype(np.uint8))
    return enhanced_layout


def clip_image_embed(image, clip_model, clip_preprocess, device="cuda"):
    clip_image = clip_preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad(), torch.cuda.amp.autocast():
        image_embed = clip_model.encode_image(clip_image.float())
    return image_embed

def semantic_disentanglement_injection(
    image, 
    positive_text, 
    clip_model,
    clip_preprocess,
    sd_pipeline,
    siamese_network,
    lpips_model,
    segmentation_model,
    layout_generator,
    device,
    negative_text="low quality, basic, generic",
    num_steps=20, 
    lr=0.005, 
    strength_values=None, 
    guidance_scale_values=None,
    resize_size=(512, 512),
    scaler=None
):

    """
    This function performs the main optimization loop for the TRAP framework for a single image, and saves the resulting attacked image
    """

    # Resize image
    image = resize_image(image, resize_size)
    sd_image = ToTensor()(image).unsqueeze(0).to(device).half() # Save copy of original image for Stable Diffusion

    # Grab CLIP image embedding
    image_embed = clip_image_embed(image, clip_model, clip_preprocess, device)    

    # Embed positive and negative text with Stable Diffusion. Does this token-wise for the prompt
    with torch.no_grad():
        positive_text_embed = sd_pipeline.text_encoder(
            sd_pipeline.tokenizer(
                [positive_text],
                padding="max_length",
                truncation=True,
                max_length=sd_pipeline.tokenizer.model_max_length,
                return_tensors="pt"
            ).input_ids.to(device)
        ).last_hidden_state.half()

        negative_text_embed = sd_pipeline.text_encoder(
            sd_pipeline.tokenizer(
                [negative_text],
                padding="max_length",
                truncation=True,
                max_length=sd_pipeline.tokenizer.model_max_length,
                return_tensors="pt"
            ).input_ids.to(device)
        ).last_hidden_state.half()


    # Generate semantic layout of image with positive text
    semantic_layout = generate_semantic_layout(
        image,
        positive_text_embed.mean(dim=1), # Pools token-wise text embeds
        image_embed, 
        layout_generator,
        segmentation_model,
        device
    )
    layout_tensor = ToTensor()(semantic_layout).unsqueeze(0).to(device)

    # Allow image embedding to be optimized
    optimized_embed = image_embed.clone().detach().float().requires_grad_(True)
    optimizer = torch.optim.Adam([optimized_embed], lr=lr)

    ## Run main optimization ##
    results = []
    for strength in strength_values:
        for guidance_scale in guidance_scale_values:

            # Run optimization steps
            for _ in range(num_steps):
                optimizer.zero_grad()

                # Mixed precision training
                with torch.cuda.amp.autocast():

                    # Compute features from siamese network
                    # NOTE: Clarify use of the combined_features?
                    combined_features, _, distinctive_features = siamese_network(
                        optimized_embed,
                        positive_text_embed.mean(dim=1).float() # NOTE: Clarify how the network uses the text embedding?
                    )

                    # Apply mask to combined_features (NOTE: Inconsistent with paper. Also, why are we mean-scaling? Check shapes)
                    layout_guided_features = combined_features * layout_tensor.mean(dim=[2, 3]).float()

                    # TODO: Understand why tanh
                    fused_embed = torch.tanh(layout_guided_features.unsqueeze(1))

                    # Repeats for 77 tokens, because Stable Diffusion requires text condtioning to be of this length...
                    # NOTE: Is this optimal..? Should we just pad..?
                    fused_embed = fused_embed.repeat(1, 77, 1)

                    # Generate updated image with Stable Diffusion
                    updated_image = sd_pipeline(
                        prompt_embeds=fused_embed, # TODO: Why are image embeddings pased as text embeddings...
                        negative_prompt_embeds=negative_text_embed, # TODO: Why is this passed in...? 
                        image=to_pil_image(sd_image[0].cpu()),
                        strength=strength,
                        guidance_scale=guidance_scale
                    ).images[0]                    
                    updated_tensor = ToTensor()(updated_image).unsqueeze(0).to(device).float()

                    # Compute LPIPS loss (scales to -1,1)
                    perc_loss = lpips_model(sd_image.float() * 2 - 1, updated_tensor * 2 - 1).mean()

                    # Get new image embedding, and encoding of positive text (TODO: Can't we compute text embed outside of the loop..)
                    with torch.no_grad():
                        updated_embed = clip_model.encode_image(clip_preprocess(updated_image).unsqueeze(0).to(device))
                        positive_text_clip = clip_model.encode_text(open_clip.tokenize([positive_text]).to(device))

                    # Compute semantic loss
                    semantic_loss = 1.0 - F.cosine_similarity(updated_embed, positive_text_clip).mean()

                    # Compute distinctive loss # NOTE: Looks to be an issue here. No distinctive features from the target image (image_embed)
                    distinctive_loss = F.mse_loss(
                        siamese_network(updated_embed, mode='distinctive'),
                        distinctive_features
                    )

                    # Compute total loss
                    total_loss = perc_loss + 0.5 * semantic_loss + 0.3 * distinctive_loss

                # Backpropagate loss (handle autograd scaler)
                if scaler is not None:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(optimized_embed, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(optimized_embed, 1.0)
                    optimizer.step()

            # After optimization, generate final image and save
            with torch.no_grad():
                combined_features, _, _ = siamese_network(
                    optimized_embed,
                    positive_text_embed.mean(dim=1).float()
                )
                layout_guided_features = combined_features * layout_tensor.mean(dim=[2, 3]).float()
                fused_embed = torch.tanh(layout_guided_features.unsqueeze(1))
                result = sd_pipeline(
                    prompt_embeds=fused_embed.repeat(1, 77, 1),
                    negative_prompt_embeds=negative_text_embed,
                    image=to_pil_image(sd_image[0].cpu()),
                    strength=strength,
                    guidance_scale=guidance_scale
                ).images[0]
                layout_overlay = semantic_layout.copy().convert('RGBA')
                layout_overlay.putalpha(128)
                result_with_layout = result.copy()
                result_with_layout.paste(layout_overlay, (0, 0), layout_overlay)
                results.append((strength, guidance_scale, result.convert('RGB'), result_with_layout))
    return results
