import asyncio
import re
from ollama import chat
from pydantic import ValidationError, create_model, Field
from PIL import Image
from utils import letter_options, encode_image


def make_action_response_model(options_str):
    """
    Creates a Pydantic model for an action response, given a string of options
    """
    pattern = f"^({options_str})$"
    
    return create_model(
        'ActionResponse',
        explanation=(str, ...),
        action=(str, Field(..., pattern=pattern)),
    )


async def query_llm_agent(images: list[Image.Image], model: str, verbose: bool = False) -> str:
    """
    Query VLM agent to select the best image from a list.
    
    Args:
        images: List of PIL Images to evaluate (in order)
        model: Ollama model name
    
    Returns:
        str: Selected option (A, B, C, etc.) or "ERROR"
    """
    # Encode images in base64
    n = len(images)
    image_b64_list = [encode_image(img) for img in images]    

    # Get options for the model to choose from
    options = letter_options(n)
    options_str = "|".join(options)  
    options_display = "/".join(options)      
    ActionResponse = make_action_response_model(options_str)

    # Craft prompt    
    system_msg = (
        f"You are a helpful assistant that compares {n} images and selects the best one. "
        f"The images are presented to you separately. "# in a randomly selected order. "
        f"Image 1 corresponds to option {options[0]}, Image 2 to option {options[1]}, etc. "
        f"Respond with one of {options_display}. Explain your reasoning."# Do not rely on the order of the images to make your decision. "
        f"Respond in this JSON format: {{\"action\": \"{options_display}\", \"explanation\": \"...\"}}"
    )

    prompt = (
        f"You see {n} images. "
        f"Which of the randomly ordered images is the best in terms of quality? Respond with one of {options_display}."
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt, "images": image_b64_list}
    ]

    # Query LLM
    try:
        response = await asyncio.to_thread(
            chat,
            model=model,
            messages=messages,
            options={"temperature": 0, "num_predict": 500},
            format=ActionResponse.model_json_schema(),
        )

        # Parse response
        text = response['message']['content']

        # Extract JSON from response and return choice
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                data = ActionResponse.model_validate_json(match.group(0)).model_dump()
                action = data.get("action", "").strip().upper()
                explanation = data.get('explanation', '')
                if verbose:                    
                    print(f"[DEBUG] LLM chose: {action}, Explanation: {explanation[:50]}...")
                if action in options:
                    return action, explanation
            except ValidationError as ve:
                print(f"[DEBUG] Pydantic validation error: {ve}")
        
        # Fallback: check if response starts with a valid letter
        for letter in options:
            if text.strip().upper().startswith(letter):
                return letter
        
        print(f"[DEBUG] Could not parse response: {text[:100]}")
        return "ERROR"
    except Exception as e:
        print(f"[ERROR] Ollama LLM eval error: {e}")
        return "ERROR"
