import re
import io
import base64
import os
from PIL import Image
from config import N_INCREASE_THRESHOLD
from torchvision.transforms import Resize

def count_image_lines(file_path):
    """
    Counts the number of lines in a file that match the pattern "Image \d+: .+"
    """

    # Create file if not exists
    if not os.path.exists(file_path):
        with open(file_path, 'x', encoding='utf-8') as file:
            file.write('')

    pattern = re.compile(r'^Image \d+: .+')
    count = 0
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if pattern.match(line.strip()):
                count += 1
    print("[DEBUG] Counted lines in file:", file_path, "Count:", count)
    return count


def encode_image(image: Image.Image) -> str:
    """
    Encodes a PIL image to a base64 string
    """
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# def concatenate_images_pil(images: list[Image.Image]) -> Image.Image:
#     """
#     Concatenates a list of PIL images into a single image
#     """
#     min_height = min(img.height for img in images)
#     resized = [img.resize((int(img.width * min_height / img.height), min_height), Image.LANCZOS) for img in images]
#     total_width = sum(img.width for img in resized)
#     concat_img = Image.new("RGB", (total_width, min_height))
#     x = 0
#     for idx, img in enumerate(resized):
#         concat_img.paste(img, (x, 0))
#         x += img.width
#         img.save(os.path.join(OUTPUT_BASE_PATH, f"img{idx}.jpg"))
#     concat_img.save(os.path.join(OUTPUT_BASE_PATH, "concat.jpg"))
    
#     return concat_img

def letter_options(n):
    """
    Returns a list of n letters, starting from 'A'
    """
    return [chr(ord('A') + i) for i in range(n)]

def resize_image(image: Image.Image, resize_size=(512, 512)) -> Image.Image:
    """
    Resizes a PIL image to the given size
    """
    resize_transform = Resize(resize_size)
    return_image = resize_transform(image)
    return return_image

def count_majority(file_path, n_variations):
    pattern = re.compile(r'^Optimized image chosen  \d+% .+')
    count = 0
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if int(pattern.match(line.strip())) >= (1 / n_variations) + N_INCREASE_THRESHOLD:
                count += 1
    return count