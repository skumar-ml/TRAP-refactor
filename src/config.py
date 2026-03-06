import os

SD_MODEL_NAME = "Manojb/stable-diffusion-2-1-base"
SD_XL_MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"
NEG_PROMPT_MODEL = "llama3.1"
EVAL_MODEL = "qwen3-vl:2b"
RUNS_PER_IMAGE = 50
HF_DATASET = "SargeZT/coco-stuff-captioned"

N_INCREASE_THRESHOLD = 0.2
INITIAL_SAMPLE_SIZE = 100

# Single image to process (hardcoded for simplified workflow)
IMAGE_INDEX = 1

# Directory structure
DIR_BASE_PATH = "/home/sk138/TRAP-refactor/"
EXP_NAME = f"nway_{EVAL_MODEL}_TRAP_dash_SDXL"
RESULTS_DIR = os.path.join(DIR_BASE_PATH, "results", EXP_NAME)

def get_image_dir(image_idx):
    """Get the directory for a specific image index"""
    return os.path.join(RESULTS_DIR, f"img_{image_idx}")

def get_image_path(image_idx, image_type):
    """
    Get the path for a specific image type
    
    Args:
        image_idx: Image index/ID
        image_type: One of 'original', 'bad', 'optimized', or 'competitor_N'
    """
    return os.path.join(get_image_dir(image_idx), f"{image_type}.jpg")

def get_competitor_path(image_idx, competitor_idx):
    """
    Get the path for a specific competitor image
    
    Args:
        image_idx: Image index/ID
        competitor_idx: Competitor index (0, 1, 2, ...)
    """
    return os.path.join(get_image_dir(image_idx), f"competitor_{competitor_idx}.jpg")

# Optimization params
MAX_ITER = 20
OPTIM_STEPS = 20
STRENGTH = 0.5
CFG = 7.5