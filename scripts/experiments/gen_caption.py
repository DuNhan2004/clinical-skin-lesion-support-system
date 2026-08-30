import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

# 1. Path and parameter configuration
BASE_DIR = r"E:\pre-thesis\data\2019\preprocessed_384"
SPLITS = ["train"]

# Change the path to the directory you just downloaded to E drive
MODEL_ID = r"C:\Users\DuNhan\PycharmProjects\ContrastiveModel\models\llava-med-7b"

print("Loading LLaVA-Med model (4-bit compressed version)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(MODEL_ID)

# 4-bit compression config to save max GPU VRAM
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,  # Compute with fp16 to keep speed
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

# Load model
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config if device == "cuda" else None,
    device_map="auto",  # Automatically distribute memory load
    low_cpu_mem_usage=True,
)

print(f"Load successful! Running on device: {device}")


def process_metadata_row(row):
    """
    Process missing metadata and convert to text.
    """
    age = str(row["age_approx"]) if pd.notna(row["age_approx"]) else "unknown age"
    site = (
        str(row["anatom_site_general"])
        if pd.notna(row["anatom_site_general"])
        else "unknown anatomical site"
    )
    sex = str(row["sex"]) if pd.notna(row["sex"]) else "unknown sex"

    return age, site, sex


def generate_caption(image_path, age, site, sex):
    """
    Create prompt and generate caption using LLaVA.
    """
    # Build prompt containing metadata and requesting 25-40 words
    prompt_text = (
        f"USER: <image>\n"
        f"This is a dermoscopic image of a patient. Patient metadata: {age} years old, {sex}, lesion located on the {site}. "
        f"Describe the visual characteristics of this skin lesion strictly in 25 to 40 words in English, integrating the provided metadata smoothly. "
        f"ASSISTANT:"
    )

    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(text=prompt_text, images=image, return_tensors="pt").to(device)

        if device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

        # Generation config
        generate_ids = model.generate(
            **inputs,
            max_new_tokens=60,  # Token limit to control length
            min_new_tokens=25,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
        )

        # Decode results (remove initial prompt part)
        caption = processor.batch_decode(
            generate_ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        return caption
    except Exception as e:
        print(f"\nError processing image {image_path}: {e}")
        return "Error generating caption."


# 2. Loop through Train / Val / Test sets
for split in SPLITS:
    print("\n======================================")
    print(f"Processing set: {split.upper()}")
    print("======================================")

    split_dir = os.path.join(BASE_DIR, split)
    metadata_csv = os.path.join(split_dir, f"{split}_metadata.csv")
    output_csv = os.path.join(split_dir, f"{split}_captions.csv")

    if not os.path.exists(metadata_csv):
        print(f"File {metadata_csv} not found. Skipping set {split}.")
        continue

    # Read metadata
    df = pd.read_csv(metadata_csv)

    captions_data = []

    # Use tqdm to display progress bar
    for index, row in tqdm(df.iterrows(), total=len(df), desc=f"Generating caption for {split}"):
        image_id = row["image"]
        image_path = os.path.join(split_dir, f"{image_id}.jpg")

        # Check if image exists
        if not os.path.exists(image_path):
            print(f"Warning: Image {image_path} not found. Skipping.")
            continue

        # Get metadata
        age, site, sex = process_metadata_row(row)

        # Generate caption
        caption = generate_caption(image_path, age, site, sex)

        # Save results
        captions_data.append({"image_id": image_id, "caption": caption})

    # 3. Save results to new CSV file
    if captions_data:
        out_df = pd.DataFrame(captions_data)
        out_df.to_csv(output_csv, index=False, encoding="utf-8")
        print(f"Successfully saved {len(out_df)} captions to: {output_csv}")
