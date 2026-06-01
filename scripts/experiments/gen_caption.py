import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import os
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig

# 1. Cấu hình đường dẫn và tham số
BASE_DIR = r"E:\pre-thesis\data\2019\preprocessed_384"
SPLITS = ["train"]

# Đổi đường dẫn thành thư mục bạn vừa tải về ổ E
MODEL_ID = r"C:\Users\DuNhan\PycharmProjects\ContrastiveModel\models\llava-med-7b"

print("Đang tải mô hình LLaVA-Med (Phiên bản nén 4-bit)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(MODEL_ID)

# Cấu hình nén 4-bit để tiết kiệm GPU VRAM tối đa
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16, # Tính toán bằng fp16 để giữ tốc độ
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

# Tải mô hình
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config if device == "cuda" else None,
    device_map="auto", # Tự động chia tải bộ nhớ
    low_cpu_mem_usage=True
)

print(f"Tải thành công! Đang chạy trên thiết bị: {device}")


def process_metadata_row(row):
    """
    Xử lý metadata bị khuyết và chuyển thành text.
    """
    age = str(row['age_approx']) if pd.notna(row['age_approx']) else "unknown age"
    site = str(row['anatom_site_general']) if pd.notna(row['anatom_site_general']) else "unknown anatomical site"
    sex = str(row['sex']) if pd.notna(row['sex']) else "unknown sex"

    return age, site, sex


def generate_caption(image_path, age, site, sex):
    """
    Tạo prompt và sinh caption bằng LLaVA.
    """
    # Xây dựng prompt chứa metadata và yêu cầu sinh 25-40 từ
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

        # Cấu hình thế hệ (Generation config)
        generate_ids = model.generate(
            **inputs,
            max_new_tokens=60,  # Giới hạn token để kiểm soát độ dài
            min_new_tokens=25,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2
        )

        # Decode kết quả (bỏ phần prompt ban đầu)
        caption = processor.batch_decode(
            generate_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        return caption
    except Exception as e:
        print(f"\nLỗi khi xử lý ảnh {image_path}: {e}")
        return "Error generating caption."


# 2. Vòng lặp chạy qua các tập Train / Val / Test
for split in SPLITS:
    print(f"\n======================================")
    print(f"Đang xử lý tập: {split.upper()}")
    print(f"======================================")

    split_dir = os.path.join(BASE_DIR, split)
    metadata_csv = os.path.join(split_dir, f"{split}_metadata.csv")
    output_csv = os.path.join(split_dir, f"{split}_captions.csv")

    if not os.path.exists(metadata_csv):
        print(f"Không tìm thấy file {metadata_csv}. Bỏ qua tập {split}.")
        continue

    # Đọc metadata
    df = pd.read_csv(metadata_csv)

    captions_data = []

    # Sử dụng tqdm để hiển thị thanh tiến trình
    for index, row in tqdm(df.iterrows(), total=len(df), desc=f"Sinh caption cho {split}"):
        image_id = row['image']
        image_path = os.path.join(split_dir, f"{image_id}.jpg")

        # Kiểm tra ảnh tồn tại không
        if not os.path.exists(image_path):
            print(f"Cảnh báo: Không tìm thấy ảnh {image_path}. Bỏ qua.")
            continue

        # Lấy metadata
        age, site, sex = process_metadata_row(row)

        # Sinh caption
        caption = generate_caption(image_path, age, site, sex)

        # Lưu kết quả
        captions_data.append({
            "image_id": image_id,
            "caption": caption
        })

    # 3. Lưu kết quả ra file CSV mới
    if captions_data:
        out_df = pd.DataFrame(captions_data)
        out_df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f"Đã lưu thành công {len(out_df)} captions vào: {output_csv}")