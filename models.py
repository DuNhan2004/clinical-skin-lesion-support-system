import torch
import timm
import torch.nn as nn
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
import numpy as np
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model

class Baseline1_Standard(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class Baseline2_MetricLearning(nn.Module):
    def __init__(self, num_classes=9, feat_dim=1024):
        super().__init__()
        self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)

        # Get the input size of the last Linear layer (1024)
        in_features = self.backbone.classifier[2].in_features

        # ONLY replace the last Linear layer with Identity (Keep LayerNorm and Flatten)
        self.backbone.classifier[2] = nn.Identity()

        # Projection Head: Compress/Shape the Feature Vector
        self.feature_head = nn.Sequential(
            nn.Linear(in_features, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU()
        )

        # Classification Head (Used for the Cross-Entropy branch)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        # Return features_raw as 1D vector: [Batch, 1024]
        features_raw = self.backbone(x)

        features = self.feature_head(features_raw)  # Feature Vector: [Batch, 1024]
        logits = self.classifier(features)  # Logits: [Batch, 8]
        return features, logits


class Proposed_VisionLanguage(nn.Module):
    def __init__(self, embed_dim=512, queue_size=512):
        super().__init__()
        # 1. Image Encoder: ConvNeXt
        self.image_backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        in_features = self.image_backbone.classifier[2].in_features
        self.image_backbone.classifier[2] = nn.Identity()  # Bỏ classification head

        self.image_proj = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )

        # 2. Text Encoder: PubMedBERT
        model_name = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Enable use_safetensors to avoid CVE security issues
        text_model = AutoModel.from_pretrained(model_name, use_safetensors=True)

        for param in text_model.parameters():
            param.requires_grad = False

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["query", "value"],
            lora_dropout=0.1,
            bias="none",
            modules_to_save=[]
        )
        self.text_backbone = get_peft_model(text_model, lora_config)

        self.text_proj = nn.Sequential(
            nn.Linear(self.text_backbone.config.hidden_size, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # ==========================================
        # MEMORY BANK (CROSS-BATCH QUEUE)
        # ==========================================
        self.queue_size = queue_size

        # Initialize Queue with random vectors
        self.register_buffer("image_queue", torch.randn(embed_dim, queue_size))
        self.register_buffer("text_queue", torch.randn(embed_dim, queue_size))

        # L2 normalization for vectors at initialization
        self.image_queue = F.normalize(self.image_queue, dim=0)
        self.text_queue = F.normalize(self.text_queue, dim=0)

        # Pointer tracking the Queue's circular position
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def encode_image(self, image):
        features = self.image_backbone(image)
        return self.image_proj(features)

    def encode_text(self, text_list, device):
        inputs = self.tokenizer(
            text_list, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        outputs = self.text_backbone(**inputs)
        cls_repr = outputs.last_hidden_state[:, 0, :]
        return self.text_proj(cls_repr)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, img_embeds, text_embeds):
        """Update queue: Push new vectors in, pop old vectors out"""
        batch_size = img_embeds.shape[0]
        ptr = int(self.queue_ptr)

        # Prevent index out of bounds (when last batch is incomplete)
        if ptr + batch_size > self.queue_size:
            batch_size = self.queue_size - ptr
            img_embeds = img_embeds[:batch_size]
            text_embeds = text_embeds[:batch_size]

        # Replace data
        self.image_queue[:, ptr:ptr + batch_size] = img_embeds.t()
        self.text_queue[:, ptr:ptr + batch_size] = text_embeds.t()

        # Rotate pointer
        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr

    def forward(self, image, text_list, device):
        # 1. Extract features of the current batch
        img_embeds = self.encode_image(image)
        text_embeds = self.encode_text(text_list, device)

        img_embeds = F.normalize(img_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        # If in Training mode
        if self.training:
            # 2. Get static vectors from queue
            past_img_embeds = self.image_queue.clone().detach()
            past_text_embeds = self.text_queue.clone().detach()

            # 3. Concatenate: Current batch first, Queue second
            # Size becomes: [batch_size + queue_size, embed_dim]
            img_all = torch.cat([img_embeds, past_img_embeds.t()], dim=0)
            text_all = torch.cat([text_embeds, past_text_embeds.t()], dim=0)

            # 4. Calculate giant Logits matrix
            logit_scale = self.logit_scale.exp()
            logits_per_image = logit_scale * img_embeds @ text_all.t()
            logits_per_text = logit_scale * text_embeds @ img_all.t()

            # 5. Update queue
            self._dequeue_and_enqueue(img_embeds, text_embeds)

            return logits_per_image, logits_per_text

        # If in Inference mode (Val/Test)
        else:
            logit_scale = self.logit_scale.exp()
            logits_per_image = logit_scale * img_embeds @ text_embeds.t()
            logits_per_text = logits_per_image.t()
            return logits_per_image, logits_per_text

class ViT_ViM(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        # Load the self-supervised DINO weights
        self.backbone = timm.create_model(
            'vit_base_patch16_224.dino',
            pretrained=True,
            num_classes=num_classes
        )

    def forward(self, x):
        # Extract features (pre-logits)
        features = self.backbone.forward_features(x)
        features = self.backbone.forward_head(features, pre_logits=True)

        # Pass through the final classifier
        logits = self.backbone.get_classifier()(features)

        return logits, features


class ViT_384_ViM(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        # Load the 384x384 resolution ViT Base model
        self.backbone = timm.create_model(
            'vit_base_patch16_384',
            pretrained=True,
            num_classes=num_classes
        )

    def forward(self, x):
        # Extract features (pre-logits)
        features = self.backbone.forward_features(x)
        features = self.backbone.forward_head(features, pre_logits=True)

        # Pass through the final classifier
        logits = self.backbone.get_classifier()(features)

        return logits, features


class ViT_384_CrossAtt_ViM(nn.Module):
    def __init__(self, num_classes=9, shallow_layer=3, deep_layer=10):
        super().__init__()
        self.shallow_layer = shallow_layer
        self.deep_layer = deep_layer
        
        # Load the 384x384 resolution ViT Base model
        self.backbone = timm.create_model(
            'vit_base_patch16_384',
            pretrained=True,
            num_classes=num_classes
        )
        
        embed_dim = self.backbone.embed_dim # Thường là 768 cho ViT-Base
        
        # Cross-Attention Module
        # batch_first=True giúp xử lý input dạng [Batch, Seq_len, Embed_dim]
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, 
            num_heads=12, 
            dropout=0.1, 
            batch_first=True
        )
        
        # LayerNorm để ổn định sau Cross-Attention (Residual connection)
        self.norm_cross = nn.LayerNorm(embed_dim)
        
        # Classifier mới nhận vector [CLS] sau khi đã dung hợp Cross-Attention
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward_features_custom(self, x):
        """
        Bóc tách hàm forward_features của timm để lấy được các feature trung gian
        """
        # 1. Patch Embedding & Positional Embedding
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x) if self.backbone.norm_pre is not None else x
        
        shallow_feat = None
        deep_feat = None
        
        # 2. Chạy qua từng Transformer Block
        for i, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if i == self.shallow_layer:
                shallow_feat = x
            if i == self.deep_layer:
                deep_feat = x
                
        # Nếu thiết lập layer nằm ngoài index, gán mặc định bằng x
        if shallow_feat is None: shallow_feat = x
        if deep_feat is None: deep_feat = x
        
        return shallow_feat, deep_feat

    def forward(self, x):
        # 1. Lấy đặc trưng Nông và Sâu
        shallow_feat, deep_feat = self.forward_features_custom(x)
        
        # 2. Cross-Layer Attention: 
        # Lớp sâu dẫn dắt (Query) để tìm kiếm các vùng chi tiết ảnh ở lớp nông (Key, Value)
        # Output shape: [Batch, 577, 768]
        attn_out, _ = self.cross_attention(
            query=deep_feat, 
            key=shallow_feat, 
            value=shallow_feat
        )
        
        # 3. Residual Connection + LayerNorm
        fused_feat = self.norm_cross(deep_feat + attn_out)
        
        # 4. Trích xuất [CLS] token (token ở vị trí 0) làm Feature đại diện cho ảnh
        # Đây chính là vector 'f' dùng cho thuật toán ViM sau này
        cls_feature = fused_feat[:, 0]
        
        # 5. Phân loại
        logits = self.head(cls_feature)
        
        # Trả về ĐÚNG format ViM yêu cầu: (logits, features)
        return logits, cls_feature


class ViT_384_MultiLabel_ViM(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        # Load backbone
        self.backbone = timm.create_model(
            'vit_base_patch16_384',
            pretrained=True,
            num_classes=0  # Xóa head mặc định
        )
        self.embed_dim = self.backbone.embed_dim
        
        # 1. Khởi tạo learnable [ML] token
        self.ml_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.ml_token, std=1e-6)
        
        # 2. Mở rộng Positional Embedding (+1 token)
        old_pos_embed = self.backbone.pos_embed
        # Shape cũ: [1, 577, 768]. Shape mới: [1, 578, 768]
        self.backbone.pos_embed = nn.Parameter(torch.zeros(1, old_pos_embed.shape[1] + 1, self.embed_dim))
        
        # Copy vị trí của [CLS] cho cả [CLS] và [ML] (do chúng cùng tính chất global)
        self.backbone.pos_embed.data[:, 0:1] = old_pos_embed.data[:, 0:1] # [CLS] pos
        self.backbone.pos_embed.data[:, 1:2] = old_pos_embed.data[:, 0:1] # [ML] pos
        # Copy phần còn lại cho 576 patches
        self.backbone.pos_embed.data[:, 2:] = old_pos_embed.data[:, 1:]
        
        # 3. Tạo 2 nhánh Classifier độc lập
        self.head_cls = nn.Linear(self.embed_dim, num_classes)
        self.head_ml = nn.Linear(self.embed_dim, num_classes)

    def forward(self, x):
        # --- Bóc tách hàm forward_features của timm ---
        x = self.backbone.patch_embed(x)
        
        # Mở rộng các token cho khớp với Batch Size
        cls_tokens = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        ml_tokens = self.ml_token.expand(x.shape[0], -1, -1)
        
        # Nối [CLS] + [ML] + Patches. Shape: [Batch, 578, 768]
        x = torch.cat((cls_tokens, ml_tokens, x), dim=1)
        
        # Cộng Positional Embedding và Dropout
        x = x + self.backbone.pos_embed
        x = self.backbone.pos_drop(x)
        
        # Đi qua 12 lớp Transformer
        for blk in self.backbone.blocks:
            x = blk(x)
        x = self.backbone.norm(x)
        
        # --- Trích xuất Output ---
        # Token ở vị trí 0 là [CLS], vị trí 1 là [ML]
        cls_feature = x[:, 0]
        ml_feature = x[:, 1]
        
        logits_cls = self.head_cls(cls_feature)
        logits_ml = self.head_ml(ml_feature)
        
        # Trả về 2 logits và vector cls_feature (để tính ViM)
        return logits_cls, logits_ml, cls_feature


class ConvNeXt_384_ViM(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        # Load the convnext base model using torchvision
        self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        
        # Get the input size of the last Linear layer (1024 for base)
        in_features = self.backbone.classifier[2].in_features
        
        # ONLY replace the last Linear layer with Identity (Keep LayerNorm and Flatten)
        self.backbone.classifier[2] = nn.Identity()

        # Classification Head (Used for the Cross-Entropy branch)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        # Extract features (pre-logits)
        features = self.backbone(x)
        
        # Pass through the final classifier
        logits = self.classifier(features)

        return logits, features