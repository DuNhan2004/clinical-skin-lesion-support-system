import timm
import torch.nn as nn


class ViT_384_CrossAtt_ViM(nn.Module):
    def __init__(self, num_classes=9, shallow_layer=3, deep_layer=10):
        super().__init__()
        self.shallow_layer = shallow_layer
        self.deep_layer = deep_layer

        # Load the 384x384 resolution ViT Base model
        self.backbone = timm.create_model(
            "vit_base_patch16_384", pretrained=False, num_classes=num_classes
        )

        embed_dim = self.backbone.embed_dim

        # Cross-Attention Module
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=12, dropout=0.1, batch_first=True
        )

        self.norm_cross = nn.LayerNorm(embed_dim)

        # Classifier get vector [CLS] after fused Cross-Attention
        self.head = nn.Linear(embed_dim, num_classes)

    def forward_features_custom(self, x):
        """
        Extract intermediate features from the timm forward_features function
        """
        # Patch Embedding & Positional Embedding
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.norm_pre(x) if self.backbone.norm_pre is not None else x

        shallow_feat = None
        deep_feat = None

        # Run through each Transformer Block
        for i, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if i == self.shallow_layer:
                shallow_feat = x
            if i == self.deep_layer:
                deep_feat = x

        # If the set layer is outside the index, assign the default value to x
        if shallow_feat is None:
            shallow_feat = x
        if deep_feat is None:
            deep_feat = x

        return shallow_feat, deep_feat

    def forward(self, x):
        # Get shallow and deep features
        shallow_feat, deep_feat = self.forward_features_custom(x)

        # Cross-Layer Attention:
        # Deep layer guides (Query) to find detailed image regions in shallow layer (Key, Value)
        # Output shape: [Batch, 577, 768]
        attn_out, _ = self.cross_attention(query=deep_feat, key=shallow_feat, value=shallow_feat)

        # Residual Connection & LayerNorm
        fused_feat = self.norm_cross(deep_feat + attn_out)

        # Extract [CLS] token (token at position 0) as representative feature for the image
        # This is the 'f' vector used for the ViM algorithm later
        cls_feature = fused_feat[:, 0]

        # Classification
        logits = self.head(cls_feature)

        # Return the format required by ViM: (logits, features)
        return logits, cls_feature
