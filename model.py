# 覆盖 整合性项目/model.py
import torch
import torch.nn as nn
from torch.autograd import Function
from transformers import Wav2Vec2Model, XLMRobertaModel

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class GRL(nn.Module):
    def __init__(self, alpha=1.0):
        super(GRL, self).__init__()
        self.alpha = alpha
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)

class AdvancedADModel(nn.Module):
    def __init__(self, fusion_dim=512, prompt_len=10, grl_alpha=1.0):
        super().__init__()
        self.audio_encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53", local_files_only=True)
        self.text_encoder = XLMRobertaModel.from_pretrained("xlm-roberta-base", local_files_only=True)
        
        self.prompt_len = prompt_len
        self.text_prompt_embeddings = nn.Parameter(torch.randn(1, prompt_len, 768))
        self.audio_proj = nn.Linear(1024, fusion_dim)
        self.text_proj = nn.Linear(768, fusion_dim)
        
        self.cross_attention = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=8, batch_first=True)
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.fusion_ffn = nn.Sequential(nn.Linear(fusion_dim, fusion_dim), nn.ReLU(), nn.Dropout(0.1))

        # 匹配权重文件的 Sequential 结构
        self.ad_head = nn.Sequential(nn.Linear(fusion_dim * 2, 256), nn.ReLU(), nn.Linear(256, 2))
        self.mmse_head = nn.Sequential(nn.Linear(fusion_dim * 2, 256), nn.ReLU(), nn.Linear(256, 1))
        self.grl = GRL(alpha=grl_alpha)
        self.lang_discriminator = nn.Sequential(nn.Linear(fusion_dim * 2, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, audio_values, text_input_ids, text_attention_mask, alpha=None):
        if alpha is not None: self.grl.alpha = alpha
        a_feat = self.audio_proj(self.audio_encoder(audio_values).last_hidden_state).mean(dim=1)
        
        batch_size = text_input_ids.size(0)
        text_embeddings = self.text_encoder.embeddings(input_ids=text_input_ids)
        prompts = self.text_prompt_embeddings.expand(batch_size, -1, -1)
        prompted_embeddings = torch.cat([prompts, text_embeddings], dim=1)
        prompt_mask = torch.ones(batch_size, self.prompt_len, dtype=torch.long, device=text_attention_mask.device)
        prompted_mask = torch.cat([prompt_mask, text_attention_mask], dim=1)
        
        text_out = self.text_encoder(inputs_embeds=prompted_embeddings, attention_mask=prompted_mask).last_hidden_state
        t_feat = self.text_proj(text_out)
        mask_expanded = prompted_mask.unsqueeze(-1).expand(t_feat.size()).float()
        t_pooled = torch.sum(t_feat * mask_expanded, dim=1) / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)

        q = a_feat.unsqueeze(1)
        attn_out, _ = self.cross_attention(query=q, key=t_feat, value=t_feat)
        fused_a = self.fusion_norm(q + attn_out).squeeze(1)
        final_fused = torch.cat([self.fusion_ffn(fused_a) + fused_a, t_pooled], dim=-1)

        a_norm = torch.norm(fused_a, dim=-1, keepdim=True).clamp(min=1e-8)
        t_norm = torch.norm(t_pooled, dim=-1, keepdim=True).clamp(min=1e-8)
        total = a_norm + t_norm

        return {
            "ad_logits": self.ad_head(final_fused),
            "mmse_pred": torch.sigmoid(self.mmse_head(final_fused).squeeze(-1)) * 30.0,
            "lang_logits": self.lang_discriminator(self.grl(final_fused)),
            "a_ratio": (a_norm / total).squeeze(-1) * 100.0,
            "t_ratio": (t_norm / total).squeeze(-1) * 100.0
        }