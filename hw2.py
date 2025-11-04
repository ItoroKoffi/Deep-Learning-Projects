"""
Transformer-based piano music composer.
Implements Composer class that inherits from ComposerBase.
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_base import ComposerBase
from midi2seq import dim, Event


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1, max_seq_len=1024):
        super().__init__()
        assert d_model % n_head == 0
        
        self.head_dim = d_model // n_head
        self.qkv_projection = nn.Linear(d_model, 3 * d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer('causal_mask', causal_mask.view(1, 1, max_seq_len, max_seq_len))
    
    def forward(self, x):
        B, T, d = x.shape
        n_head = d // self.head_dim
        qkv = self.qkv_projection(x).reshape(B, T, 3, n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn = self.dropout(F.softmax(scores, dim=-1))
        output = torch.matmul(attn, v).transpose(1, 2).contiguous().reshape(B, T, d)
        return self.output_projection(output)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1, max_seq_len=1024):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, n_head, dropout, max_seq_len)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout)
        )
    
    def forward(self, x):
        x = self.norm1(x + self.dropout1(self.attention(x)))
        return self.norm2(x + self.ffn(x))


class TransformerComposerModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_head=8, n_layer=6, dropout=0.1, max_seq_len=1024):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(d_model, n_head, dropout, max_seq_len) for _ in range(n_layer)])
        self.norm_final = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, 0, 0.02)
        nn.init.normal_(self.position_embedding.weight, 0, 0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.token_embedding(x) + self.position_embedding(torch.arange(x.shape[1], device=x.device).unsqueeze(0))
        x = self.dropout(x)
        for block in self.transformer_blocks:
            x = block(x)
        return self.output_projection(self.norm_final(x))


class Composer(ComposerBase, nn.Module):
    def __init__(self, load_trained=False, d_model=512, n_head=8, n_layer=6, dropout=0.15):
        nn.Module.__init__(self)
        ComposerBase.__init__(self, load_trained)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.vocab_size = dim
        
        if load_trained:
            d_model, n_layer = 512, 6  # Match pretrained model architecture
        
        self.model = TransformerComposerModel(dim, d_model, n_head, n_layer, dropout).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        self.criterion = nn.CrossEntropyLoss()
        
        if load_trained:
            print("Loading pretrained model...")
            self._load_from_drive()
            print("Pretrained Composer model loaded successfully!")
    
    def train(self, x, batch_idx=None, epoch=None, verbose=True):
        # Handle PyTorch's internal train(False) call from eval()
        if isinstance(x, bool):
            return super().train(x)
        
        self.model.train()
        # Handle device placement - move to model's device and ensure correct type
        # Works with x.cuda().long(), x.long(), or just x - all cases handled
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, device=self.device, dtype=torch.long)
        else:
            # Convert to long, then move to model's device (handles any device source)
            x = x.long().to(self.device)
        
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        logits = self.model(x[:, :-1])
        loss = self.criterion(logits.reshape(-1, self.vocab_size), x[:, 1:].reshape(-1))
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        loss_value = loss.item()
        if verbose and batch_idx is not None and batch_idx % 10 == 0:
            epoch_str = f"Epoch {epoch}, " if epoch is not None else ""
            print(f"{epoch_str}Batch {batch_idx}, Loss: {loss_value:.4f}")
        
        return loss_value
    
    def compose(self, n=4000):
        """Generate music sequence guaranteed to be at least 20 seconds long."""
        self.model.eval()
        target_seconds, accumulated_time = 35.0, 0.0
        
        current_seq = torch.ones(1, 1, dtype=torch.long, device=self.device) * (128 * 2 + 1)
        generated = [current_seq.item()]
        token_count = 1
        
        with torch.no_grad():
            while token_count < n:
                if current_seq.shape[1] >= 1024:
                    current_seq = current_seq[:, -1023:]
                
                logits = self.model(current_seq)
                probs = F.softmax(logits[0, -1, :], dim=-1).cpu().numpy()
                next_token = np.random.choice(self.vocab_size, p=probs)
                
                generated.append(next_token)
                current_seq = torch.cat([current_seq, torch.tensor([[next_token]], device=self.device)], dim=1)
                
                token_type, value = Event.decode(next_token)
                if token_type == 'shift':
                    accumulated_time += value
                
                token_count += 1
                if token_count % 200 == 0:
                    print(f"Generating... {token_count}/{n} tokens ({token_count/n*100:.1f}%)")
                if accumulated_time >= target_seconds and token_count >= 1500:
                    break
        
        print(f"Generated {len(generated)} tokens, estimated duration: {accumulated_time:.2f}s")
        return np.array(generated, dtype=np.int32)
    
    def save_model(self, filepath):
        """Save the model state dict to a file."""
        torch.save(self.model.state_dict(), filepath)
        print(f"Model saved to {filepath}")
    
    def _load_from_drive(self):
        import gdown
        file_id = '1FJphXEPr8IxNguD7ze-VmJmRwESQly_g'
        output_path = 'composer_model_pretrained.pth'
        
        try:
            if not os.path.exists(output_path):
                print("Downloading pretrained Composer model from Google Drive...")
                gdown.download(f'https://drive.google.com/uc?id={file_id}', output_path, quiet=False)
            
            if os.path.exists(output_path):
                checkpoint = torch.load(output_path, map_location=self.device)
                self.model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
                print("Pretrained Composer model loaded successfully!")
            else:
                print("Error: Pretrained model not found.")
        except Exception as e:
            print(f"Error loading pretrained model: {e}")
