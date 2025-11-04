import math, torch
import torch.nn as nn
import torch.nn.functional as F
from fairseq.models import register_model, register_model_architecture
from fairseq.models.fairseq_encoder import FairseqEncoder
from fairseq.models.fairseq_decoder import FairseqIncrementalDecoder
from fairseq.models.fairseq_encoder_decoder_model import FairseqEncoderDecoderModel

def sinusoidal_position_encoding(T, d_model, device):
    pe = torch.zeros(T, d_model, device=device)
    position = torch.arange(0, T, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # [T, d_model]

class FeatEncoder(FairseqEncoder):
    def __init__(self, args):
        super().__init__(None)
        self.d_model = args.encoder_embed_dim
        self.in_dim = getattr(args, "in_feat_dim", 512)  # will be overridden at runtime
        self.proj = nn.Linear(self.in_dim, self.d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=args.encoder_attention_heads,
                                                   dim_feedforward=args.encoder_ffn_embed_dim, dropout=args.dropout,
                                                   batch_first=True)
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=args.encoder_layers)

    def forward(self, src_tokens, src_lengths=None, **kwargs):
        # src_tokens: [B, T, C] float features
        B, T, C = src_tokens.size()
        if C != self.in_dim:
            # lazily reset projection if input dim differs
            self.in_dim = C
            self.proj = nn.Linear(self.in_dim, self.d_model).to(src_tokens.device)
        x = self.proj(src_tokens)  # [B,T,d]
        x = x + sinusoidal_position_encoding(T, self.d_model, x.device).unsqueeze(0)
        key_padding_mask = None
        if src_lengths is not None:
            max_t = T
            key_padding_mask = torch.arange(max_t, device=x.device)[None, :].expand(B, max_t) >= src_lengths[:, None]
        h = self.enc(x, src_key_padding_mask=key_padding_mask)  # [B,T,d]
        return {"encoder_out": h, "encoder_padding_mask": key_padding_mask}

    def reorder_encoder_out(self, encoder_out, new_order):
        h = encoder_out["encoder_out"].index_select(0, new_order)
        kpm = encoder_out["encoder_padding_mask"]
        if kpm is not None:
            kpm = kpm.index_select(0, new_order)
        return {"encoder_out": h, "encoder_padding_mask": kpm}

class WordDecoder(FairseqIncrementalDecoder):
    def __init__(self, args, dictionary):
        super().__init__(dictionary)
        self.d_model = args.decoder_embed_dim
        self.embed = nn.Embedding(len(dictionary), self.d_model, padding_idx=0)
        decoder_layer = nn.TransformerDecoderLayer(d_model=self.d_model, nhead=args.decoder_attention_heads,
                                                   dim_feedforward=args.decoder_ffn_embed_dim, dropout=args.dropout,
                                                   batch_first=True)
        self.dec = nn.TransformerDecoder(decoder_layer, num_layers=args.decoder_layers)
        self.out = nn.Linear(self.d_model, len(dictionary))

    def forward(self, prev_output_tokens, encoder_out=None, incremental_state=None, **kwargs):
        # prev_output_tokens: [B, U] (word ids with <bos> at start)
        B, U = prev_output_tokens.size()
        y = self.embed(prev_output_tokens)  # [B,U,d]
        tgt_mask = torch.triu(torch.ones(U, U, device=y.device) * float("-inf"), diagonal=1)
        h = self.dec(tgt=y,
                     memory=encoder_out["encoder_out"],
                     tgt_mask=tgt_mask,
                     memory_key_padding_mask=encoder_out["encoder_padding_mask"])
        logits = self.out(h)  # [B,U,V]
        return logits, None

@register_model("feat_transformer")
class FeatTransformer(FairseqEncoderDecoderModel):
    @staticmethod
    def add_args(parser):
        parser.add_argument("--encoder-embed-dim", type=int, default=512)
        parser.add_argument("--decoder-embed-dim", type=int, default=512)
        parser.add_argument("--encoder-ffn-embed-dim", type=int, default=1024)
        parser.add_argument("--decoder-ffn-embed-dim", type=int, default=1024)
        parser.add_argument("--encoder-attention-heads", type=int, default=4)
        parser.add_argument("--decoder-attention-heads", type=int, default=4)
        parser.add_argument("--encoder-layers", type=int, default=3)
        parser.add_argument("--decoder-layers", type=int, default=2)
        parser.add_argument("--dropout", type=float, default=0.1)
        parser.add_argument("--in-feat-dim", type=int, default=1024)

    def __init__(self, args, encoder, decoder):
        super().__init__(encoder, decoder)

    @classmethod
    def build_model(cls, args, task):
        dictionary = task.target_dictionary if hasattr(task, "target_dictionary") else task.load_dictionary(f"{task.args.data}/dict.txt")
        encoder = FeatEncoder(args)
        decoder = WordDecoder(args, dictionary)
        return cls(args, encoder, decoder)

@register_model_architecture("feat_transformer", "feat_transformer")
def base_arch(args):
    pass
