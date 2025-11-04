import os, argparse, numpy as np, torch
import torch.nn as nn
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from torchvision.models.video import r3d_18  # placeholder backbone

# Hook wrapper to capture intermediate features (stand-in for I3D mixed_5c)
class FeatHook(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.features = None
        self.backbone.layer4.register_forward_hook(self._hook)

    def _hook(self, m, inp, out):
        # out: [B, C, T, H, W] -> global average over H,W -> [B, C, T] -> [B, T, C]
        with torch.no_grad():
            x = out.mean((-1, -2)).permute(0,2,1).contiguous()
            self.features = x.cpu().numpy()

    def forward(self, x):
        _ = self.backbone(x)
        return self.features

def pad_resize_frame(img, size=224):
    w,h = img.size
    pad_w, pad_h = int(0.2*w), int(0.075*h)  # gray pad then resize
    bg = Image.new("RGB", (w+2*pad_w, h+2*pad_h), (128,128,128))
    bg.paste(img, (pad_w, pad_h))
    return bg.resize((size,size), Image.BILINEAR)

def extract_video_feats(path, model, device, win=64, stride=8):
    vr = VideoReader(path, ctx=cpu(0))
    frames = [pad_resize_frame(Image.fromarray(vr[i].asnumpy())) for i in range(len(vr))]
    to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean=[0.45,0.45,0.45], std=[0.225,0.225,0.225])])
    frames = torch.stack([to_tensor(f) for f in frames], dim=0)  # [F,3,224,224]

    feats_seq = []
    for start in range(0, max(1, len(frames) - 64 + 1), stride):
        clip = frames[start:start+64]
        if len(clip) < 64:
            pad = clip[-1:].repeat(64 - len(clip), 1, 1, 1)
            clip = torch.cat([clip, pad], dim=0)
        clip = clip.unsqueeze(0).permute(0,2,1,3,4).to(device)  # [1,3,T,H,W]
        with torch.no_grad():
            f = model(clip)                      # [1, T', C]
        feats_seq.append(f.mean(axis=1))         # temporal mean -> [1, C]
    feats = np.concatenate(feats_seq, axis=0)    # [N, C]
    return feats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--out_dir", default="features/i3d")
    ap.add_argument("--ckpt", default="")  # path to real I3D weights if you swap backbone
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = r3d_18(weights=None)  # replace with true I3D and load_state_dict if available
    model = FeatHook(backbone).to(device).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.tsv, "r", encoding="utf-8") as f:
        for line in f:
            utt, vid, _ = line.strip().split("\t", 2)
            out = os.path.join(args.out_dir, f"{utt}.npy")
            if os.path.exists(out): continue
            feats = extract_video_feats(vid, model, device)
            np.save(out, feats.astype(np.float32))

if __name__ == "__main__":
    main()
