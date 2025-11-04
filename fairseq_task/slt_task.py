import numpy as np, torch
from fairseq.data import FairseqDataset
from fairseq.tasks import FairseqTask, register_task

class NpySeqDataset(FairseqDataset):
    def __init__(self, src_list, tgt_list=None, pad_idx=0, eos_idx=2):
        self.src_paths = [l.strip() for l in open(src_list, encoding="utf-8")]
        self.tgt = None
        if tgt_list:
            self.tgt = [[int(x) for x in l.split()] for l in open(tgt_list, encoding="utf-8")]
        self.pad, self.eos = pad_idx, eos_idx

    def __getitem__(self, i):
        x = np.load(self.src_paths[i])          # [T, C]
        x = torch.tensor(x, dtype=torch.float32)
        if self.tgt is None:
            return {"id": i, "source": x}
        y = torch.tensor([1] + self.tgt[i] + [2], dtype=torch.long)  # <bos>=1, <eos>=2
        return {"id": i, "source": x, "target": y}

    def __len__(self): return len(self.src_paths)

    def collater(self, samples):
        if len(samples)==0: return {}
        sources = [s["source"] for s in samples]
        lens = torch.tensor([s.size(0) for s in sources])
        max_t = int(lens.max())
        C = sources[0].size(1)
        src = torch.zeros(len(sources), max_t, C)
        for i, s in enumerate(sources): src[i,:s.size(0)] = s
        out = {"id": torch.tensor([s["id"] for s in samples]), "net_input": {"src_tokens": src, "src_lengths": lens}}
        if "target" in samples[0]:
            targets = [s["target"] for s in samples]
            tgt_len = max(t.size(0) for t in targets)
            tgt = torch.full((len(targets), tgt_len), 0, dtype=torch.long)  # pad=0
            for i,t in enumerate(targets): tgt[i,:t.size(0)] = t
            out["target"] = tgt
        return out

@register_task("slt_task")
class SLTTask(FairseqTask):
    @staticmethod
    def add_args(parser):
        parser.add_argument("--data", type=str, help="data dir")

    def load_dataset(self, split, **kwargs):
        p = self.args.data
        src = f"{p}/{split}.src"
        tgt = f"{p}/{split}.tgt" if split!="test" else None
        self.datasets[split] = NpySeqDataset(src, tgt)

    @classmethod
    def setup_task(cls, args, **kwargs):
        return cls(args)
