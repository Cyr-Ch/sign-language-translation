import re, pandas as pd, sys
from pathlib import Path

NOISE_PATTERNS = [
    r"^#.*",
    r"Mit Live-Untertiteln von SWISS TXT",
    r"Livepassagen können Fehler enthalten",
    r"1:1- Untertitelung\.",
    r"\*.*\*",
]

ABBREV = {
    "Mrd.": "Milliarden",
    "Mio.": "Millionen",
}

def normalize_text(s: str) -> str:
    for k,v in ABBREV.items(): s = s.replace(k, v)
    s = re.sub(r"[^\wäöüÄÖÜß\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def keep_line(s: str) -> bool:
    return not any(re.search(p, s) for p in NOISE_PATTERNS)

def clean_tsv(in_tsv: str, out_tsv: str):
    rows = []
    for line in Path(in_tsv).read_text(encoding="utf-8").splitlines():
        utt, vid, txt = line.split("\t", 2)
        if not keep_line(txt): continue
        txt = normalize_text(txt)
        if txt: rows.append((utt, vid, txt))
    pd.DataFrame(rows, columns=["utt_id","video","text"]).to_csv(out_tsv, sep="\t", index=False, header=False)

if __name__ == "__main__":
    _, in_tsv, out_tsv = sys.argv
    clean_tsv(in_tsv, out_tsv)
