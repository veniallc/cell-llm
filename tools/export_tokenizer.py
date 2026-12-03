#!/usr/bin/env python3
"""Export HuggingFace SmolLM2 BPE tokenizer.json to a compact big-endian binary for PS3 C."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

# GPT-2 byte-to-unicode table (used by SmolLM2 ByteLevel BPE)
def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: export_tokenizer.py <tokenizer.json> <out.ctok>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    tok = json.loads(src.read_text(encoding="utf-8"))

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    vocab: dict[str, int] = dict(tok["model"]["vocab"])
    added: dict[int, str] = {}
    for item in tok.get("added_tokens", []):
        tid = int(item["id"])
        content = item["content"]
        vocab[content] = tid
        added[tid] = content

    vocab_size = max(vocab.values()) + 1
    id_to_bytes: list[bytes] = [b""] * vocab_size
    for s, tid in vocab.items():
        if tid in added:
            id_to_bytes[tid] = s.encode("utf-8")
        else:
            raw = bytearray()
            ok = True
            for ch in s:
                if ch in u2b:
                    raw.append(u2b[ch])
                else:
                    ok = False
                    break
            id_to_bytes[tid] = bytes(raw) if ok else s.encode("utf-8")

    # Export BPE merges as (left_id, right_id, merged_id) in rank order
    merges_raw = tok["model"].get("merges", [])
    merges: list[tuple[int, int, int]] = []
    for m in merges_raw:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        ab = a + b
        if a in vocab and b in vocab and ab in vocab:
            merges.append((vocab[a], vocab[b], vocab[ab]))

    # Special token IDs
    im_start = vocab.get("<|im_start|>", 1)
    im_end = vocab.get("<|im_end|>", 2)
    eos_id = vocab.get("<|endoftext|>", 0)

    # Big-endian binary format:
    # Header: magic "CTOK" (4B), vocab_size (u32), n_merges (u32), im_start (u32), im_end (u32), eos_id (u32)
    # Vocab entries: for each id 0..vocab_size-1: len (u16) + raw bytes
    # Merges: for each merge: left (u32), right (u32), merged (u32)
    out = bytearray()
    out += b"CTOK"
    out += struct.pack(">IIIII", vocab_size, len(merges), im_start, im_end, eos_id)
    for b in id_to_bytes:
        if len(b) > 65535:
            b = b[:65535]
        out += struct.pack(">H", len(b)) + b
    for a, b, ab in merges:
        out += struct.pack(">III", a, b, ab)

    dst.write_bytes(out)
    print(
        f"wrote {dst} ({len(out):,} bytes): vocab={vocab_size} merges={len(merges)} "
        f"im_start={im_start} im_end={im_end} eos={eos_id}"
    )


if __name__ == "__main__":
    main()
