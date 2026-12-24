#!/usr/bin/env python3
"""Collatz-to-Poetry Token Translator.

Treats a Collatz Conjecture trajectory as a token_id sequence and decodes it
through a parity-split poetic vocabulary where the 4-2-1 attractor locks into
an inescapable refrain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "vocab.json"
PUNCT_TOKENS = {"，", "。", "；", "……", "——", "、"}

POLISH_PROMPT_TEMPLATE = """\
下面是一段由角谷猜想（Collatz Conjecture）数字序列直接映射解码出的原始意象碎片：

```
{poem}
```

请在不改变核心字词出现顺序的前提下，仅做极轻量的断行、标点或少量虚词衔接，将其润色为一首微醺、梦呓基调的现代诗：
1. 尽量保留每一个原始意象字词及其先后顺序；
2. 保留末尾由 4→2→1 坍缩形成的宿命副歌循环；
3. 不要过度解释，留白与呼吸感优先。
"""


def collatz(n: int, loops: int = 2) -> list[int]:
    """Return the Collatz sequence from n to 1, plus extra 4->2->1 loops."""
    if n < 1:
        raise ValueError("seed must be a positive integer (>= 1)")
    if loops < 0:
        raise ValueError("loops must be >= 0")

    seq = [n]
    x = n
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        seq.append(x)
    for _ in range(loops):
        seq.extend([4, 2, 1])
    return seq


def load_vocab(path: Path, attractor: str | None = None) -> list[str]:
    """Load a poetic vocab JSON (structured dict, flat dict, or list)."""
    raw = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(raw, list):
        tokens = [str(t) for t in raw]
    elif isinstance(raw, dict):
        token_map = raw.get("tokens", raw)
        size = max(int(k) for k in token_map) + 1
        tokens = [str(token_map[str(i)]) for i in range(size)]
        for k, v in raw.get("attractor", {}).items():
            idx = int(k)
            if 0 <= idx < len(tokens):
                tokens[idx] = str(v)
    else:
        raise ValueError(f"Unsupported vocab format in {path}")

    if attractor:
        parts = [p.strip() for p in attractor.split(",")]
        if len(parts) != 3:
            raise ValueError("--attractor must have 3 comma-separated tokens for 4,2,1 (e.g. '我,爱,你')")
        for idx, tok in zip((4, 2, 1), parts):
            if idx < len(tokens):
                tokens[idx] = tok

    return tokens


def _find_tail_start(seq: list[int], loops: int) -> int:
    """Locate the start index of the final converging 4-2-1 refrain block."""
    # Each extra loop adds [4, 2, 1]; check whether the trajectory ends with 4, 2, 1.
    tail_len = loops * 3
    first_cycle_start = len(seq) - tail_len - 3
    if first_cycle_start >= 0 and seq[first_cycle_start : first_cycle_start + 3] == [4, 2, 1]:
        return first_cycle_start
    return len(seq) - tail_len


def _imul32(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


def map_to_slot(x: int, seed: int = 0, sampling: str = "golden", vocab_size: int = 256) -> int:
    """Parity-preserving slot mapping (avalanche mix for 'golden', plain modulo for 'full')."""
    if x in (1, 2, 4):
        return x
    if sampling == "full":
        return x % vocab_size
    parity = x & 1
    lo = x & 0xFFFFFFFF
    hi = (x >> 32) & 0xFFFFFFFF
    h = (lo ^ _imul32(hi, 0x85EBCA6B) ^ _imul32(seed & 0xFFFFFFFF, 0x9E3779B1)) & 0xFFFFFFFF
    h = _imul32(h ^ (h >> 16), 0x45D9F3B)
    h = _imul32(h ^ (h >> 16), 0x45D9F3B)
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    half = vocab_size >> 1
    slot = ((h % half) << 1) | parity
    if slot in (1, 2, 4):
        slot = (slot + 6) % vocab_size
    return slot


def select_poetic_indices(seed: int, seq: list[int], loops: int, sampling: str) -> list[int]:
    """Select deterministic seed-coupled subsequence to avoid shared Collatz tail monotony."""
    if sampling != "golden":
        return list(range(len(seq)))

    tail_start = _find_tail_start(seq, loops)
    picked: list[int] = []
    if tail_start <= 3:
        picked.extend(range(tail_start))
    else:
        phi = 0.6180339887498949
        alpha = 0.7548776662466927
        freq = phi + ((seed % 11) - 5) * 0.0314159265
        base_keep = 0.70 if tail_start <= 14 else max(0.40, 0.70 - (tail_start - 14) * 0.0026)
        peak_idx = max(range(tail_start), key=lambda i: seq[i])
        for i in range(tail_start):
            if i == 0 or i == peak_idx:
                picked.append(i)
                continue
            dist_from_end = tail_start - 1 - i
            tail_factor = 0.62 if (tail_start > 10 and dist_from_end < 6) else 1.0
            phase = (seed * alpha + i * freq) % 1.0
            if phase < base_keep * tail_factor:
                picked.append(i)

    picked.extend(range(tail_start, len(seq)))
    return picked


def decode_custom(
    seq: list[int],
    vocab: list[str],
    seed: int = 27,
    loops: int = 2,
    line_break: str = "peak",
    line_width: int = 6,
    sampling: str = "golden",
) -> tuple[list[int], str]:
    """Decode sequence with parity-preserving mapping, optional subsequence sampling, and line breaks."""
    size = len(vocab)
    selected = select_poetic_indices(seed, seq, loops, sampling)
    token_ids = [map_to_slot(seq[i], seed=seed, sampling=sampling, vocab_size=size) for i in selected]
    pieces = [vocab[tid] for tid in token_ids]

    if line_break == "none":
        return token_ids, "".join(pieces)

    tail_start = _find_tail_start(seq, loops)
    body_pairs = [(i, tok) for i, tok in zip(selected, pieces) if i < tail_start]
    tail_pieces = [tok for i, tok in zip(selected, pieces) if i >= tail_start]

    lines: list[str] = []
    buf: list[str] = []

    for pos, (i, tok) in enumerate(body_pairs):
        if tok == "\n":
            if buf:
                lines.append("".join(buf))
                buf = []
            continue

        # Avoid starting a fresh line with punctuation; attach it to previous line.
        if not buf and tok in PUNCT_TOKENS and lines:
            lines[-1] += tok
            continue

        buf.append(tok)

        should_break = False
        if line_break == "peak":
            is_orig_peak = 0 < i < tail_start - 1 and seq[i - 1] < seq[i] > seq[i + 1]
            is_sub_peak = (
                0 < pos < len(body_pairs) - 1
                and seq[body_pairs[pos - 1][0]] < seq[i] > seq[body_pairs[pos + 1][0]]
            )
            if ((is_orig_peak or is_sub_peak) and len(buf) >= 2) or len(buf) >= max(line_width + 1, 7):
                should_break = True
        elif line_break == "fixed":
            if len(buf) >= line_width:
                should_break = True

        if should_break:
            lines.append("".join(buf))
            buf = []

    if buf:
        lines.append("".join(buf))

    # Format the 4-2-1 attractor refrain as distinct breathing lines.
    refrain_lines: list[str] = []
    for i in range(0, len(tail_pieces), 3):
        chunk = "".join(tail_pieces[i : i + 3])
        if chunk:
            refrain_lines.append(chunk)

    if lines and refrain_lines:
        poem = "\n".join(lines) + "\n\n" + "\n".join(refrain_lines)
    else:
        poem = "\n".join(lines + refrain_lines)

    return token_ids, poem


def decode_tiktoken(seq: list[int], encoding_name: str = "cl100k_base") -> tuple[list[int], str, int]:
    """Blind-decode the Collatz sequence using tiktoken's vocabulary."""
    try:
        import tiktoken
    except ImportError:
        sys.exit(
            "Error: tiktoken is not installed. Run `pip install tiktoken` to use --mode tiktoken."
        )

    enc = tiktoken.get_encoding(encoding_name)
    token_ids = [x % enc.n_vocab for x in seq]
    decoded = enc.decode(token_ids)
    return token_ids, decoded, enc.n_vocab


def format_report(
    seed: int,
    seq: list[int],
    token_ids: list[int],
    poem: str,
    mode: str,
    vocab_size: int,
    loops: int,
    sampling: str = "golden",
    show_polish_prompt: bool = False,
) -> str:
    """Format a readable CLI output block."""
    steps_to_one = len(seq) - 3 * loops - 1
    peak = max(seq)
    even_count = sum(1 for x in seq if x % 2 == 0)
    odd_count = len(seq) - even_count
    map_label = "首数保奇偶散列 + 黄金分割采韵" if (mode == "custom" and sampling == "golden") else f"x % {vocab_size}"

    out = [
        f"=== Collatz-to-Poetry | seed={seed} | mode={mode} | sampling={sampling} ===",
        f"轨迹统计: 到达 1 共 {steps_to_one} 步 | 最高峰值 {peak} | "
        f"入诗 token 数 {len(token_ids)}（原轨迹 {len(seq)}，含 {loops} 轮 4-2-1 副歌） | 原轨迹偶/奇 = {even_count}/{odd_count}",
        "",
        "[原始序列]",
        " -> ".join(str(x) for x in seq),
        "",
        f"[映射 token_id ({map_label})]",
        str(token_ids),
        "",
        "[解码诗作]",
        poem,
    ]
    if show_polish_prompt:
        out.extend(["", "[LLM 轻量润色 Prompt 模板]", POLISH_PROMPT_TEMPLATE.format(poem=poem).rstrip()])
    return "\n".join(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate Collatz Conjecture trajectories into poetry via token decoding."
    )
    parser.add_argument("--seed", type=int, default=27, help="Starting positive integer n (default: 27)")
    parser.add_argument(
        "--mode",
        choices=("custom", "tiktoken"),
        default="custom",
        help="Decoding mode: custom poetic vocab or tiktoken blind decoding (default: custom)",
    )
    parser.add_argument(
        "--sampling",
        choices=("golden", "full"),
        default="golden",
        help="Subsequence & mapping mode: golden (seed-coupled golden-ratio sieve + parity avalanche mix) or full (raw x %% vocab_size) (default: golden)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help="Path to custom vocab JSON (default: vocab.json)",
    )
    parser.add_argument(
        "--loops",
        type=int,
        default=2,
        help="Extra 4->2->1 attractor loops appended after reaching 1 (default: 2)",
    )
    parser.add_argument(
        "--attractor",
        type=str,
        default=None,
        help="Override 4,2,1 refrain tokens as comma-separated values, e.g. '我,爱,你'",
    )
    parser.add_argument(
        "--line-break",
        choices=("peak", "fixed", "none"),
        default="peak",
        help="Line-breaking strategy for custom mode (default: peak)",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=6,
        help="Tokens per line for --line-break fixed (default: 6)",
    )
    parser.add_argument(
        "--polish-prompt",
        action="store_true",
        help="Print a lightweight LLM polishing prompt template using the decoded imagery.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seq = collatz(args.seed, loops=args.loops)

    if args.mode == "custom":
        vocab = load_vocab(args.vocab, attractor=args.attractor)
        token_ids, poem = decode_custom(
            seq,
            vocab,
            seed=args.seed,
            loops=args.loops,
            line_break=args.line_break,
            line_width=args.line_width,
            sampling=args.sampling,
        )
        vocab_size = len(vocab)
    else:
        token_ids, poem, vocab_size = decode_tiktoken(seq)

    print(
        format_report(
            seed=args.seed,
            seq=seq,
            token_ids=token_ids,
            poem=poem,
            mode=args.mode,
            vocab_size=vocab_size,
            loops=args.loops,
            sampling=args.sampling,
            show_polish_prompt=args.polish_prompt,
        )
    )


if __name__ == "__main__":
    main()
