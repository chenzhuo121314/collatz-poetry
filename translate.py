#!/usr/bin/env python3
"""Collatz-to-Poetry Token Translator.

Treats the full consecutive Collatz Conjecture trajectory as a token_id sequence
and decodes it through a mod-8 grammatical poetic vocabulary:
  - odd (x % 2 == 1)      -> concrete subject / imagery (starts each clause)
  - x % 8 == 0            -> spatial / directional phrase
  - x % 8 == 4            -> gentle adverb (guaranteed never twice in a row)
  - x % 4 == 2 (or x == 8)-> closing verb / predicate (ends each clause)
  - 4 -> 2 -> 1           -> inescapable attractor refrain (if reached within max_steps)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "vocab.json"

POLISH_PROMPT_TEMPLATE = """\
下面是一段由角谷猜想（Collatz Conjecture）完整数字轨迹直接映射解码出的现代诗：

```
{poem}
```

请在不改变核心意象与先后顺序的前提下，仅做极轻量的断行或标点微调：
1. 尽量保留每一句原本的朴素意象与节奏；
2. 若末尾进入 4→2→1 副歌循环，请保留这份回环；
3. 不要过度解释，留白优先。
"""


def collatz_chapter(n: int, loops: int = 2, max_steps: int = 36) -> tuple[list[int], bool]:
    """Return full consecutive Collatz trajectory up to max_steps (ending cleanly on a clause boundary).

    If max_steps <= 0, runs all the way to 1.
    Returns (seq, reached_loop).
    """
    if n < 1:
        raise ValueError("seed must be a positive integer (>= 1)")
    if loops < 0:
        raise ValueError("loops must be >= 0")

    seq = [n]
    x = n
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        seq.append(x)
        if max_steps > 0 and len(seq) - 1 >= max_steps:
            # Finish the current clause cleanly at x % 4 == 2 (or stop if too long)
            if x % 4 == 2 or len(seq) - 1 >= max_steps + 10:
                break

    reached = seq[-1] == 1
    if reached:
        for _ in range(loops):
            seq.extend([4, 2, 1])
    return seq, reached


def load_vocab(path: Path, attractor: str | None = None) -> list[str]:
    """Load a poetic vocab JSON (structured dict with list/dict tokens, flat dict, or list)."""
    raw = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(raw, list):
        tokens = [str(t) for t in raw]
    elif isinstance(raw, dict):
        token_data = raw.get("tokens", raw)
        if isinstance(token_data, list):
            tokens = [str(t) for t in token_data]
        else:
            size = max(int(k) for k in token_data) + 1
            tokens = [str(token_data[str(i)]) for i in range(size)]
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


def _find_tail_start(seq: list[int], loops: int, reached: bool) -> int:
    """Locate the start index of the final converging 4-2-1 refrain block."""
    if not reached:
        return len(seq)
    tail_len = loops * 3
    first_cycle_start = len(seq) - tail_len - 3
    if first_cycle_start >= 0 and seq[first_cycle_start : first_cycle_start + 3] == [4, 2, 1]:
        return first_cycle_start
    return len(seq) - tail_len


def _imul32(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


def _avalanche(x: int, seed: int) -> int:
    lo = x & 0xFFFFFFFF
    hi = (x >> 32) & 0xFFFFFFFF
    h = (lo ^ _imul32(hi, 0x85EBCA6B) ^ _imul32(seed & 0xFFFFFFFF, 0x9E3779B1)) & 0xFFFFFFFF
    h = _imul32(h ^ (h >> 16), 0x85EBCA6B)
    h = _imul32(h ^ (h >> 13), 0xC2B2AE35)
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def map_to_slot(x: int, seed: int = 0, vocab_size: int = 256, prev_by_role: dict[str, int] | None = None) -> int:
    """Mod-8 grammar-preserving avalanche mix with {1, 2, 4} locked to the attractor."""
    if x in (1, 2, 4):
        return x
    h = _avalanche(x, seed)
    if vocab_size == 256:
        if x % 2 == 1:
            idx = h % 127
            if prev_by_role is not None:
                if idx == prev_by_role.get("odd"):
                    idx = (idx + 17) % 127
                prev_by_role["odd"] = idx
            return 3 + idx * 2
        if x % 4 == 2 or x == 8:
            idx = h % 63
            if prev_by_role is not None:
                if idx == prev_by_role.get("mod2"):
                    idx = (idx + 11) % 63
                prev_by_role["mod2"] = idx
            return 6 + idx * 4
        if x % 8 == 4:
            idx = h % 31
            if prev_by_role is not None:
                if idx == prev_by_role.get("mod4"):
                    idx = (idx + 7) % 31
                prev_by_role["mod4"] = idx
            return 12 + idx * 8
        idx = h % 32
        if prev_by_role is not None:
            if idx == prev_by_role.get("mod0"):
                idx = (idx + 5) % 32
            prev_by_role["mod0"] = idx
        return idx * 8

    # Fallback for custom non-256 vocab sizes: preserve parity
    half = max(1, vocab_size >> 1)
    slot = ((h % half) << 1) | (x & 1)
    if slot in (1, 2, 4) and vocab_size > 8:
        slot = (slot + 6) % vocab_size
    return slot


def decode_custom(
    seq: list[int],
    vocab: list[str],
    seed: int = 27,
    loops: int = 2,
    reached: bool = True,
    line_break: str = "clause",
    line_width: int = 5,
) -> tuple[list[int], str]:
    """Decode the full consecutive sequence without subsampling, breaking naturally on clauses."""
    size = len(vocab)
    prev_by_role: dict[str, int] = {}
    token_ids = [map_to_slot(x, seed=seed, vocab_size=size, prev_by_role=prev_by_role) for x in seq]
    pieces = [vocab[tid] for tid in token_ids]

    if line_break == "none":
        return token_ids, "".join(pieces)

    tail_start = _find_tail_start(seq, loops, reached)
    body_pairs = list(zip(seq[:tail_start], pieces[:tail_start]))
    tail_pieces = pieces[tail_start:]

    lines: list[str] = []
    buf: list[str] = []
    prev_was_mod0 = False

    for x, tok in body_pairs:
        is_mod0 = (x % 8 == 0 and x != 8)
        if buf and is_mod0 and prev_was_mod0:
            buf.append("，")
        buf.append(tok)
        prev_was_mod0 = is_mod0
        if line_break == "clause":
            if x % 4 == 2 or x == 8:
                lines.append("".join(buf))
                buf = []
                prev_was_mod0 = False
        elif line_break == "fixed":
            if len(buf) >= line_width:
                lines.append("".join(buf))
                buf = []
                prev_was_mod0 = False

    if buf:
        lines.append("".join(buf))

    if not reached:
        lines.append("……")
        return token_ids, "\n".join(lines)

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
    reached: bool,
    token_ids: list[int],
    poem: str,
    mode: str,
    vocab_size: int,
    loops: int,
    show_polish_prompt: bool = False,
) -> str:
    """Format a readable CLI output block."""
    body_steps = (len(seq) - 3 * loops - 1) if reached else (len(seq) - 1)
    peak = max(seq)
    even_count = sum(1 for x in seq if x % 2 == 0)
    odd_count = len(seq) - even_count
    map_label = "全数列 · 模8语法散列" if mode == "custom" else f"x % {vocab_size}"
    status = f"到达 1 共 {body_steps} 步（含 {loops} 轮 4-2-1 副歌）" if reached else f"本章共 {body_steps} 步（未入 4-2-1 循环，止于 {seq[-1]}）"

    out = [
        f"=== Collatz-to-Poetry | seed={seed} | mode={mode} ===",
        f"轨迹统计: {status} | 最高峰值 {peak} | 偶/奇 = {even_count}/{odd_count}",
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
        description="Translate full Collatz Conjecture trajectories into coherent poetry via mod-8 grammar decoding."
    )
    parser.add_argument("--seed", type=int, default=27, help="Starting positive integer n (default: 27)")
    parser.add_argument(
        "--mode",
        choices=("custom", "tiktoken"),
        default="custom",
        help="Decoding mode: custom poetic vocab or tiktoken blind decoding (default: custom)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help="Path to custom vocab JSON (default: vocab.json)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=28,
        help="Maximum trajectory steps per poem chapter (0 = unlimited; default: 28)",
    )
    parser.add_argument(
        "--loops",
        type=int,
        default=2,
        help="Extra 4->2->1 attractor loops appended when reaching 1 (default: 2)",
    )
    parser.add_argument(
        "--attractor",
        type=str,
        default=None,
        help="Override 4,2,1 refrain tokens as comma-separated values, e.g. '我,爱,你'",
    )
    parser.add_argument(
        "--line-break",
        choices=("clause", "fixed", "none"),
        default="clause",
        help="Line-breaking strategy for custom mode (default: clause)",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=5,
        help="Tokens per line for --line-break fixed (default: 5)",
    )
    parser.add_argument(
        "--polish-prompt",
        action="store_true",
        help="Print a lightweight LLM polishing prompt template using the decoded poem.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seq, reached = collatz_chapter(args.seed, loops=args.loops, max_steps=args.max_steps)

    if args.mode == "custom":
        vocab = load_vocab(args.vocab, attractor=args.attractor)
        token_ids, poem = decode_custom(
            seq,
            vocab,
            seed=args.seed,
            loops=args.loops,
            reached=reached,
            line_break=args.line_break,
            line_width=args.line_width,
        )
        vocab_size = len(vocab)
    else:
        token_ids, poem, vocab_size = decode_tiktoken(seq)

    print(
        format_report(
            seed=args.seed,
            seq=seq,
            reached=reached,
            token_ids=token_ids,
            poem=poem,
            mode=args.mode,
            vocab_size=vocab_size,
            loops=args.loops,
            show_polish_prompt=args.polish_prompt,
        )
    )


if __name__ == "__main__":
    main()
