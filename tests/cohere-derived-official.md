# Compact official-derived CTC fixture

This note describes `cohere-derived-official.json`.

- The JSON fixture is exactly **1,672 ASCII bytes**.
- It contains **71 vocabulary entries** and **35 native merge operations**.
- The blank token ID is **14964**.
- It covers Arabic, Greek, punctuation, full-width text, Strasse, decimal separators, accents, and whitespace cases.
- It is **representative only**, not a general replacement for the official tokenizer.
- No model download is needed to use this compact fixture.

## Full source and preservation boundary

The original source is:

`/private/var/folders/n7/mp7krlp970bg0v55p_dpbkxr0000gn/T/opencode/cohere-reference/alignment_tokenizer/tokenizer.json`

The verified source has **1,639,617 bytes**, **14,716 vocabulary entries**, and **21,107 merges**.

Do not construct the compact fixture from final vocabulary tokens alone. Preserve required UTF-8 byte-fallback tokens, intermediate symbols, actual merge operations, and native merge order. Replay the native merge trace rather than assuming recursive extraction is sufficient.

Collision examples retained from the native merge analysis:

- `["as", "se"]` versus `["ass", "e"]`
- `["el", "lo"]` versus `["ell", "o"]`
- `["ell", "ow"]` versus `["ello", "w"]`

## Non-argmax path

The existing test `test_mtmd_ctc_align_non_argmax_path` remains independent of the compact fixture. It uses the toy tokenizer and exercises a genuinely non-argmax path:

- Per-frame argmax: `[5, 5, 28]`
- Forced Viterbi path: `[5, 28, 5]`
- Merged spans: `(0, 1)` and `(2, 3)`
- Result: `oo`, **0.00-0.24 seconds**

Official-derived word-segmentation vectors use `language="en"`; the separate Chinese/Japanese decoder-vocabulary path remains unchanged.
