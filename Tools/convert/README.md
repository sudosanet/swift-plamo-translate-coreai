# Converter

[日本語](README.ja.md)

Converts PLaMo 3 Translate 0.8B to the Core AI model used by the Swift package. Needs macOS 27 with Xcode 27 and
Python 3.12.

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
hf download pfnet/plamo-3-translate-0.8b --local-dir plamo08
python export.py --plamo plamo08                       # int4 (default), written to ../../models
python export.py --plamo plamo08 --bits 8 --out int8    # int8
python export.py --plamo plamo08 --bits 16 --out fp16   # fp16
python fixtures.py plamo08                             # golden.json for the tokenizer tests
USE_OS_COREAI=1 python translate.py plamo08 ../../models/PLaMo-3-Translate-0.8B-CoreAI-int4.aimodel --to en "ちょっと待つっす！"
```

`export.py` writes the `.aimodel`, `tokenizer.jsonl`, a model card (`README.md`) and the PLaMo Community License
(`LICENSE`, `LICENSE.en`) into the output folder; the release zip is that folder.

Without `USE_OS_COREAI=1`, `translate.py` runs on a development interpreter instead of the OS Core AI and is very slow.
It prefers the Neural Engine; `--compute gpu` prefers the GPU.

## Shape for the Neural Engine (`export.py`)

The model is rewritten with fixed shapes so that it converts to Core AI and stays on the Neural Engine. Weight loading
and the RoPE tables are in `static_plamo.py`.

- The context is 1024 tokens. That is shorter than the sliding window (2048), so the window is left out.
- The 16 layers are split into chunks of 8. With the current shapes all 16 layers in one function also run on the
  Neural Engine, but int4 slows from 170 ms to 200 ms per sentence.
- Chunk n has two functions: `prefill_<n>` reads 64 tokens at a time, `decode_<n>` one token. The `hidden` output of
  one chunk is the input of the next.
  - Input: `input_ids` [1, T] int32 for the first chunk, otherwise `hidden` [1, T, 1536] fp16
  - `cos_full`, `sin_full`, `cos_local`, `sin_local` [1, 1, T, 128] fp16: RoPE for each token's position
  - `onehot` [1, 1, 1024, T] fp16: [p, t] is 1 if token t is written to cache position p
  - `keep` [1, 1, 1024, 1] fp16: 1 for positions not written this call
  - `mask` [1, 1, T, 1024 + T] fp16: additive mask; first the cache positions, then this call's tokens
  - Last chunk only: `lastsel` [1, 1, T] fp16, 1 for the token whose logits are returned
  - Output: `logits` [1, 107520] fp16 for the last chunk, otherwise `hidden`
  - State: `k`, `v` [8, 1, 1, 1024, 128] fp16; keys are stored already rotated (RoPE)
- To run correctly on the Neural Engine (all checked on macOS 27.2 and an M5):
  - Row lookup in the RoPE tables and `keep` are inputs, not computed in the model; computed in the model they go to
    the GPU.
  - Attention lays the 16 query heads along one axis ([1, 1, 16T, 128]) against the single key and value head. When
    "matmul → softmax → matmul" appears directly, MPSGraph fuses it as attention (SDPA), fails to import it for the
    Neural Engine (`Failed to import MPS module`) and moves the whole function to the GPU. Using 16 key/value heads,
    or splitting attention per head, both hit this. Replacing softmax with exp or relu avoids the failure, so this
    sequence is what triggers the fusion. Broadcasting the single head to 16 (a `broadcast_to` before key and value)
    or the folded form (a head-mixing `reshape` before the query) is not fused and stays on the Neural Engine. Even
    with one head and 64 to 1024 query rows, nothing in between meant fusion and the GPU. The folded form is 6 %
    faster per chunk per token (about 3 % per sentence, within measurement noise).
  - Attention reads past positions from the cache before this call's write, and this call's positions from this
    call's keys. Reading the cache after the write sees the old values on the Neural Engine and breaks the output.
  - RMSNorm runs in fp16; each row is divided by its largest magnitude first so that squaring does not overflow.
  - The int4 output layer (107520 × 1536) is split into 4 row parts, each quantized separately. As one piece it ran on
    the GPU, dequantizing to fp16 every call; split, it runs on the Neural Engine and a chunk's decode goes from
    8.7 ms to 7.8 ms. int8 is not split, because the split fails Neural Engine compilation
    (`Codegen Error: Failed to HandleANELayer`).

## Quantization

Linear, embedding and output weights become int4 or int8 with one fp16 scale per row (`--bits 4` or `--bits 8`). The
scale uses the clipping range with the smallest error per row. Weights are dequantized to fp16 at load
(`constexpr_blockwise_shift_scale`). An int4 linear layer splits the input dimension into 4 groups, multiplies them
separately and adds the results; that keeps per-row scales while giving the effect of a scale per block of
1 row × (input / 4).

To run correctly on the Neural Engine:
- No blockwise scales. Blocks of "1 output row × part of the input" (1 × 16 to 768) give wrong values on the Neural
  Engine even for a single linear layer (right on the GPU). Blocks of 2 or more output rows (2 × 32 and so on) are
  right, but add much GPU work and make a token 3 times slower. Storing weights as [out, groups, 32] and dequantizing
  that is also right, but 8 times slower.
- Quantized linear layers divide the input by 64 before the product and multiply the output by 64. The Neural Engine
  gets int8 matrix products wrong in some conversions and right in others. Reproduced with only layer 0's `down` in
  int8: without the division it was almost always wrong, with it wrong 1 time in 4.
  - The same converted file gives the same result, even recompiled with the cache cleared. Between conversions only
    the weight names (`resource_<random>`) differ; the graph, the values and the offsets in the file are identical.
    We think the Neural Engine compiler's output depends on the names.
  - Printing the program as text, renaming the weights to fixed names and parsing it back gives the same result for
    the same names every time. Of 8 sets of names, 1 was right, with no obvious pattern. Comparing Neural Engine and
    GPU outputs after conversion and renaming until they match would avoid it; this is not built in.
  - Fully int8 models were right 7 times out of 7, but the risk remains. int4 (input split in 4) was right in 10
    conversions of the same reproduction out of 10, so int4 is the default.
- 4-bit palettization was also tried; quality dropped a lot.

## Tried and not used

| Tried | Result and cause |
|---|---|
| `F.scaled_dot_product_attention` | Fast (7 ms per token), but every shape tried (with or without broadcasting KV, folded q) failed the Neural Engine import and ran on the GPU |
| Attention split per head (Apple's Neural Engine article) | Each head's "matmul → softmax → matmul" is fused as attention, fails the Neural Engine import and runs on the GPU |
| 1×1 `Conv2d` and the (B, C, 1, S) layout (same article) | Reshaping weights to 4D inside the model crashes the Neural Engine compiler (SIGSEGV in `ZinMirLayerSplitterBase::CreateSplitLayer`). Storing them as 4D avoids the crash, but the speed is the same (11.1 ms and 11.1 ms per chunk per token) |
| Splitting the output layer by slicing the dequantized fp16 weight | Slower (21 ms). Quantizing each part separately was faster, and int4 uses that |
| Embedding lookup on the quantized rows, then dequantizing | Fails at Neural Engine execution. The current embedding takes the same time as fp16 anyway |
| A 512-token context | 11 ms to 9 ms per chunk per token, but long conversations no longer fit |

## Speed and quality

Measured on the development Mac (M5, macOS 27.2), preferring the Neural Engine: the average of 10 English
translations and one 131-token long text.

| Format | Size | Sentence | Long text | Output (10 English and 10 Korean sentences, 1 long text) |
|---|---|---|---|---|
| fp16 | 1.7 GB | about 260 ms | about 3.3 s | Reference; the long text matches PyTorch (fp32) exactly |
| int8 | 851 MB | about 200 ms | about 2.6 s | English same as fp16; 3 Korean sentences and the long text differ slightly in wording; no mistranslations |
| int4 (default, in Releases) | 430 MB | about 160 ms | about 1.9 s | 5 English, 9 Korean and the long text differ in wording; no mistranslations |

Medians of 3 runs. On the GPU, int8 took 150–180 ms per sentence and 1.8–2.0 s for the long text; int4 150–190 ms and
2.1–2.4 s (GPU timings vary a lot between runs). An earlier version, unchunked int4 with a scale per 32-element block on
the GPU, took about 90 ms per sentence. The Neural Engine is slower, but leaves the GPU free for games and other
drawing.

## Investigating

- Core AI decides where each operation runs. Instruments' Core AI template (`ane-hw-intervals`) shows whether the
  Neural Engine ran. During development, the environment variable `MPSGRAPH_PRINT_ANE_PLACEMENT_ANALYSIS=1` prints
  the operations sent to the GPU (an MPSGraph debug setting; do not use it in apps).

Converted with torch 2.13.0, coreai-torch 0.4.4, transformers 4.57.1 (`requirements.txt`).
