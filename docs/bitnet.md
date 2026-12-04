# BitNet b1.58 support

## Pinned references and scope

The target is `BitNetForCausalLM` / `model_type: bitnet`, engine id `bitnet-b1.58-2B-4T`. The inspected Microsoft source revision is [`0b341e582afbf9e1011f24744b554c96a3477eb5`](https://github.com/microsoft/BitNet/tree/0b341e582afbf9e1011f24744b554c96a3477eb5). The checkpoint snapshot is [`04c3b9ad9361b824064a1f25ea60a8be9599b127`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/tree/04c3b9ad9361b824064a1f25ea60a8be9599b127), distributed under the model card's MIT license. The independent Transformers implementation used for numerical comparison is pinned to [`d21298b52471723a64d23b607bcf586783b73c6f`](https://github.com/huggingface/transformers/tree/d21298b52471723a64d23b607bcf586783b73c6f) (Apache-2.0). The technical overview is in the [Transformers BitNet model docs](https://huggingface.co/docs/transformers/model_doc/bitnet) and [Microsoft's inference repository](https://github.com/microsoft/BitNet).

The loader supports only this exact packed Safetensors snapshot. It checks the full checkpoint SHA-256 (`8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b`), config, tokenizer, chat-template, and special-token file hashes, then validates serialized names, shapes, dtypes, metadata, and config before assigning tensors. It rejects GGUF and the BF16 master checkpoint. The engine's optional runner uses the pinned Transformers version only for tokenization and chat formatting.

## Verified architecture

The checkpoint config specifies 30 decoder blocks, hidden width 2,560, intermediate width 6,912, 20 query heads, 5 key/value heads, 128 values per head, a 4,096-token context, and a 128,256-token vocabulary. Rotary embeddings use theta 500,000. All normalization layers use RMSNorm with epsilon `1e-5`; the activation is squared ReLU. Input RMSNorm precedes attention and the MLP. The attended heads pass through `attn_sub_norm` before the output projection. The elementwise product `relu(gate)^2 * up` passes through `ffn_sub_norm` before the down projection. Residual connections surround attention and the MLP. The final RMSNorm output is projected through the token embedding matrix: the config ties input embeddings and the language-model head. Linear and norm biases are absent.

The existing BNNMS decoder's session, token validation, KV cache, and cleanup behavior are reused. Its decoder block, RoPE convention, projection shapes, normalization placement, and feedforward function are different, so BitNet has its own model and config. The shared session reports the BitNet architecture and rejects BNNMS adapters. Projection locations are recorded for future review only; no BitNet adapter mathematics or checkpoint compatibility is implied.

## BitLinear and packed storage

The pinned packed checkpoint stores each ternary weight as a 2-bit code, with four output rows interleaved into each `uint8` row. Codes 0, 1, and 2 represent -1, 0, and +1; code 3 is invalid. The projection also carries a BF16 `weight_scale`.

For each token row, the reference path computes `scale = 127 / max(abs(x), 1e-5)`, rounds to nearest-even, clips quantized values to [-128, 127], and dequantizes the values back to the input dtype. It runs PyTorch `linear` against the decoded ternary weights, multiplies by the checkpoint `weight_scale`, and adds no bias. Zero activation rows remain zero. The code follows the pinned [Transformers BitNet integration](https://github.com/huggingface/transformers/blob/d21298b52471723a64d23b607bcf586783b73c6f/src/transformers/integrations/bitnet.py) and architecture implementation.

The downloaded file is 1,178,623,988 bytes. The default `reference` backend retains packed projection weights as `uint8`, expands only the active projection to BF16 for GEMM, and does not keep a full BF16 copy of ternary weights. Optional native CPU backends were added in IE-012; see [native packed execution](ie-012.md). The official I2_S/TL kernels in `bitnet.cpp` and GGUF are not used.

## Qualification results

The checked-in tests use deterministic synthetic fixtures: hand-calculated BitLinear values, activation zero cases, invalid packed codes/configs, a small two-layer GQA decoder, direct equations from the pinned architecture, cached versus full-prefix decoding, context/token rejection, cleanup, and adapter incompatibility. These fixtures verify the implementation contract, not model quality.

The pinned real deployment checkpoint is cached at `.cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127/` (ignored by Git). Its 1,178,623,988-byte model file SHA-256 matches the Hugging Face LFS object. `scripts/qualify_bitnet.py` runs the same chat-template prompt against the independent pinned Transformers implementation, using eager attention so both implementations follow the same reference math. With one CPU thread, the eight-token `User: Hello.<|eot_id|>Assistant:` prefix produced exact reference-backend full logits (max and mean absolute error 0.0); one cached greedy step also matched exactly (same next token ID 9906). The reference check keeps `atol=rtol=0.02` and requires identical greedy IDs. The optional packed backend has a separate BF16 accumulation-order tolerance, detailed in IE-012. A prior comparison against Transformers' default SDPA path had max error 2.125 and mean 0.388 while retaining identical greedy IDs; eager attention is the qualification reference. This is a short deterministic parity check, not a quality benchmark.

The independent reference expands packed weights to BF16 in memory. Run it only when several extra gigabytes of RAM are available. The native engine itself keeps the packed weights. The CLI applies the snapshot's user/assistant chat template and prints only generated text.

### Run BitNet

```bash
python -m pip install -e '.[bitnet]'
hf download microsoft/bitnet-b1.58-2B-4T --revision 04c3b9ad9361b824064a1f25ea60a8be9599b127 --local-dir .cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127
python scripts/qualify_bitnet.py --model .cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127 --threads 1
python scripts/run_bitnet.py --model .cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127 --prompt "Hello" --max-new-tokens 8 --threads 1 --device cpu
```

PowerShell uses the same commands after activating its virtual environment:

```powershell
python -m pip install -e ".[bitnet]"
hf download microsoft/bitnet-b1.58-2B-4T --revision 04c3b9ad9361b824064a1f25ea60a8be9599b127 --local-dir .cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127
python scripts/qualify_bitnet.py --model .cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127 --threads 1
python scripts/run_bitnet.py --model .cache/bitnet/04c3b9ad9361b824064a1f25ea60a8be9599b127 --prompt "Hello" --max-new-tokens 8 --threads 1 --device cpu
```

The optional `--device cuda` selects a working NVIDIA CUDA build; `--device rocm` selects a working HIP build. The loader also checks that the selected accelerator supports BF16, which this checkpoint requires; unsupported devices fail before loading the weights. AMD's current Windows matrix lists FP16 and FP8 data types but does not list BF16, so BitNet GPU inference on Windows AMD is not qualified. This host is Linux, so native Windows execution remains pending.

## Limits

- Packed Microsoft Hugging Face Safetensors only, and only the pinned file hash. No GGUF, BF16 master, alternate BitNet checkpoints, or generic model-config fallback.
- `reference` remains the default; packed native CPU backends require an available C++ compiler.
- Foundation-only inference. BNNMS residual and LoRA adapters remain supported only on `bnnms-decoder-v1`.
- Transformers is an optional dependency for tokenizer/chat-template use and independent reference checks; the engine owns its BitNet forward pass.
- AMD/NVIDIA use is subject to the installed PyTorch backend and device support. CPU inference is the default and requires no GPU runtime.
