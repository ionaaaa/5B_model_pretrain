# Awakening layer-9 embedding cosine analysis

This tool is intentionally separate from the pretraining and downstream
training pipelines. It reads an existing processed Awakening Lance part and a
50M checkpoint, exports the first 1,000 sample embeddings from Transformer
block 9, and computes their full pairwise cosine-similarity matrix.

Conventions:

- "block 9" is human/1-based numbering, so its Python index is `8`.
- Token embeddings are pooled with a `token_valid_mask`-weighted mean.
- The input row order is preserved; no split or shuffle is applied.
- The checkpoint must declare `ffn_bias=False`, and the instantiated model is
  checked to ensure both FFN projections in every block have no bias.

Run this from the `EEG_pretrain` repository on the mounted training machine:

```bash
python analysis_tools/awakening_layer9_cosine/export_embeddings.py \
  --data /mnt/tos/dataset/Awakening/part_00000000_00010000.lance \
  --checkpoint /mnt/cfs/jianyu/5B_model_pretrain/runs/50m_bias_false_v3/20261206_091017/checkpoints/pretrain_checkpoint_3.pt \
  --output-dir outputs/awakening_50m_bias_false_ckpt3_layer9_first1000 \
  --num-samples 1000 \
  --layer 9 \
  --batch-size 8 \
  --device cuda
```

Outputs:

- `embeddings.pt`: embeddings plus row metadata and provenance.
- `embeddings.npy`: `[1000, 512]` float32 array.
- `cosine_similarity.pt`: `[1000, 1000]` float32 tensor.
- `cosine_similarity.npy`: the same matrix as NumPy.
- `summary.json`: validation and off-diagonal similarity statistics.
