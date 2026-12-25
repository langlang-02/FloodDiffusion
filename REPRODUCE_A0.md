# G1 A0 · 30 Hz
Use the sibling repositories FloodDiffusion2 and PartyMimic-latent for downstream training. Use a fresh absolute WORK directory. Set RAW to an authorized extraction of [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) containing g1/csv and metadata (v004 parquet and v002 temporal JSONL). Archive g1.tar.gz SHA256 52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a. Set MJCF to the G1 29-DoF no-hand XML from [the pinned MimicLite submodule](https://github.com/langlang-02/active-adaptation/blob/ab454062971cb62e46f96fd42936dc4cb212a385/active_adaptation/assets/G1/g1_29dof_nohand/g1_29dof_nohand.xml), active-adaptation/active_adaptation/assets/G1/g1_29dof_nohand/g1_29dof_nohand.xml, SHA256 a14d57e597bb31165143947b4f44a23605b302eb3c580ab55328f800d5150d80.
Use Python 3.11 with CUDA PyTorch and four GPUs. Local G1 conversion and metrics helpers from the MoMask G1 adaptation are included under g1/standalone. Set MOMASK_ROOT to an empty directory to force this fallback.

```bash
set -eu
: "${RAW:?}" "${MJCF:?}" "${WORK:?}"
mkdir -p "$WORK"
python -m pip install -r requirements-a0.txt
python prepare_g1_30fps.py --raw-root "$RAW" --mjcf "$MJCF" --output "$WORK/native"
python pack_g1_30fps.py --native "$WORK/native" --output "$WORK/packed"
python tests/validate_a0_30fps_data.py --data "$WORK/packed"
torchrun --standalone --nproc-per-node=4 train_g1_a0_30fps.py --data "$WORK/packed" --output "$WORK/vae" --compile-fk
export G1_PACK="$WORK/packed" G1_VAE="$WORK/vae/best.pt"
```

Expected train/val/test windows 148639/8589/8319. Historical best epoch 700, 33.03 mm action-mean global MPJPE. Test was used for selection and early stopping. This estimate is selection biased. Use the same newly trained checkpoint for both downstream jobs. Independent training can vary.

Official data revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66. Obtain access on the original Hub repository. Keep the g1/csv directory hierarchy and both metadata files.
