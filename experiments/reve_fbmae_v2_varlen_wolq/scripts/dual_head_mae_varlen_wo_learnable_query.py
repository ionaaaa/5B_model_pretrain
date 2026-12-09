
"""Dual-head variable-length REVE MAE (22L+4L) with zero-leakage
short-window FBMAE targets.

Uses a conventional single-path Transformer encoder:
    EEG -> Patch Embedding -> Transformer Encoder
        -> MAE Decoder -> Waveform / Bandpower reconstruction.

The cross-layer learnable-query auxiliary reconstruction branch is removed.

Preserves the REVE encoder architecture and its standard forward path
across variable lengths H in {1, 2, 3, 4, 5, 8, 11, 16, 22, 33}
and channel counts C >= 3.

Strict Zero-Leakage Guarantee:
    When ctx_eeg is supplied for short windows (H in {1, 2, 3}),
    ctx_eeg is ONLY passed to self.target_computer inside its no-grad
    target computation. The Encoder, Decoder, and reconstruction heads
    strictly receive only eeg [B, C, T(H)].
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from einops import repeat
from torch import nn

UPSTREAM_SRC = Path(
    os.environ.get("REVE_UPSTREAM_SRC", Path(__file__).resolve().parent.parent / "upstream" / "src")
).resolve()
if not UPSTREAM_SRC.is_dir():
    raise FileNotFoundError(f"REVE upstream source not found: {UPSTREAM_SRC}")
if str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

from models.backbone import get_backbone
from models.encoder import FourierEmb4D, get_reve_model
from utils.initialization import ConfigInit, init_mae

from bandpower_targets_varlen import (
    BAND_DEFS,
    BandPowerTargetComputer,
    BalancedBandTokenTrajectoryLoss,
)


class TimeFreqTokenHead(nn.Module):
    """Predict per-token 6-band log-power trajectories [B, N, F, K]."""

    def __init__(
        self,
        d_model: int,
        n_bands: int = len(BAND_DEFS),
        frames_per_patch: int = 5,
    ) -> None:
        super().__init__()

        self.n_bands = int(n_bands)
        self.frames_per_patch = int(frames_per_patch)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_bands * self.frames_per_patch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(x)
        b, n, _ = out.shape

        return out.view(
            b,
            n,
            self.n_bands,
            self.frames_per_patch,
        )


class HybridDualHeadMAE(nn.Module):
    """Dual-head asymmetric 4D-MAE without cross-layer auxiliary pooling.

    Architecture:
        1. Visible EEG patches are processed by the REVE Transformer Encoder.
        2. The final-layer encoder representations are projected to the Decoder.
        3. Mask tokens are inserted to restore the full token sequence.
        4. The MAE Decoder reconstructs masked patches through:
             - Waveform reconstruction head
             - Bandpower trajectory reconstruction head

    Only the two primary reconstruction objectives are optimized.

    Strict Zero-Leakage Guarantee:
        For short windows, ctx_eeg is exclusively used by
        self.target_computer to compute spectral targets.
        It never enters the Encoder, Decoder, or reconstruction heads.

    Cross-node optimization:
        Launches a single non-blocking 7-float all_reduce(SUM, async_op=True)
        for [6 band valid counts, wave_count] before the Transformer.
    """

    def __init__(self, config) -> None:
        super().__init__()

        self.config = config

        # ``init_mae`` is shared with the legacy learnable-query model and
        # unconditionally reads ``model.token_avg``.  This model deliberately
        # has no learnable query, so expose the shared initializer interface as
        # explicitly disabled without creating ``cls_query_token``.
        if bool(getattr(config, "token_avg", False)):
            raise ValueError(
                "HybridDualHeadMAE without a learnable query does not support "
                "token_avg=True"
            )
        self.token_avg = False
        self.token_avg_lambda = 0.0

        self.masking_ratio = float(config.decoder.masking.ratio)

        if not (0.0 < self.masking_ratio < 1.0):
            raise ValueError(
                f"masking_ratio must be in (0, 1), "
                f"got {self.masking_ratio}"
            )

        # ------------------------------------------------------------
        # 1. Encoder
        # ------------------------------------------------------------
        self.encoder = get_reve_model(config, checkpoint=None)

        encoder_dim = self.encoder.embed_dim
        pixel_values_per_patch = self.encoder.patch_size

        # ------------------------------------------------------------
        # 2. MAE Decoder
        # ------------------------------------------------------------
        self.decoder = get_backbone(config.decoder.transformer)

        decoder_dim = self.decoder.dim

        self.mask_token = nn.Parameter(
            torch.randn(decoder_dim)
        )

        self.enc_to_dec = (
            nn.Linear(encoder_dim, decoder_dim)
            if encoder_dim != decoder_dim
            else nn.Identity()
        )

        self.pos_enc_to_dec = (
            nn.Linear(encoder_dim, decoder_dim)
            if encoder_dim != decoder_dim
            else nn.Identity()
        )

        # ------------------------------------------------------------
        # 3. Primary reconstruction heads
        # ------------------------------------------------------------
        self.to_pixels = nn.Linear(
            decoder_dim,
            pixel_values_per_patch,
        )

        self.to_bandpower = TimeFreqTokenHead(
            decoder_dim,
            n_bands=len(BAND_DEFS),
            frames_per_patch=5,
        )

        # ------------------------------------------------------------
        # 4. Primary loss configuration
        # ------------------------------------------------------------
        self.tf_lambda = float(config.tf_lambda)

        # ------------------------------------------------------------
        # 5. Target computation and loss
        # ------------------------------------------------------------
        self.target_computer = BandPowerTargetComputer()

        self.band_criterion = BalancedBandTokenTrajectoryLoss()

        self.init_weights()

    def init_weights(self) -> None:
        config_megatron = ConfigInit(**vars(self.config.init))

        init_mae(self, config_megatron)

        # Initialize the frequency reconstruction head.
        linears = [
            m
            for m in self.to_bandpower.modules()
            if isinstance(m, nn.Linear)
        ]

        for idx, mod in enumerate(linears):
            nn.init.trunc_normal_(
                mod.weight,
                mean=0.0,
                std=0.02,
                a=-0.06,
                b=0.06,
            )

            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

            if idx == len(linears) - 1:
                mod.weight.data.mul_(0.5)

    def forward(
        self,
        eeg: torch.Tensor,
        pos: torch.Tensor,
        b_m: torch.Tensor | None = None,
        b_u: torch.Tensor | None = None,
        sample_valid: torch.Tensor | None = None,
        ctx_eeg: torch.Tensor | None = None,
        ctx_offsets: torch.Tensor | None = None,
        ctx_valid: torch.Tensor | None = None,
        return_details: bool = False,
        distributed_sync: bool | None = None,
        return_reconstructions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:

        device = eeg.device

        # ------------------------------------------------------------
        # 1. Patchify EEG
        # ------------------------------------------------------------
        patches = eeg.unfold(
            dimension=2,
            size=self.encoder.patch_size,
            step=(
                self.encoder.patch_size
                - self.encoder.overlap_size
            ),
        )

        batch, c, h, _ = patches.shape

        patches = patches.reshape(
            batch,
            c * h,
            self.encoder.patch_size,
        )

        num_patches = c * h

        # ------------------------------------------------------------
        # 2. Compute frequency targets
        #
        # ctx_eeg is used ONLY for target computation.
        # ------------------------------------------------------------
        tf_targets, tf_valid = self.target_computer(
            eeg,
            h,
            ctx_eeg=ctx_eeg,
            ctx_offsets=ctx_offsets,
            ctx_valid=ctx_valid,
        )

        # ------------------------------------------------------------
        # 3. Positional encoding and patch embedding
        # ------------------------------------------------------------
        if self.training:
            pos = (
                pos
                + torch.randn(
                    (c, 3),
                    device=pos.device,
                    dtype=pos.dtype,
                )
                * self.encoder.noise_ratio
            )

        pos_4d = FourierEmb4D.add_time_patch(pos, h)

        pos_embed = self.encoder.ln(
            self.encoder.fourier4d(pos_4d)
            + self.encoder.mlp4d(pos_4d)
        )

        tokens = (
            self.encoder.to_patch_embedding(patches)
            + pos_embed
        )

        # ------------------------------------------------------------
        # 4. Masking
        # ------------------------------------------------------------
        if b_m is None:
            num_masked = max(
                1,
                min(
                    num_patches - 1,
                    int(self.masking_ratio * num_patches),
                ),
            )

            if self.training:
                rand_indices = torch.rand(
                    batch,
                    num_patches,
                    device=device,
                ).argsort(dim=-1)

            else:
                gen = torch.Generator(device=device)
                gen.manual_seed(42)

                rand_indices = (
                    torch.rand(
                        num_patches,
                        generator=gen,
                        device=device,
                    )
                    .unsqueeze(0)
                    .repeat(batch, 1)
                    .argsort(dim=-1)
                )

            masked_indices = rand_indices[:, :num_masked]
            unmasked_indices = rand_indices[:, num_masked:]

        else:
            num_masked = b_m.shape[1]

            masked_indices = b_m
            unmasked_indices = b_u

        batch_range = torch.arange(
            batch,
            device=device,
        )[:, None]

        tokens = tokens[
            batch_range,
            unmasked_indices,
        ]

        masked_patches = patches[
            batch_range,
            masked_indices,
        ]

        masked_tf_targets = tf_targets[
            batch_range,
            masked_indices,
        ]

        masked_tf_valid = tf_valid[
            batch_range,
            masked_indices,
        ]

        # ------------------------------------------------------------
        # 5. Validity masks
        # ------------------------------------------------------------
        # Exclude zeroed dead patches from both waveform and
        # spectral reconstruction losses.
        masked_wave_valid = (
            masked_patches.detach().abs().amax(dim=-1) > 0.0
        )

        if sample_valid is not None:
            sample_valid_b = sample_valid.to(
                device=device,
                dtype=torch.bool,
            )

            masked_wave_valid = (
                masked_wave_valid
                & sample_valid_b[:, None]
            )

            masked_tf_valid = (
                masked_tf_valid
                & sample_valid_b[:, None, None]
            )

        masked_tf_valid = (
            masked_tf_valid
            & masked_wave_valid[:, :, None]
        )

        masked_wave_valid_f = masked_wave_valid.float()

        local_wave_count = (
            masked_wave_valid_f.sum()
            * float(self.encoder.patch_size)
        )

        # ------------------------------------------------------------
        # 6. Distributed global valid counts
        # ------------------------------------------------------------
        sync_bands = (
            self.training
            if distributed_sync is None
            else bool(distributed_sync)
        )

        sync_vec: torch.Tensor | None = None
        counts_work = None

        is_dist_sync = bool(
            sync_bands
            and dist.is_available()
            and dist.is_initialized()
        )

        if is_dist_sync:
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ),
            ):
                sync_vec = torch.empty(
                    7,
                    device=device,
                    dtype=torch.float32,
                )

                sync_vec[:6] = (
                    masked_tf_valid.float().sum(dim=(0, 1))
                    * float(
                        self.target_computer.frames_per_patch
                    )
                )

                sync_vec[6] = local_wave_count.float()

                counts_work = dist.all_reduce(
                    sync_vec,
                    op=dist.ReduceOp.SUM,
                    async_op=True,
                )

        # ------------------------------------------------------------
        # 7. Standard single-path Transformer Encoder
        #
        # No intermediate-layer collection.
        # No cross-layer concatenation.
        # No learnable query.
        # ------------------------------------------------------------
        encoded_tokens = self.encoder.transformer(tokens)

        # ------------------------------------------------------------
        # 8. MAE Decoder input construction
        # ------------------------------------------------------------
        decoder_tokens_proj = self.enc_to_dec(encoded_tokens)

        decoder_pos_emb = self.pos_enc_to_dec(
            pos_embed.reshape(batch, num_patches, -1)
        ).to(dtype=decoder_tokens_proj.dtype)

        unmasked_decoder_tokens = (
            decoder_tokens_proj
            + decoder_pos_emb[
                batch_range,
                unmasked_indices,
            ]
        )

        mask_tokens = (
            repeat(
                self.mask_token,
                "d -> b n d",
                b=batch,
                n=num_masked,
            ).to(dtype=unmasked_decoder_tokens.dtype)
            + decoder_pos_emb[
                batch_range,
                masked_indices,
            ]
        )

        decoder_tokens = torch.zeros(
            batch,
            num_patches,
            self.decoder.dim,
            device=device,
            dtype=unmasked_decoder_tokens.dtype,
        )

        decoder_tokens[
            batch_range,
            unmasked_indices,
        ] = unmasked_decoder_tokens

        decoder_tokens[
            batch_range,
            masked_indices,
        ] = mask_tokens

        # ------------------------------------------------------------
        # 9. MAE Decoder
        # ------------------------------------------------------------
        decoded_tokens = self.decoder(decoder_tokens)

        decoded_masked = decoded_tokens[
            batch_range,
            masked_indices,
        ]

        # ------------------------------------------------------------
        # 10. Primary reconstruction predictions
        # ------------------------------------------------------------
        pred_pixel_values = self.to_pixels(decoded_masked)

        pred_band_values = self.to_bandpower(decoded_masked)

        # ------------------------------------------------------------
        # 11. Synchronize global valid counts
        # ------------------------------------------------------------
        pre_global_counts: torch.Tensor | None = None

        if counts_work is not None and sync_vec is not None:
            counts_work.wait()

            pre_global_counts = sync_vec[:6]
            global_wave_count = sync_vec[6]

            world_scale = float(dist.get_world_size())

        else:
            global_wave_count = local_wave_count.float()
            world_scale = 1.0

        # ------------------------------------------------------------
        # 12. Primary waveform reconstruction loss
        # ------------------------------------------------------------
        with torch.autocast(
            device_type=device.type,
            enabled=False,
        ):
            wave_abs_sum_t = (
                (
                    pred_pixel_values.float()
                    - masked_patches.float()
                ).abs()
                * masked_wave_valid_f[:, :, None]
            ).sum()

            loss_wave = (
                wave_abs_sum_t
                * (
                    world_scale
                    / global_wave_count.clamp_min(1.0)
                )
            )

        # ------------------------------------------------------------
        # 13. Primary frequency reconstruction loss
        # ------------------------------------------------------------
        loss_band, band_sq_err, band_valid_counts = (
            self.band_criterion(
                pred_band_values,
                masked_tf_targets,
                masked_tf_valid,
                distributed_sync=(
                    False
                    if pre_global_counts is not None
                    else sync_bands
                ),
                precomputed_global_counts=pre_global_counts,
            )
        )

        # ------------------------------------------------------------
        # 14. Total loss: primary objectives only
        # ------------------------------------------------------------
        total_loss = (
            loss_wave
            + self.tf_lambda * loss_band
        )

        if not return_details:
            return total_loss

        # ------------------------------------------------------------
        # 15. Training / validation details
        # ------------------------------------------------------------
        wave_abs_sum = wave_abs_sum_t.detach().double()

        wave_count = local_wave_count.detach().double()

        possible_band_frames = (
            masked_wave_valid_f.detach().double().sum()
            * float(
                self.target_computer.frames_per_patch
            )
        )

        details: dict[str, torch.Tensor] = {
            "loss_wave": loss_wave.detach(),
            "loss_band": loss_band.detach(),
            "wave_abs_sum": wave_abs_sum,
            "wave_count": wave_count,
            "band_sq_err": band_sq_err,
            "band_valid_counts": band_valid_counts,
            "possible_band_frames": possible_band_frames,
        }

        if return_reconstructions:
            details["pred_pixel_values"] = (
                pred_pixel_values.detach()
            )

            details["masked_patches"] = (
                masked_patches.detach()
            )

            details["masked_wave_valid"] = (
                masked_wave_valid.detach()
            )

            details["pred_band_values"] = (
                pred_band_values.detach()
            )

            details["masked_tf_targets"] = (
                masked_tf_targets.detach()
            )

            details["masked_tf_valid"] = (
                masked_tf_valid.detach()
            )

        return total_loss, details
