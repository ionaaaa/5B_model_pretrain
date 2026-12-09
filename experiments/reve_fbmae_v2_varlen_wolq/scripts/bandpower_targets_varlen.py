"""GPU-native 6-band log-power trajectory targets and balanced masked loss for variable-length 200 Hz REVE.

Supports two mathematically consistent modes inside `@torch.no_grad()`:
  1. Standard in-window mode (`ctx_eeg is None`, used for `H >= 4`, T >= 740 samples):
     Identical to Combo B — single STFT + GEMM over `eeg`, dropping 5 boundary frames each side,
     and per-(channel, band) temporal Z-score over interior frames.
  2. Zero-leakage parent-context mode (`ctx_eeg is not None`, used for short windows `H in {1, 2, 3}`):
     Computes STFT and local 10s background `(mean_bg, std_bg)` on `ctx_eeg [B, C, T_ctx]` (T_ctx >= 1000)
     inside `@torch.no_grad()`, then slices the exact `H` target patches starting at `ctx_offsets[b]`.
     The REVE Encoder and waveform head NEVER receive `ctx_eeg`.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

BAND_DEFS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma_low", 30.0, 45.0),
    ("gamma_high", 45.0, 75.0),
)
BAND_NAMES: tuple[str, ...] = tuple(name for name, _, _ in BAND_DEFS)
NOTCH_EXCLUSIONS_HZ: tuple[tuple[float, float], ...] = ((48.5, 51.5), (58.5, 61.5))


class BandPowerTargetComputer(nn.Module):
    """Compute per-(channel, band) z-scored 6-band log-power trajectories on GPU via chunked STFT + GEMM.

    Matches REVE's 200 Hz patching geometry (`patch_size=200`, `step=180`, `hop_length=20`, `n_fft=256`).
    Center-padded boundary frames `[0..4]` and `[-5..]` are dropped before statistics and indexing;
    `gamma_high` excludes 50 Hz (`[48.5, 51.5]`) and 60 Hz (`[58.5, 61.5]`) mains bands (31 clean bins).
    """

    def __init__(
        self,
        sfreq: float = 200.0,
        n_fft: int = 256,
        win_length: int = 200,
        hop_length: int = 20,
        patch_step_hops: int = 9,
        patch_hop_offsets: tuple[int, ...] = (1, 3, 5, 7, 9),
        eps: float = 1e-12,
        stft_chunk_rows: int = 16384,
        band_defs: tuple[tuple[str, float, float], ...] = BAND_DEFS,
        notch_exclusions_hz: tuple[tuple[float, float], ...] = NOTCH_EXCLUSIONS_HZ,
    ) -> None:
        super().__init__()
        self.sfreq = float(sfreq)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.patch_step_hops = int(patch_step_hops)
        self.frames_per_patch = len(patch_hop_offsets)
        self.eps = float(eps)
        self.stft_chunk_rows = int(stft_chunk_rows)
        self.band_defs = tuple(band_defs)
        self.notch_exclusions_hz = tuple(notch_exclusions_hz)
        self.n_bands = len(self.band_defs)

        hann_window = torch.hann_window(self.win_length, dtype=torch.float32)
        freqs = torch.fft.rfftfreq(self.n_fft, d=1.0 / self.sfreq)
        onesided_scale = torch.where(
            (freqs > 0.0) & (freqs < self.sfreq * 0.5),
            2.0,
            1.0,
        ) / (hann_window.square().sum() * self.sfreq)

        proj_rows = []
        bin_counts = []
        for name, f_low, f_high in self.band_defs:
            mask = (freqs >= f_low) & (freqs < f_high)
            if name == "gamma_high":
                for n_low, n_high in self.notch_exclusions_hz:
                    mask = mask & ~((freqs >= n_low) & (freqs <= n_high))
            count = int(mask.sum().item())
            if count == 0:
                raise ValueError(f"Frequency band {name} [{f_low}, {f_high}) Hz has zero FFT bins")
            bin_counts.append(count)
            proj_rows.append((mask.float() * onesided_scale) / float(count))
        self.band_bin_counts = tuple(bin_counts)

        ref_mask = (freqs >= 1.0) & (freqs < 45.0)
        ref_count = int(ref_mask.sum().item())
        if ref_count == 0:
            raise ValueError("Reference band [1.0, 45.0) Hz has zero FFT bins")
        proj_rows.append((ref_mask.float() * onesided_scale) / float(ref_count))

        self.register_buffer("hann_window", hann_window, persistent=False)
        self.register_buffer("proj_weight", torch.stack(proj_rows, dim=0), persistent=False)
        self.register_buffer(
            "patch_hop_offsets",
            torch.tensor(patch_hop_offsets, dtype=torch.long),
            persistent=False,
        )

    def _stft_band_zscore_chunked(self, x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute interior z-scored 6-band log-power `[N, F, M_int]` and `band_valid [N, F]` with bounded VRAM."""
        n_rows, t_len = x_2d.shape
        # Predict interior STFT frame count: center=True gives floor(t_len / hop_length) + 1 frames.
        total_frames = (t_len // self.hop_length) + 1
        m_int = total_frames - 10
        if m_int <= 1:
            return (
                torch.zeros((n_rows, self.n_bands, max(1, m_int)), device=x_2d.device, dtype=torch.float32),
                torch.zeros((n_rows, self.n_bands), device=x_2d.device, dtype=torch.bool),
            )

        chunk = max(1, self.stft_chunk_rows)
        if n_rows <= chunk:
            return self._stft_band_zscore_block(x_2d)

        z_out = torch.empty((n_rows, self.n_bands, m_int), device=x_2d.device, dtype=torch.float32)
        v_out = torch.empty((n_rows, self.n_bands), device=x_2d.device, dtype=torch.bool)
        for s in range(0, n_rows, chunk):
            e = min(n_rows, s + chunk)
            z_blk, v_blk = self._stft_band_zscore_block(x_2d[s:e])
            z_out[s:e] = z_blk
            v_out[s:e] = v_blk
        return z_out, v_out

    def _stft_band_zscore_block(self, x_blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.stft(
            x_blk.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()
        interior_end = spec.shape[-1] - 5
        if interior_end <= 6:
            n_rows = x_blk.shape[0]
            return (
                torch.zeros((n_rows, self.n_bands, 1), device=x_blk.device, dtype=torch.float32),
                torch.zeros((n_rows, self.n_bands), device=x_blk.device, dtype=torch.bool),
            )
        power = power[:, :, 5:interior_end]
        band_and_ref = torch.matmul(self.proj_weight, power)
        band_psd = band_and_ref[:, : self.n_bands, :]
        inband_ref = band_and_ref[:, self.n_bands :, :].mean(dim=-1)

        log_bp = torch.log(band_psd + self.eps)
        std_t, mean_t = torch.std_mean(log_bp, dim=-1, keepdim=True, correction=0)
        band_valid = (band_psd.mean(dim=-1) > (1e-7 * inband_ref).clamp_min(1e-10)) & (
            std_t.squeeze(-1) > 1e-4
        )
        z_bp = ((log_bp - mean_t) / std_t.clamp_min(1e-5)).clamp_(-10.0, 10.0)
        z_bp = z_bp * band_valid.unsqueeze(-1).float()
        return z_bp, band_valid

    @torch.no_grad()
    def forward(
        self,
        eeg: torch.Tensor,
        num_time_patches: int,
        ctx_eeg: torch.Tensor | None = None,
        ctx_offsets: torch.Tensor | None = None,
        ctx_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute channel-major masked targets `[B, C*H, F, K]` and band validity `[B, C*H, F]`."""
        b, c, t = eeg.shape
        h = int(num_time_patches)
        device = eeg.device

        with torch.autocast(device_type=device.type, enabled=False):
            patch_starts = self.patch_step_hops * torch.arange(h, device=device, dtype=torch.long)
            base_hops = (patch_starts[:, None] + self.patch_hop_offsets[None, :]).reshape(-1)  # [H * K]

            if ctx_eeg is not None:
                if ctx_offsets is None:
                    raise ValueError("ctx_offsets is required whenever ctx_eeg is provided")
                cb, cc, t_ctx = ctx_eeg.shape
                if cb != b or cc != c:
                    raise ValueError(f"ctx_eeg shape {(cb, cc, t_ctx)} incompatible with eeg {(b, c, t)}")
                if t_ctx < 1000:
                    # Context too short for stable background stats; gracefully zero out band validity.
                    return (
                        torch.zeros((b, c * h, self.n_bands, self.frames_per_patch), device=device, dtype=torch.float32),
                        torch.zeros((b, c * h, self.n_bands), device=device, dtype=torch.bool),
                    )
                # Phase-align each example's parent context to `ctx_offsets[b] % hop_length` on GPU while
                # preserving full `t_ctx` at `phase == 0` (keeps right-edge interior frame at sample 1900!).
                offs_long = ctx_offsets.to(device=device, dtype=torch.long).clamp(min=0, max=max(0, t_ctx - t))
                phase = offs_long % self.hop_length  # [B] in [0, hop_length - 1]
                t_idx = (phase[:, None, None] + torch.arange(t_ctx, device=device, dtype=torch.long)[None, None, :]).clamp(
                    max=t_ctx - 1
                )
                ctx_aligned = torch.gather(ctx_eeg, dim=-1, index=t_idx.expand(b, c, t_ctx))

                x_ctx = ctx_aligned.reshape(b * c, t_ctx)
                z_bp, band_valid = self._stft_band_zscore_chunked(x_ctx)
                m_int = z_bp.shape[-1]
                z_bp_5d = z_bp.view(b, c, self.n_bands, m_int)

                frame_offs = torch.div(offs_long, self.hop_length, rounding_mode="floor")  # exact integer hops [B]
                max_idx = torch.where(phase == 0, m_int - 1, max(0, m_int - 2))[:, None]  # [B, 1]
                hop_idx = torch.minimum(
                    (frame_offs[:, None] + base_hops[None, :] - 5).clamp(min=0),
                    max_idx,
                )  # [B, H*K]
                gather_idx = hop_idx[:, None, None, :].expand(b, c, self.n_bands, h * self.frames_per_patch)
                sampled = torch.gather(z_bp_5d, dim=-1, index=gather_idx)  # [B, C, F, H*K]

                targets = (
                    sampled.view(b, c, self.n_bands, h, self.frames_per_patch)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(b, c * h, self.n_bands, self.frames_per_patch)
                    .contiguous()
                )
                bv = band_valid.view(b, c, 1, self.n_bands)
                if ctx_valid is not None:
                    cv = ctx_valid.to(device=device, dtype=torch.bool).view(b, 1, 1, 1)
                    bv = bv & cv
                    targets = targets * cv.float()
                valid_mask = bv.expand(b, c, h, self.n_bands).reshape(b, c * h, self.n_bands).contiguous()
                return targets, valid_mask

            # Standard in-window mode (H >= 4, or isolated short segment with no parent context).
            if ((t // self.hop_length) + 1 - 10) <= 1:
                return (
                    torch.zeros((b, c * h, self.n_bands, self.frames_per_patch), device=device, dtype=torch.float32),
                    torch.zeros((b, c * h, self.n_bands), device=device, dtype=torch.bool),
                )

            x = eeg.reshape(b * c, t)
            z_bp, band_valid = self._stft_band_zscore_chunked(x)
            hop_idx = (base_hops - 5).clamp(min=0, max=z_bp.shape[-1] - 1)
            sampled = z_bp.index_select(-1, hop_idx)
            targets = (
                sampled.view(b, c, self.n_bands, h, self.frames_per_patch)
                .permute(0, 1, 3, 2, 4)
                .reshape(b, c * h, self.n_bands, self.frames_per_patch)
                .contiguous()
            )
            valid_mask = (
                band_valid.view(b, c, 1, self.n_bands)
                .expand(b, c, h, self.n_bands)
                .reshape(b, c * h, self.n_bands)
                .contiguous()
            )
            return targets, valid_mask


class BalancedBandTokenTrajectoryLoss(nn.Module):
    """Band-balanced MSE in float32 using global valid-frame denominators (supports async pre-reduced counts)."""

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        band_valid_mask: torch.Tensor,
        distributed_sync: bool = False,
        precomputed_global_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=pred.device.type, enabled=False):
            valid = band_valid_mask.float()
            frames_per_patch = float(pred.shape[-1])
            sq_err = (pred.float() - target.float()).square() * valid.unsqueeze(-1)
            sq_err_sum = sq_err.sum(dim=(0, 1, 3))
            valid_counts = valid.sum(dim=(0, 1)) * frames_per_patch

            if precomputed_global_counts is not None:
                global_counts = precomputed_global_counts.float()
                world = float(dist.get_world_size()) if (dist.is_available() and dist.is_initialized()) else 1.0
                per_band_loss = sq_err_sum * (world / global_counts.clamp_min(1.0))
                active_mask = (global_counts > 0.0).float()
            elif distributed_sync and dist.is_available() and dist.is_initialized():
                global_counts = valid_counts.detach().clone()
                dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
                world = float(dist.get_world_size())
                per_band_loss = sq_err_sum * (world / global_counts.clamp_min(1.0))
                active_mask = (global_counts > 0.0).float()
            else:
                per_band_loss = sq_err_sum / valid_counts.clamp_min(1.0)
                active_mask = (valid_counts > 0.0).float()

            total_loss = (per_band_loss * active_mask).sum() / active_mask.sum().clamp_min(1.0)
            return total_loss, sq_err_sum.detach(), valid_counts.detach()
