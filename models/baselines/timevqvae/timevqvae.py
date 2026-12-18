"""TimeVQVAE baseline.

Wraps the dual-branch VQ-VAE (Stage 1) and the LF/HF MaskGIT prior (Stage 2)
behind the ``BaselineBase`` contract used by ``utils.baseline_trainer``.

Stage handling:
  - Steps in [0, ``stage1_steps``): VQ-VAE reconstruction loss; only
    VQ-VAE parameters get gradients.
  - Steps >= ``stage1_steps``:        MaskGIT masked-token-prediction loss
    (cross-entropy on LF + HF priors); VQ-VAE is frozen.

Class-conditional generation: MaskGIT iterative decoding (LF first, then HF
conditioned on LF), then VQ-VAE decoders convert tokens back to (B, T, F).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from models.baselines.baseline_base import BaselineBase
from models.baselines.timevqvae.maskgit import MaskGIT, PriorModelConfig
from models.baselines.timevqvae.utils import freeze, unfreeze
from models.baselines.timevqvae.vqvae import VQVAE


# ---------------------------------------------------------------------------
# TimeVQVAE
# ---------------------------------------------------------------------------

class TimeVQVAE(BaselineBase):
    """Two-stage VQ-VAE + MaskGIT baseline.

    Inputs/outputs follow the rest of ``models.baselines``: data is
    ``(B, T, F)`` with float dtype; ``sample`` returns ``(B, T, F)``
    plus ``(B,)`` long labels.
    """

    def __init__(
        self,
        seq_length: int,
        feature_size: int,
        num_classes: int,
        # ---- VQ-VAE ----
        n_fft: int = 4,
        init_dim: int = 4,
        hid_dim: int = 128,
        downsampled_width_l: int = 8,
        downsampled_width_h: int = 32,
        encoder_n_resnet_blocks: int = 2,
        decoder_n_resnet_blocks: int = 2,
        codebook_size_l: int = 1024,
        codebook_size_h: int = 1024,
        codebook_dim: int = 8,
        kmeans_init: bool = True,
        # ---- MaskGIT ----
        transformer_embedding_dim: int = 32,
        lf_prior_hidden_dim: int = 128,
        lf_prior_n_layers: int = 4,
        lf_prior_heads: int = 2,
        lf_prior_ff_mult: int = 1,
        lf_prior_use_rmsnorm: bool = True,
        lf_prior_p_unconditional: float = 0.2,
        lf_prior_model_dropout: float = 0.3,
        lf_prior_emb_dropout: float = 0.3,
        hf_prior_hidden_dim: int = 32,
        hf_prior_n_layers: int = 1,
        hf_prior_heads: int = 1,
        hf_prior_ff_mult: int = 1,
        hf_prior_use_rmsnorm: bool = True,
        hf_prior_p_unconditional: float = 0.2,
        hf_prior_model_dropout: float = 0.3,
        hf_prior_emb_dropout: float = 0.3,
        lf_choice_temperature: float = 10.0,
        hf_choice_temperature: float = 0.0,
        lf_num_sampling_steps: int = 10,
        hf_num_sampling_steps: int = 10,
        cfg_scale: float = 1.0,
        # ---- Training schedule ----
        stage1_steps: int = 20_000,
        lr_stage1: float = 5.0e-3,
        lr_stage2: float = 5.0e-3,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.feature_size = int(feature_size)
        self.num_classes = int(num_classes)
        self.stage1_steps = int(stage1_steps)
        self.lr_stage1 = float(lr_stage1)
        self.lr_stage2 = float(lr_stage2)
        self.weight_decay = float(weight_decay)

        self.vqvae = VQVAE(
            in_channels=feature_size,
            input_length=seq_length,
            n_fft=n_fft,
            init_dim=init_dim,
            hid_dim=hid_dim,
            downsampled_width_l=downsampled_width_l,
            downsampled_width_h=downsampled_width_h,
            encoder_n_resnet_blocks=encoder_n_resnet_blocks,
            decoder_n_resnet_blocks=decoder_n_resnet_blocks,
            codebook_size_l=codebook_size_l,
            codebook_size_h=codebook_size_h,
            kmeans_init=kmeans_init,
            codebook_dim=codebook_dim,
        )

        # MaskGIT needs the encoder's output H/W; VQVAEEncoder fills these
        # buffers on the first forward pass. Run a dummy encoder pass now so
        # the prior transformers can be sized correctly at __init__ time.
        with torch.no_grad():
            dummy = torch.zeros(1, feature_size, seq_length)
            self.vqvae.init_token_dims(dummy)

        lf_prior_cfg = PriorModelConfig(
            hidden_dim=lf_prior_hidden_dim,
            n_layers=lf_prior_n_layers,
            heads=lf_prior_heads,
            ff_mult=lf_prior_ff_mult,
            use_rmsnorm=lf_prior_use_rmsnorm,
            p_unconditional=lf_prior_p_unconditional,
            model_dropout=lf_prior_model_dropout,
            emb_dropout=lf_prior_emb_dropout,
        )
        hf_prior_cfg = PriorModelConfig(
            hidden_dim=hf_prior_hidden_dim,
            n_layers=hf_prior_n_layers,
            heads=hf_prior_heads,
            ff_mult=hf_prior_ff_mult,
            use_rmsnorm=hf_prior_use_rmsnorm,
            p_unconditional=hf_prior_p_unconditional,
            model_dropout=hf_prior_model_dropout,
            emb_dropout=hf_prior_emb_dropout,
        )

        self.maskgit = MaskGIT(
            vqvae=self.vqvae,
            lf_choice_temperature=lf_choice_temperature,
            hf_choice_temperature=hf_choice_temperature,
            lf_num_sampling_steps=lf_num_sampling_steps,
            hf_num_sampling_steps=hf_num_sampling_steps,
            lf_codebook_size=codebook_size_l,
            hf_codebook_size=codebook_size_h,
            transformer_embedding_dim=transformer_embedding_dim,
            lf_prior_model_config=lf_prior_cfg,
            hf_prior_model_config=hf_prior_cfg,
            classifier_free_guidance_scale=cfg_scale,
            n_classes=num_classes,
        )

    # ------------------------------------------------------------------
    # I/O conventions
    # ------------------------------------------------------------------
    @staticmethod
    def _btf_to_bcl(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).contiguous()

    @staticmethod
    def _bcl_to_btf(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).contiguous()

    # ------------------------------------------------------------------
    # Optimizers
    # ------------------------------------------------------------------
    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        opt_vqvae = torch.optim.AdamW(
            self.vqvae.parameters(), lr=self.lr_stage1, weight_decay=self.weight_decay,
        )
        prior_params = [
            *self.maskgit.transformer_l.parameters(),
            *self.maskgit.transformer_h.parameters(),
        ]
        opt_maskgit = torch.optim.AdamW(
            prior_params, lr=self.lr_stage2, weight_decay=self.weight_decay,
        )
        return [opt_vqvae, opt_maskgit]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _training_step_stage1(self, batch_bcl: torch.Tensor, opt: torch.optim.Optimizer) -> Dict[str, float]:
        unfreeze(self.vqvae)
        self.vqvae.train()
        out = self.vqvae(batch_bcl)
        recons = out.recons_loss["LF.time"] + out.recons_loss["HF.time"]
        vq_l = out.vq_losses["LF"]["loss"]
        vq_h = out.vq_losses["HF"]["loss"]
        if isinstance(vq_l, torch.Tensor):
            vq_l = vq_l.squeeze()
        if isinstance(vq_h, torch.Tensor):
            vq_h = vq_h.squeeze()
        loss = recons + vq_l + vq_h

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {
            "stage1/loss": float(loss.item()),
            "stage1/recons_lf": float(out.recons_loss["LF.time"].item()),
            "stage1/recons_hf": float(out.recons_loss["HF.time"].item()),
            "stage1/perplexity_lf": float(out.perplexities["LF"].item()),
            "stage1/perplexity_hf": float(out.perplexities["HF"].item()),
        }

    def _training_step_stage2(
        self, batch_bcl: torch.Tensor, labels: torch.Tensor, opt: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        freeze(self.vqvae)
        self.vqvae.eval()
        self.maskgit.transformer_l.train()
        self.maskgit.transformer_h.train()

        class_condition = labels.long().view(-1, 1)
        losses = self.maskgit(batch_bcl, class_condition)
        total = losses.total_mask_prediction_loss

        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        return {
            "stage2/loss": float(total.item()),
            "stage2/mask_pred_lf": float(losses.mask_pred_loss_l.item()),
            "stage2/mask_pred_hf": float(losses.mask_pred_loss_h.item()),
        }

    def training_step(
        self,
        batch: torch.Tensor,
        labels: torch.Tensor,
        optimizers: List[torch.optim.Optimizer],
        global_step: int,
    ) -> Dict[str, float]:
        opt_vqvae, opt_maskgit = optimizers
        x_bcl = self._btf_to_bcl(batch)

        if global_step < self.stage1_steps:
            return self._training_step_stage1(x_bcl, opt_vqvae)
        return self._training_step_stage2(x_bcl, labels, opt_maskgit)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _decode_tokens_to_bcl(self, token_ids_l: torch.Tensor, token_ids_h: torch.Tensor) -> torch.Tensor:
        xhat_l = self.maskgit.decode_token_ind_to_timeseries(token_ids_l, frequency="lf")
        xhat_h = self.maskgit.decode_token_ind_to_timeseries(token_ids_h, frequency="hf")
        return xhat_l + xhat_h

    @torch.no_grad()
    def sample(
        self,
        n_samples_per_class: Dict[int, int],
        device: torch.device,
        sample_batch_size: int = 64,
        partial_save_path: Optional[str] = None,
        log_every_steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        grids: List[torch.Tensor] = []
        labels_out: List[torch.Tensor] = []
        total_chunks = sum(
            math.ceil(n / sample_batch_size) for n in n_samples_per_class.values() if n > 0
        )
        chunk_idx = 0
        for cls, n in n_samples_per_class.items():
            if n <= 0:
                continue
            remaining = n
            while remaining > 0:
                chunk_idx += 1
                bs = min(sample_batch_size, remaining)
                chunk_start = time.time()
                print(
                    f"[timevqvae.sample] chunk {chunk_idx}/{total_chunks} cls={cls} bs={bs} start",
                    flush=True,
                )
                lab = torch.full((bs,), int(cls), dtype=torch.long, device=device)
                class_condition = lab.view(-1, 1)
                token_ids_l, token_ids_h = self.maskgit.iterative_decoding(
                    num_samples=bs, mode="cosine",
                    class_condition=class_condition, device=device,
                )
                x_bcl = self._decode_tokens_to_bcl(token_ids_l, token_ids_h)
                x_btf = self._bcl_to_btf(x_bcl)

                grids.append(x_btf)
                labels_out.append(lab)
                remaining -= bs

                if log_every_steps > 0 and chunk_idx % log_every_steps == 0:
                    print(
                        f"[timevqvae.sample] chunk {chunk_idx}/{total_chunks} done in "
                        f"{time.time()-chunk_start:.1f}s, remaining_in_cls={remaining}",
                        flush=True,
                    )

                if partial_save_path is not None:
                    tmp = partial_save_path + ".tmp"
                    torch.save(
                        {
                            "grids": torch.cat(grids, dim=0).detach().cpu(),
                            "labels": torch.cat(labels_out, dim=0).detach().cpu(),
                            "chunks_done": chunk_idx,
                            "total_chunks": total_chunks,
                        },
                        tmp,
                    )
                    import os as _os
                    _os.replace(tmp, partial_save_path)

        return torch.cat(grids, dim=0), torch.cat(labels_out, dim=0)
