import math
from typing import Optional

import torch
from torch.nn.utils import parametrize
from rvc.algorithm.generators.hifigan_nsf import HiFiGANNSFGenerator
from rvc.algorithm.generators.hifigan import HiFiGANGenerator
from rvc.algorithm.generators.refinegan import RefineGANGenerator
from rvc.algorithm.commons import slice_segments, rand_slice_segments
from rvc.algorithm.residuals import ResidualCouplingBlock
from rvc.algorithm.encoders import TextEncoder, PosteriorEncoder


class Synthesizer(torch.nn.Module):
    """
    Base Synthesizer model.

    Args:
        spec_channels (int): Number of channels in the spectrogram.
        segment_size (int): Size of the audio segment.
        inter_channels (int): Number of channels in the intermediate layers.
        hidden_channels (int): Number of channels in the hidden layers.
        filter_channels (int): Number of channels in the filter layers.
        n_heads (int): Number of attention heads.
        n_layers (int): Number of layers in the encoder.
        kernel_size (int): Size of the convolution kernel.
        p_dropout (float): Dropout probability.
        resblock (str): Type of residual block.
        resblock_kernel_sizes (list): Kernel sizes for the residual blocks.
        resblock_dilation_sizes (list): Dilation sizes for the residual blocks.
        upsample_rates (list): Upsampling rates for the decoder.
        upsample_initial_channel (int): Number of channels in the initial upsampling layer.
        upsample_kernel_sizes (list): Kernel sizes for the upsampling layers.
        spk_embed_dim (int): Dimension of the speaker embedding.
        gin_channels (int): Number of channels in the global conditioning vector.
        sr (int): Sampling rate of the audio.
        use_f0 (bool): Whether to use F0 information.
        text_enc_hidden_dim (int): Hidden dimension for the text encoder.
        kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list,
        resblock_dilation_sizes: list,
        upsample_rates: list,
        upsample_initial_channel: int,
        upsample_kernel_sizes: list,
        spk_embed_dim: int,
        gin_channels: int,
        sr: int,
        use_f0: bool,
        text_enc_hidden_dim: int = 768,
        vocoder: str = "HiFi-GAN",
        randomized: bool = True,
        checkpointing: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.segment_size = segment_size
        self.hop_length = math.prod(upsample_rates)
        # One-second HiFi-GAN training targets get 100 ms of context on each side.
        self.context_frames = (
            segment_size // 10
            if vocoder == "HiFi-GAN" and segment_size * self.hop_length == sr
            else 0
        )
        self.use_f0 = use_f0
        self.randomized = randomized
        self.text_dropout = p_dropout

        def text_encoder(features):
            return TextEncoder(
                inter_channels,
                hidden_channels,
                filter_channels,
                n_heads,
                n_layers,
                kernel_size,
                p_dropout,
                features,
                f0=use_f0,
            )

        # RVC v2 constructs v1 first, then replaces the text encoder. Preserve
        # that RNG sequence and the fork's parameter order for optimizer resume.
        v2 = vocoder == "HiFi-GAN" and text_enc_hidden_dim == 768
        self.enc_p = text_encoder(256 if v2 else text_enc_hidden_dim)
        if use_f0:
            if vocoder == "RefineGAN":
                self.dec = RefineGANGenerator(
                    sample_rate=sr,
                    downsample_rates=upsample_rates[::-1],
                    upsample_rates=upsample_rates,
                    start_channels=16,
                    num_mels=inter_channels,
                    checkpointing=checkpointing,
                )
            else:
                self.dec = HiFiGANNSFGenerator(
                    inter_channels,
                    resblock_kernel_sizes,
                    resblock_dilation_sizes,
                    upsample_rates,
                    upsample_initial_channel,
                    upsample_kernel_sizes,
                    gin_channels=gin_channels,
                    sr=sr,
                    checkpointing=checkpointing,
                )
        else:
            if vocoder == "RefineGAN":
                print("RefineGAN does not support training without pitch guidance.")
                self.dec = None
            else:
                self.dec = HiFiGANGenerator(
                    inter_channels,
                    resblock_kernel_sizes,
                    resblock_dilation_sizes,
                    upsample_rates,
                    upsample_initial_channel,
                    upsample_kernel_sizes,
                    gin_channels=gin_channels,
                )
        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=gin_channels,
        )
        self.flow = ResidualCouplingBlock(
            inter_channels,
            hidden_channels,
            5,
            1,
            3,
            gin_channels=gin_channels,
        )
        self.emb_g = torch.nn.Embedding(spk_embed_dim, gin_channels)
        if v2:
            self.enc_p = text_encoder(text_enc_hidden_dim)

    def remove_weight_norm(self):
        for module in tuple(self.modules()):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(
                    module, "weight", leave_parametrized=True
                )

    def __prepare_scriptable__(self):
        self.remove_weight_norm()
        return self

    def _decode_segment(self, z, lengths, pitchf, g):
        context = self.context_frames
        if context:
            # Sample a full window where possible. For shorter clips, center the
            # target and reflect missing context at each clip's own boundaries.
            extra = lengths - self.segment_size
            choices = (extra - 2 * context).clamp_min(0) + 1
            draw = torch.rand(z.size(0)).to(z.device, non_blocking=True)
            ids = (draw * choices).long() + (extra // 2).clamp(0, context)
            offsets = torch.arange(-context, self.segment_size + context, device=z.device)
            index = (ids[:, None] + offsets).abs()
            index = torch.minimum(index, 2 * (lengths[:, None] - 1) - index)
            z_slice = z.gather(2, index[:, None, :].expand(-1, z.size(1), -1))
            if self.use_f0:
                pitchf = pitchf.gather(1, index)
        else:
            z_slice, ids = rand_slice_segments(z, lengths, self.segment_size)
            if self.use_f0:
                pitchf = slice_segments(pitchf, ids, self.segment_size, 2)

        if self.use_f0:
            audio = self.dec(z_slice, pitchf, g=g)
        else:
            audio = self.dec(z_slice, g=g)
        if context:
            # ids always points to the central target for waveform and mel losses.
            trim = context * self.hop_length
            audio = audio[..., trim:-trim].contiguous()
        return audio, ids

    @torch.no_grad()
    def discriminator_audio(self, phone, phone_lengths, pitch, pitchf, spec, lengths, sid):
        """Generate the same training crop without the KL-only flow and prior."""
        g = self.emb_g(sid).unsqueeze(-1)
        # Match the ordinary forward's RNG position before posterior sampling.
        if self.training and self.text_dropout:
            self.enc_p(phone, pitch, phone_lengths)
        z, _, _, _ = self.enc_q(spec, lengths, g=g)
        return self._decode_segment(z, lengths, pitchf, g)

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: Optional[torch.Tensor] = None,
        pitchf: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        y_lengths: Optional[torch.Tensor] = None,
        ds: Optional[torch.Tensor] = None,
    ):
        g = self.emb_g(ds).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)

        if y is not None:
            z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
            z_p = self.flow(z, y_mask, g=g)
            # regular old training method using random slices
            if self.randomized:
                o, ids_slice = self._decode_segment(z, y_lengths, pitchf, g)
                return o, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)
            # future use for finetuning using the entire dataset each pass
            else:
                if self.use_f0:
                    o = self.dec(z, pitchf, g=g)
                else:
                    o = self.dec(z, g=g)
                return o, None, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)
        else:
            return None, None, x_mask, None, (None, None, m_p, logs_p, None, None)

    @torch.jit.export
    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: Optional[torch.Tensor] = None,
        nsff0: Optional[torch.Tensor] = None,
        sid: torch.Tensor = None,
        skip_head: Optional[int] = None,
        return_length: Optional[int] = None,
        return_length2: Optional[int] = None,
    ):
        """
        Inference of the model.

        Args:
            phone (torch.Tensor): Phoneme sequence.
            phone_lengths (torch.Tensor): Lengths of the phoneme sequences.
            pitch (torch.Tensor, optional): Pitch sequence.
            nsff0 (torch.Tensor, optional): Fine-grained pitch sequence.
            sid (torch.Tensor): Speaker embedding.
            return_length2 (int, optional): HiFi-GAN output length in frames after resizing.
        """
        g = self.emb_g(sid).unsqueeze(-1)
        flow_head = 0
        decoder_head = 0
        if skip_head is not None and return_length is not None:
            flow_head = max(skip_head - 24, 0)
            decoder_head = skip_head - flow_head
        m_p, logs_p, x_mask = self.enc_p(
            phone, pitch, phone_lengths, flow_head if skip_head is not None else None
        )
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask

        z = self.flow(z_p, x_mask, g=g, reverse=True)
        if skip_head is not None and return_length is not None:
            z = z[:, :, decoder_head : decoder_head + return_length]
            x_mask = x_mask[:, :, decoder_head : decoder_head + return_length]
            if nsff0 is not None:
                nsff0 = nsff0[:, skip_head : skip_head + return_length]
        if self.use_f0:
            if return_length2 is None:
                o = self.dec(z * x_mask, nsff0, g=g)
            else:
                o = self.dec(z * x_mask, nsff0, g=g, n_res=return_length2)
        else:
            o = self.dec(z * x_mask, g=g, n_res=return_length2)

        return o, x_mask, (z, z_p, m_p, logs_p)
