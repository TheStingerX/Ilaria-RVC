import math

import torch
import torch.utils.data
from librosa.filters import mel as librosa_mel_fn

mel_basis = {}
hann_window = {}


def spectrogram_torch(y, n_fft, hop_size, win_size, center=False, padded=False):
    """
    Compute the spectrogram of a signal using STFT.

    Args:
        y (torch.Tensor): Input signal.
        n_fft (int): FFT window size.
        hop_size (int): Hop size between frames.
        win_size (int): Window size.
        center (bool, optional): Whether to center the window. Defaults to False.
        padded (bool, optional): Whether y is already reflect-padded by (n_fft - hop_size) // 2 on each side.
    """
    global hann_window
    dtype_device = str(y.dtype) + "_" + str(y.device)
    wnsize_dtype_device = str(win_size) + "_" + dtype_device
    if wnsize_dtype_device not in hann_window:
        hann_window[wnsize_dtype_device] = torch.hann_window(win_size).to(
            dtype=y.dtype, device=y.device
        )

    if not padded:
        y = torch.nn.functional.pad(
            y.unsqueeze(1),
            (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
            mode="reflect",
        )
        y = y.squeeze(1)

    spec = torch.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window[wnsize_dtype_device],
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )

    spec = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)

    return spec


def spec_to_mel_torch(spec, n_fft, num_mels, sample_rate, fmin, fmax):
    """
    Convert a spectrogram to a mel-spectrogram.

    Args:
        spec (torch.Tensor): Magnitude spectrogram.
        n_fft (int): FFT window size.
        num_mels (int): Number of mel frequency bins.
        sample_rate (int): Sampling rate of the audio signal.
        fmin (float): Minimum frequency.
        fmax (float): Maximum frequency.
    """
    global mel_basis
    key = (sample_rate, n_fft, num_mels, fmin, fmax, spec.dtype, spec.device)
    if key not in mel_basis:
        mel = librosa_mel_fn(
            sr=sample_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax
        )
        mel_basis[key] = torch.from_numpy(mel).to(
            dtype=spec.dtype, device=spec.device
        )

    melspec = torch.matmul(mel_basis[key], spec)
    melspec = torch.log(melspec.clamp(min=1e-5))
    return melspec


def mel_spectrogram_torch(
    y, n_fft, num_mels, sample_rate, hop_size, win_size, fmin, fmax, center=False
):
    """
    Compute the mel-spectrogram of a signal.

    Args:
        y (torch.Tensor): Input signal.
        n_fft (int): FFT window size.
        num_mels (int): Number of mel frequency bins.
        sample_rate (int): Sampling rate of the audio signal.
        hop_size (int): Hop size between frames.
        win_size (int): Window size.
        fmin (float): Minimum frequency.
        fmax (float): Maximum frequency.
        center (bool, optional): Whether to center the window. Defaults to False.
    """
    spec = spectrogram_torch(y, n_fft, hop_size, win_size, center)

    melspec = spec_to_mel_torch(spec, n_fft, num_mels, sample_rate, fmin, fmax)

    return melspec


def compute_window_length(n_mels: int, sample_rate: int):
    f_min = 0
    f_max = sample_rate / 2
    window_length_seconds = 8 * n_mels / (f_max - f_min)
    window_length = int(window_length_seconds * sample_rate)
    return 2 ** (window_length.bit_length() - 1)


def _slaney_mel_center_freqs(
    n_mels: int, sample_rate: int, device: torch.device
) -> torch.Tensor:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = math.log(6.4) / 27.0
    max_mel = min_log_mel + math.log((sample_rate / 2.0) / min_log_hz) / logstep
    m_pts = torch.linspace(
        0.0, max_mel, n_mels + 2, device=device, dtype=torch.float32
    )[1:-1]
    return torch.where(
        m_pts >= min_log_mel,
        min_log_hz * torch.exp(logstep * (m_pts - min_log_mel)),
        m_pts * f_sp,
    )


class MultiScaleMelSpectrogramLoss(torch.nn.Module):

    def __init__(
        self,
        sample_rate: int = 24000,
        n_mels: list[int] | None = None,
        window_lengths: list[int] | None = None,
        loss_fn=torch.nn.L1Loss(),
        scale_weights: list[float] | None = None,
        hf_tilt: float | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.loss_fn = loss_fn
        self.log_base = torch.log(torch.tensor(10.0))
        self.hann_window: dict[tuple, torch.Tensor] = {}
        self.mel_banks: dict[tuple, torch.Tensor] = {}
        self.bin_weights: dict[tuple, torch.Tensor] = {}

        is_22k = sample_rate == 22000
        if n_mels is None:
            n_mels = (
                [10, 20, 40, 80, 160, 320]
                if is_22k
                else [5, 10, 20, 40, 80, 160, 320]
            )
        if window_lengths is None:
            window_lengths = (
                [64, 128, 256, 512, 1024, 2048]
                if is_22k
                else [32, 64, 128, 256, 512, 1024, 2048]
            )
        if scale_weights is None:
            if is_22k and len(n_mels) == 6:
                scale_weights = [0.5, 1.0, 1.5, 1.5, 1.5, 1.0]
            else:
                scale_weights = [1.0] * len(n_mels)
        if hf_tilt is None:
            hf_tilt = 1.35 if is_22k else 1.0

        if not (len(n_mels) == len(window_lengths) == len(scale_weights)):
            raise ValueError(
                "n_mels, window_lengths, and scale_weights must have the same length."
            )

        self.hf_tilt = float(hf_tilt)
        self.scale_weights = [float(w) for w in scale_weights]
        self.stft_params: list[tuple[int, int]] = [
            (mel, win) for mel, win in zip(n_mels, window_lengths)
        ]

    def mel_spectrogram(
        self,
        wav: torch.Tensor,
        n_mels: int,
        window_length: int,
    ):
        # Always compute STFT and mel projection in FP32, so cache keys do not
        # depend on wav.dtype (avoids duplicating FP32 buffers for real vs fake).
        win_key = (window_length, wav.device)
        mel_key = (n_mels, window_length, wav.device)
        # caching hann window
        if win_key not in self.hann_window:
            self.hann_window[win_key] = torch.hann_window(
                window_length, device=wav.device, dtype=torch.float32
            )

        wav = wav.squeeze(1)  # -> torch(B, T)

        stft = torch.stft(
            wav.float(),
            n_fft=window_length,
            hop_length=window_length // 4,
            window=self.hann_window[win_key],
            return_complex=True,
        )  # -> torch (B, window_length // 2 + 1, (T - window_length)/hop_length + 1)

        magnitude = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)

        # caching mel filter
        if mel_key not in self.mel_banks:
            self.mel_banks[mel_key] = torch.from_numpy(
                librosa_mel_fn(
                    sr=self.sample_rate,
                    n_mels=n_mels,
                    n_fft=window_length,
                    fmin=0,
                    fmax=None,
                )
            ).to(device=wav.device, dtype=torch.float32)

        mel_spectrogram = torch.matmul(
            self.mel_banks[mel_key], magnitude
        )  # torch(B, n_mels, stft.frames)
        return mel_spectrogram

    def _get_bin_weights(self, n_mels: int, device: torch.device) -> torch.Tensor:
        bw_key = (n_mels, device)
        if bw_key not in self.bin_weights:
            freqs = _slaney_mel_center_freqs(n_mels, self.sample_rate, device)
            ramp = torch.clamp((freqs - 3500.0) / (7500.0 - 3500.0), 0.0, 1.0)
            bw = 1.0 + (self.hf_tilt - 1.0) * ramp
            bw = bw / bw.mean()
            self.bin_weights[bw_key] = bw.view(1, n_mels, 1)
        return self.bin_weights[bw_key]

    def forward(
        self, real: torch.Tensor, fake: torch.Tensor
    ):  # real: torch(B, 1, T) , fake: torch(B, 1, T)
        loss = 0.0
        use_tilt_l1 = self.hf_tilt != 1.0 and isinstance(self.loss_fn, torch.nn.L1Loss)
        for (n_mels, win), w_scale in zip(self.stft_params, self.scale_weights):
            real_mels = self.mel_spectrogram(real, n_mels, win)
            fake_mels = self.mel_spectrogram(fake, n_mels, win)
            real_logmels = torch.log(real_mels.clamp(min=1e-5)) / self.log_base
            fake_logmels = torch.log(fake_mels.clamp(min=1e-5)) / self.log_base
            if use_tilt_l1:
                bw = self._get_bin_weights(n_mels, real_logmels.device)
                scale_loss = ((real_logmels - fake_logmels).abs() * bw).mean()
            elif self.hf_tilt != 1.0:
                bw = self._get_bin_weights(n_mels, real_logmels.device)
                scale_loss = self.loss_fn(real_logmels * bw, fake_logmels * bw)
            else:
                scale_loss = self.loss_fn(real_logmels, fake_logmels)
            loss = loss + w_scale * scale_loss
        return loss
