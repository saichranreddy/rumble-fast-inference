import math
import numpy as np
import soundfile as sf
import torch

SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 128

# --- 1. mel filterbank: 128 triangles that group 201 FFT bins into 128 mel bins ---
def hz_to_mel(f):                       # Slaney scale: linear < 1 kHz, log above
    f = np.asarray(f, dtype=np.float64)
    m = f / (200.0 / 3)
    log_part = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (math.log(6.4) / 27.0)
    return np.where(f >= 1000.0, log_part, m)

def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = m * (200.0 / 3)
    log_part = 1000.0 * np.exp((math.log(6.4) / 27.0) * (m - 15.0))
    return np.where(m >= 15.0, log_part, f)

def mel_filters():
    fft_freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)                    # 201 bin centres
    mel_pts = np.linspace(hz_to_mel(0), hz_to_mel(SR / 2), N_MELS + 2)    # 130 edges
    hz_pts = mel_to_hz(mel_pts)
    fb = np.zeros((N_MELS, len(fft_freqs)))
    for i in range(N_MELS):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - lo) / (mid - lo)
        down = (hi - fft_freqs) / (hi - mid)
        fb[i] = np.maximum(0, np.minimum(up, down))                      # triangle
        fb[i] *= 2.0 / (hi - lo)                                         # Slaney area norm
    return torch.tensor(fb, dtype=torch.float32)                         # [128, 201]

# --- 2. audio -> log-mel ---
def log_mel(audio: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(N_FFT, device=audio.device)
    stft = torch.stft(audio, N_FFT, HOP, window=window, return_complex=True)  # [201, T+1]
    power = stft[..., :-1].abs() ** 2                                    # drop last frame -> [201, T]
    mel = filters @ power                                                # [128, T]
    log = torch.clamp(mel, min=1e-10).log10()
    log = torch.maximum(log, log.max() - 8.0)                           # keep 80 dB range
    return (log + 4.0) / 4.0                                             # scale to ~[-1, 1]

if __name__ == "__main__":
    audio, sr = sf.read("/home/riftuser/r8/clips/eng_02_midcentury_1.flac", dtype="float32")
    assert sr == SR
    x = torch.from_numpy(audio).cuda()
    filters = mel_filters().cuda()
    m = log_mel(x, filters)
    print("samples", x.shape, "-> mel", m.shape)
    print("min/max/mean", m.min().item(), m.max().item(), m.mean().item())
