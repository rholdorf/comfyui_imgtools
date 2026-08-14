import torch
import torch.nn.functional as F

# B3-spline scaling kernel used by the a-trous (starlet) transform.
_B3 = (1.0, 4.0, 6.0, 4.0, 1.0)

# Standard deviation of each starlet detail level for unit-sigma Gaussian white
# noise (Starck & Murtagh). Used to turn the MAD estimate of the finest level
# into an image-wide sigma, and to scale the threshold per level.
_NOISE_SCALES = (0.889, 0.200, 0.086, 0.041, 0.020, 0.010, 0.005)

# Threshold multiplier at slider = 100%, in units of the estimated noise sigma.
# Calibrated so the middle of each slider sits near the PSNR optimum and 100%
# is aggressive-but-usable: luma peaks around 3 sigma on white noise (4 leaves
# headroom for correlated grain, where the level-0 estimate reads low), chroma
# peaks around 1.5 because its thresholds are already per-level normalised.
_MAX_K_LUMA = 4.0
_MAX_K_CHROMA = 3.0

# BT.709 luma weights.
_KR, _KG, _KB = 0.2126, 0.7152, 0.0722


def _kernels(channels: int, device, dtype):
    k = torch.tensor(_B3, device=device, dtype=dtype)
    k = k / k.sum()
    kx = k.view(1, 1, 1, 5).expand(channels, 1, 1, 5).contiguous()
    ky = k.view(1, 1, 5, 1).expand(channels, 1, 5, 1).contiguous()
    return kx, ky


def _smooth(x: torch.Tensor, dilation: int, kx: torch.Tensor, ky: torch.Tensor) -> torch.Tensor:
    """Separable B3-spline blur with holes (a-trous), applied per channel."""
    channels = x.shape[1]
    pad = 2 * dilation
    x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    x = F.conv2d(x, kx, dilation=(1, dilation), groups=channels)
    x = F.pad(x, (0, 0, pad, pad), mode="reflect")
    x = F.conv2d(x, ky, dilation=(dilation, 1), groups=channels)
    return x


def _max_levels(height: int, width: int, requested: int) -> int:
    """Cap levels so the dilated kernel's reflect padding stays inside the image."""
    smallest = min(height, width)
    levels = 0
    while levels < requested and levels < len(_NOISE_SCALES):
        if 2 * (1 << levels) >= smallest:
            break
        levels += 1
    return levels


def _chroma_level_cap(height: int, width: int, levels: int) -> int:
    """Chroma-specific depth limit.

    Chroma shrinkage estimates sigma per level, which is what makes it work on
    correlated blotching — but it also means a level whose support covers a big
    fraction of the frame will read smooth colour gradients as "noise" and flatten
    them. Keep the coarsest chroma level's support under ~1/8 of the shorter side.
    """
    smallest = min(height, width)
    allowed = 0
    while allowed < levels and (1 << allowed) * 32 <= smallest:
        allowed += 1
    return max(1, allowed)


def _mad_sigma(detail: torch.Tensor) -> torch.Tensor:
    """Robust noise estimate from the median absolute deviation of a detail level."""
    x = detail.reshape(-1).abs()
    max_samples = 1 << 20
    n = x.numel()
    if n > max_samples:
        x = x[:: n // max_samples]
    return x.median() / 0.6745


def _garrote(detail: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Non-negative garrote shrinkage.

    Softer than hard thresholding (no discontinuity at |d| = T) but, unlike soft
    thresholding, it leaves large coefficients essentially untouched instead of
    pulling every one of them down by T — which is what keeps edges from going dull.
    """
    ratio = (threshold * threshold) / (detail * detail + 1e-12)
    return detail * (1.0 - ratio).clamp_min(0.0)


def _wavelet_denoise(
    x: torch.Tensor,
    levels: int,
    strength: float,
    weights,
    per_level_sigma: bool = False,
) -> torch.Tensor:
    """Starlet-domain shrinkage of [1, C, H, W] in `x`.

    Reconstruction is accumulated as levels are produced, so only a handful of
    full-resolution buffers are alive at once instead of one per level.

    `per_level_sigma` picks the noise model. Off, sigma is measured once on the
    finest level and propagated to the others through `_NOISE_SCALES` — correct
    for white noise, and it keeps coarse-scale image structure safe. On, each
    level gets its own MAD estimate, which is what correlated noise needs:
    chroma blotching carries almost no energy at the finest scale, so the
    propagated estimate would read it as sigma ~ 0 and denoise nothing.
    """
    if strength <= 0.0 or levels <= 0:
        return x

    kx, ky = _kernels(x.shape[1], x.device, x.dtype)
    recon = torch.zeros_like(x)
    coarse = x
    sigma = None

    for j in range(levels):
        smoothed = _smooth(coarse, 1 << j, kx, ky)
        detail = coarse - smoothed
        if per_level_sigma:
            sigma = _mad_sigma(detail)
        elif j == 0:
            sigma = _mad_sigma(detail) / _NOISE_SCALES[0]
        threshold = sigma * (strength * weights[j])
        recon += _garrote(detail, threshold)
        coarse = smoothed

    return recon + coarse


def _rgb_to_ycbcr(rgb: torch.Tensor):
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = _KR * r + _KG * g + _KB * b
    cb = (b - y) / (2.0 * (1.0 - _KB))
    cr = (r - y) / (2.0 * (1.0 - _KR))
    return y, torch.cat([cb, cr], dim=1)


def _ycbcr_to_rgb(y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    cb, cr = c[:, 0:1], c[:, 1:2]
    r = y + 2.0 * (1.0 - _KR) * cr
    b = y + 2.0 * (1.0 - _KB) * cb
    g = y - (_KR / _KG) * 2.0 * (1.0 - _KR) * cr - (_KB / _KG) * 2.0 * (1.0 - _KB) * cb
    return torch.cat([r, g, b], dim=1)


def _luma_weights(levels: int, detail: float):
    """Per-level threshold weights for luma.

    Base weights follow the noise energy of each starlet level. The `detail`
    slider (0..1) backs the threshold off on the finest levels only — that is
    where grain and real micro-texture live together, so preserving one means
    keeping some of the other. Coarser levels are barely affected, which is why
    raising detail keeps texture without letting blotching back in.
    """
    out = []
    for j in range(levels):
        keep = 1.0 - 0.85 * detail * (2.718281828 ** (-j))
        out.append(_NOISE_SCALES[j] * keep)
    return out


def _chroma_weights(levels: int):
    """Flat: with per-level sigma estimation each threshold is already scaled to
    the noise actually present at that level, so no falloff table is needed."""
    return [1.0] * levels


def denoise_affinity_style(
    image: torch.Tensor,
    luminance: float,
    luminance_detail: float,
    luminance_contribution: float,
    colours: float,
    colours_contribution: float,
    levels: int = 5,
) -> torch.Tensor:
    """Wavelet denoise with Affinity Photo's five-slider control surface.

    Args:
        image: [B, H, W, C] tensor in [0, 1].
        luminance / colours: shrinkage strength, 0..100.
        luminance_detail: 0..100, how much fine detail survives the luma pass.
        *_contribution: 0..100, blend of the filtered channel over the original.
    """
    B, H, W, C = image.shape
    work = image.to(torch.float32).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]

    n_levels = _max_levels(H, W, levels)
    k_luma = (luminance / 100.0) * _MAX_K_LUMA
    k_chroma = (colours / 100.0) * _MAX_K_CHROMA
    mix_luma = luminance_contribution / 100.0
    mix_chroma = colours_contribution / 100.0
    c_levels = min(n_levels, _chroma_level_cap(H, W, levels))
    lw = _luma_weights(n_levels, luminance_detail / 100.0)
    cw = _chroma_weights(c_levels)

    do_luma = k_luma > 0.0 and mix_luma > 0.0
    do_chroma = k_chroma > 0.0 and mix_chroma > 0.0
    if n_levels == 0 or not (do_luma or do_chroma):
        return image

    out = torch.empty_like(work)
    # One image at a time: bounds peak memory and gives each frame of a batch its
    # own noise estimate, which is what you want for unrelated images.
    for i in range(B):
        item = work[i : i + 1]
        if C < 3:
            y = item[:, 0:1]
            chroma = None
        else:
            y, chroma = _rgb_to_ycbcr(item[:, 0:3])

        if do_luma:
            y_dn = _wavelet_denoise(y, n_levels, k_luma, lw)
            y = y + mix_luma * (y_dn - y)
        if chroma is not None and do_chroma:
            c_dn = _wavelet_denoise(chroma, c_levels, k_chroma, cw, per_level_sigma=True)
            chroma = chroma + mix_chroma * (c_dn - chroma)

        if chroma is None:
            out[i : i + 1, 0:1] = y
            if C > 1:
                out[i : i + 1, 1:] = item[:, 1:]
        else:
            out[i : i + 1, 0:3] = _ycbcr_to_rgb(y, chroma)
            if C > 3:
                out[i : i + 1, 3:] = item[:, 3:]

    out = out.clamp(0, 1).permute(0, 2, 3, 1).contiguous()
    return out.to(image.dtype)


class ImageDenoiseAffinityStyle:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "luminance": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "luminance_detail": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "luminance_contribution": ("FLOAT", {"default": 100.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "colours": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "colours_contribution": ("FLOAT", {"default": 100.0, "min": 0.0, "max": 100.0, "step": 0.5}),
            },
            "optional": {
                "levels": ("INT", {"default": 5, "min": 1, "max": 7}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "denoise"
    CATEGORY = "rholdorf/image"

    def denoise(
        self,
        image,
        luminance,
        luminance_detail,
        luminance_contribution,
        colours,
        colours_contribution,
        levels=5,
    ):
        out = denoise_affinity_style(
            image,
            luminance,
            luminance_detail,
            luminance_contribution,
            colours,
            colours_contribution,
            levels,
        )
        return (out,)
