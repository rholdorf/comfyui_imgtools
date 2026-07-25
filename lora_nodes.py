import json
import os

import torch

import comfy.utils
import folder_paths

# Ordered list of (lora_up_suffix, lora_down_suffix) naming schemes ComfyUI's
# own LoRA adapter understands (see comfy/weight_adapter/lora.py::LoRAAdapter.load).
# We detect a module by its "up" key, then look up the matching "down" key.
_UP_DOWN_SUFFIXES = (
    (".lora_up.weight", ".lora_down.weight"),
    (".lora_B.weight", ".lora_A.weight"),
    ("_lora.up.weight", "_lora.down.weight"),
    (".lora.up.weight", ".lora.down.weight"),
    (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
)

# Adapter families whose weights are NOT a plain up @ down product. Concatenation
# does not reproduce their effect, so we refuse rather than emit a wrong file.
_UNSUPPORTED_MARKERS = (
    ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b",  # LoHa
    ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w2_a",       # LoKr
    ".oft_blocks", ".oft_diag",                               # OFT / BOFT
    ".dora_scale",                                            # DoRA
    ".lora_mid.weight",                                       # LoCon mid weights
)


def _find_up_down(key):
    """Return (prefix, down_suffix) if key is a recognised lora "up" weight, else None."""
    for up_suffix, down_suffix in _UP_DOWN_SUFFIXES:
        if key.endswith(up_suffix):
            return key[: -len(up_suffix)], up_suffix, down_suffix
    return None


def _module_scale(sd, prefix, down):
    """Reproduce ComfyUI's LoRA scale: alpha/rank when an .alpha is present, else 1.0.

    Matches comfy/weight_adapter/lora.py: scale = alpha / lora_down.shape[0].
    """
    alpha_key = f"{prefix}.alpha"
    rank = down.shape[0]
    if alpha_key in sd:
        return float(sd[alpha_key].item()) / rank, alpha_key
    return 1.0, None


def _collect_modules(sd, name):
    """Parse one lora state dict into up/down modules and direct diffs.

    Returns (modules, diffs, consumed_keys). `modules[prefix]` holds the fp32
    up/down tensors already scaled by that lora's own alpha/rank factor (but NOT
    by the user strength). `diffs[key]` holds direct ".diff"/".diff_b" deltas.
    Raises on adapter types concatenation cannot represent.
    """
    for k in sd:
        for marker in _UNSUPPORTED_MARKERS:
            if k.endswith(marker):
                raise ValueError(
                    f"'{name}' contains '{k}', which is a {marker.lstrip('.')} style adapter. "
                    "Only plain LoRA (lora_up/lora_down) files can be concatenated exactly; "
                    "this node cannot merge LoHa/LoKr/OFT/DoRA/LoCon-mid weights."
                )

    modules = {}
    diffs = {}
    consumed = set()

    for key in list(sd.keys()):
        found = _find_up_down(key)
        if found is None:
            continue
        prefix, up_suffix, down_suffix = found
        down_key = f"{prefix}{down_suffix}"
        if down_key not in sd:
            continue
        up = sd[key].to(torch.float32)
        down = sd[down_key].to(torch.float32)
        scale, alpha_key = _module_scale(sd, prefix, down)
        modules[prefix] = {"up": up, "down": down, "scale": scale}
        consumed.add(key)
        consumed.add(down_key)
        if alpha_key is not None:
            consumed.add(alpha_key)

    # Direct diffs (e.g. bias / norm deltas) add linearly, just like the products.
    for key in list(sd.keys()):
        if key in consumed:
            continue
        if key.endswith(".diff") or key.endswith(".diff_b"):
            diffs[key] = sd[key].to(torch.float32)
            consumed.add(key)

    ignored = [k for k in sd if k not in consumed]
    return modules, diffs, ignored


def _recompress(up, down, target_rank):
    """Reduce a rank-`rc` factorisation (up @ down) to `target_rank` via truncated SVD.

    Optimal rank-k approximation (Eckart-Young) of the delta up@down, computed on
    the small factors (QR then SVD of an rc-by-rc matrix) instead of materialising
    the full out-by-in weight, so it stays cheap even for big layers. Returns
    (new_up, new_down, new_rank, retained_energy). Falls back to the input unchanged
    when target_rank is 0/>= rc, or when the up side carries a >1 kernel (can't flatten).
    """
    rc = up.shape[1]
    if target_rank <= 0 or target_rank >= rc:
        return up, down, rc, 1.0

    U = up.flatten(start_dim=1)      # [out, rc]  (up kernel dims are size 1 for LoRA)
    V = down.flatten(start_dim=1)    # [rc, in*kh*kw]
    if U.shape[1] != rc:
        return up, down, rc, 1.0

    Qu, Ru = torch.linalg.qr(U, mode="reduced")
    Qv, Rv = torch.linalg.qr(V.transpose(0, 1), mode="reduced")
    M = Ru @ Rv.transpose(0, 1)
    Uu, S, Vh = torch.linalg.svd(M, full_matrices=False)

    k = min(target_rank, S.shape[0])
    energy = float((S[:k].square().sum() / S.square().sum().clamp_min(1e-12)).item())
    new_up = Qu @ (Uu[:, :k] * S[:k])            # [out, k]
    new_down = Vh[:k, :] @ Qv.transpose(0, 1)    # [k, in*kh*kw]

    new_up = new_up.reshape(up.shape[0], k, *up.shape[2:]).contiguous()
    new_down = new_down.reshape(k, *down.shape[1:]).contiguous()
    return new_up, new_down, k, energy


def _uniquify(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 1
    while os.path.exists(f"{root}_{i}{ext}"):
        i += 1
    return f"{root}_{i}{ext}"


class MergeLorasToFile:
    """Bake two LoRAs into a single .safetensors via exact rank concatenation.

    Applying loras A and B in sequence (as rgthree's Power Lora Loader does)
    adds their weight deltas: sA*(alpha_A/r_A)*UpA@DownA + sB*(alpha_B/r_B)*UpB@DownB.
    Because [UpA' | UpB'] @ [DownA ; DownB] == UpA'@DownA + UpB'@DownB, concatenating
    the up matrices along the rank dimension (with the per-lora strength and alpha
    scale folded into the up side) and the down matrices along rank reproduces that
    sum EXACTLY -- no SVD, no approximation. Different ranks (e.g. 32 and 64) just
    yield a merged rank of 32+64=96. The output alpha is set equal to the merged
    rank so ComfyUI's alpha/rank scale is 1.0, meaning: load the merged file at
    strength 1.0 to get the same result as the two originals at their given strengths.
    """

    @classmethod
    def INPUT_TYPES(cls):
        loras = folder_paths.get_filename_list("loras")
        return {
            "required": {
                "lora_name1": (loras, {"tooltip": "First LoRA to combine."}),
                "strength1": ("FLOAT", {
                    "default": 0.5, "min": -100.0, "max": 100.0, "step": 0.01,
                    "tooltip": "Strength baked in for the first LoRA (the value you'd set in Power Lora Loader).",
                }),
                "lora_name2": (loras, {"tooltip": "Second LoRA to combine."}),
                "strength2": ("FLOAT", {
                    "default": 0.5, "min": -100.0, "max": 100.0, "step": 0.01,
                    "tooltip": "Strength baked in for the second LoRA.",
                }),
                "filename_prefix": ("STRING", {
                    "default": "merged_lora",
                    "tooltip": "Output name (relative to the loras folder). '.safetensors' is added automatically.",
                }),
            },
            "optional": {
                "target_rank": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 1,
                    "tooltip": "0 = exact rank concatenation (rank = sum of both). "
                               "A positive value recompresses the merged delta to that rank via "
                               "truncated SVD (smaller file, approximate). E.g. 64 to match a rank-64 LoRA.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("path", "retained_energy")
    FUNCTION = "merge"
    OUTPUT_NODE = True
    CATEGORY = "rholdorf/lora"
    DESCRIPTION = (
        "Combine two LoRAs at fixed strengths into a single .safetensors by exact rank "
        "concatenation (ranks may differ). Reproduces applying both in sequence; use the "
        "merged file at strength 1.0. Standard LoRA (lora_up/lora_down) files only."
    )

    def merge(self, lora_name1, strength1, lora_name2, strength2, filename_prefix, target_rank=0):
        path1 = folder_paths.get_full_path_or_raise("loras", lora_name1)
        path2 = folder_paths.get_full_path_or_raise("loras", lora_name2)

        sd1 = comfy.utils.load_torch_file(path1, safe_load=True)
        sd2 = comfy.utils.load_torch_file(path2, safe_load=True)

        mods1, diffs1, ignored1 = _collect_modules(sd1, lora_name1)
        mods2, diffs2, ignored2 = _collect_modules(sd2, lora_name2)

        if not mods1 and not diffs1:
            raise ValueError(f"No recognisable LoRA weights found in '{lora_name1}'.")
        if not mods2 and not diffs2:
            raise ValueError(f"No recognisable LoRA weights found in '{lora_name2}'.")

        out = {}
        energies = []

        def bake_up(mod, strength):
            # Fold the user strength and this lora's alpha/rank scale into the up side.
            return mod["up"] * (strength * mod["scale"])

        prefixes = sorted(set(mods1) | set(mods2))
        for prefix in prefixes:
            m1 = mods1.get(prefix)
            m2 = mods2.get(prefix)

            if m1 is not None and m2 is not None:
                if m1["up"].shape[0] != m2["up"].shape[0] or m1["down"].shape[1:] != m2["down"].shape[1:]:
                    raise ValueError(
                        f"Shape mismatch for module '{prefix}' between the two LoRAs "
                        f"(up {tuple(m1['up'].shape)} vs {tuple(m2['up'].shape)}). "
                        "The LoRAs must target the same base model."
                    )
                up = torch.cat([bake_up(m1, strength1), bake_up(m2, strength2)], dim=1)
                down = torch.cat([m1["down"], m2["down"]], dim=0)
            elif m1 is not None:
                up = bake_up(m1, strength1)
                down = m1["down"]
            else:
                up = bake_up(m2, strength2)
                down = m2["down"]

            up, down, rank, energy = _recompress(up, down, target_rank)
            energies.append(energy)
            out[f"{prefix}.lora_up.weight"] = up.contiguous().half()
            out[f"{prefix}.lora_down.weight"] = down.contiguous().half()
            # alpha == rank -> ComfyUI scale (alpha/rank) is exactly 1.0.
            out[f"{prefix}.alpha"] = torch.tensor(float(rank), dtype=torch.float32)

        # Direct diffs add linearly with the same strengths.
        diff_keys = sorted(set(diffs1) | set(diffs2))
        for key in diff_keys:
            acc = None
            if key in diffs1:
                acc = diffs1[key] * strength1
            if key in diffs2:
                d2 = diffs2[key] * strength2
                acc = d2 if acc is None else acc + d2
            out[key] = acc.contiguous().half()

        merged_ranks = sorted({t.shape[0] for k, t in out.items() if k.endswith(".lora_down.weight")})
        avg_energy = sum(energies) / len(energies) if energies else 1.0
        recompressed = target_rank > 0
        metadata = {
            "rholdorf_merge": json.dumps({
                "sources": [
                    {"name": lora_name1, "strength": strength1},
                    {"name": lora_name2, "strength": strength2},
                ],
                "method": "svd_recompression" if recompressed else "rank_concatenation",
                "target_rank": target_rank,
                "retained_energy": round(avg_energy, 6),
                "note": "load at strength 1.0",
            }),
        }

        output_dir = folder_paths.get_folder_paths("loras")[0]
        rel = filename_prefix
        if not rel.endswith(".safetensors"):
            rel += ".safetensors"
        full_path = os.path.normpath(os.path.join(output_dir, rel))
        if os.path.commonpath([os.path.normpath(output_dir), full_path]) != os.path.normpath(output_dir):
            raise ValueError("filename_prefix must stay inside the loras folder.")
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        full_path = _uniquify(full_path)

        comfy.utils.save_torch_file(out, full_path, metadata=metadata)

        rel_saved = os.path.relpath(full_path, output_dir)
        summary = (
            f"Merged '{lora_name1}' ({strength1}) + '{lora_name2}' ({strength2}) -> {rel_saved} "
            f"| merged rank(s): {merged_ranks} | use at strength 1.0"
        )
        if recompressed:
            summary += f" | recompressed (SVD) retained energy ~{avg_energy * 100:.2f}%"
        if ignored1 or ignored2:
            summary += f" | ignored keys: {len(ignored1) + len(ignored2)}"
        print(f"[rholdorf] {summary}")

        energy_pct = f"{avg_energy * 100:.2f}%" if recompressed else "100% (exact)"
        return {
            "ui": {"rholdorf_energy": [energy_pct], "rholdorf_summary": [summary]},
            "result": (rel_saved, energy_pct),
        }
