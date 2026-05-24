import gc
import hashlib
import logging

import torch

import comfy.sd
import comfy.model_management
import comfy.utils
import folder_paths


STACK_TYPE = "DARE_TIES_MODEL_STACK"


def resolve_merge_compute_device(merge_math_gpu: bool):
    """None = arithmetic on CPU (default). Otherwise torch GPU device for deltas / accumulators."""
    if not merge_math_gpu:
        return None
    if not torch.cuda.is_available():
        logging.warning("DARE TIES Merge Models: merge_math_gpu on but CUDA unavailable — using CPU.")
        return None
    dev = comfy.model_management.get_torch_device()
    if dev.type != "cuda":
        logging.warning(
            "DARE TIES Merge Models: merge_math_gpu on but primary device is not CUDA (%s) — using CPU.", dev
        )
        return None
    return dev


def stable_key_seed(base_seed, key, index):
    """
    Deterministic per-key/per-model seed.
    Python's built-in hash() is intentionally randomized per process, so do not use it here.
    """
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    key_int = int.from_bytes(h, byteorder="little", signed=False)
    return int((int(base_seed) + key_int + index * 1000003) & 0xFFFFFFFFFFFFFFFF)


def normalize_weights(entries, weight_key):
    weights = [max(0.0, float(e.get(weight_key, 0.0))) for e in entries]
    total = sum(weights)

    if total <= 0.0:
        return [0.0 for _ in weights]

    return [w / total for w in weights]


def load_checkpoint_components(ckpt_name, output_clip):
    """
    Load only what we actually use from a child checkpoint.

    VAE is never used (apply node always passes reference VAE through), so we never load it.
    CLIP is only loaded when merge_clip != 'off'.
    """
    ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)

    out = comfy.sd.load_checkpoint_guess_config(
        ckpt_path,
        output_vae=False,
        output_clip=output_clip,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )

    return out[0], out[1]


def make_generator(seed, device):
    if isinstance(device, torch.device) and device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator(device="cpu")

    generator.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return generator


def dare_drop_and_rescale(delta, drop_rate, seed):
    """
    DARE-style random drop + expectation-preserving rescale.

    delta_out = mask * delta / keep_prob
    """
    if drop_rate <= 0.0:
        return delta

    if drop_rate >= 1.0:
        return torch.zeros_like(delta)

    keep_prob = 1.0 - float(drop_rate)

    generator = make_generator(seed, delta.device)

    keep = torch.rand(
        delta.shape,
        generator=generator,
        device=delta.device,
        dtype=torch.float32,
    ) < keep_prob

    return delta * keep.to(delta.dtype) / keep_prob


def ties_trim_by_density(delta, density):
    """
    Keep the largest-magnitude `density` fraction of delta; zero the rest.
    density >= 1.0 returns delta unchanged; density <= 0 returns zeros.
    """
    density = float(density)
    if density >= 1.0:
        return delta
    if density <= 0.0:
        return torch.zeros_like(delta)
    flat_abs = delta.abs().flatten()
    n = flat_abs.numel()
    k = int(n * density)
    if k <= 0:
        return torch.zeros_like(delta)
    if k >= n:
        return delta
    threshold = torch.topk(flat_abs, k, sorted=False).values.min()
    mask = delta.abs() >= threshold
    return delta * mask.to(delta.dtype)


def tensor_can_merge(t):
    return torch.is_tensor(t) and t.is_floating_point()


def should_skip_clip_key(key):
    return key.endswith(".position_ids") or key.endswith(".logit_scale")


def block_index_for_key(key: str):
    """
    Map diffusion_model weight keys to SDXL UNet block index 0..20:
    input_blocks 0-8, middle_block 0-2, output_blocks 0-8.
    Returns None for time_embed, label_emb, out., etc.
    """
    if key.startswith("diffusion_model."):
        rest = key[len("diffusion_model.") :]
    else:
        rest = key
    parts = rest.split(".")
    if len(parts) < 2:
        return None
    head = parts[0]
    try:
        n = int(parts[1])
    except ValueError:
        return None
    if head == "input_blocks" and 0 <= n <= 8:
        return n
    if head == "middle_block" and 0 <= n <= 2:
        return 9 + n
    if head == "output_blocks" and 0 <= n <= 8:
        return 12 + n
    return None


def merge_patcher_against_reference(
    reference_patcher,
    child_loaders,
    child_weights,
    prefix,
    *,
    merge_method,
    drop_rate,
    ties_density,
    delta_strength,
    seed,
    clip_mode=False,
    pbar=None,
    child_profiles=None,
    compute_device=None,
):
    """
    Streaming merge: one child loaded at a time.

    merge_method:
      weighted   - plain task arithmetic (no DARE, no TIES trim).
      dare       - DARE per child delta, then sum.
      ties       - TIES trim per child, sign election on signed sum, pass 2 sums sign-aligned contribs.
      dare_ties  - DARE then TIES trim, then same two-pass TIES as ties.

    TIES two-pass: pass 1 accumulates signed weighted contribs -> sign_mask per element (int8).
    Pass 2 re-streams children and sums contribs where sign(contrib) == sign_mask (same contrib
    recipe as pass 1). Peak RAM: one fp32 accum + int8 masks between passes (~+1.2 GB UNet on CPU;
    comparable VRAM on GPU if compute_device is CUDA).

    compute_device:
      None — fp32 deltas and accumulators on CPU (legacy, lower VRAM, often slower).
      CUDA torch.device — same math on GPU (often faster; higher peak VRAM; TIES two-pass can OOM).
    """
    use_dare = merge_method in ("dare", "dare_ties")
    use_ties = merge_method in ("ties", "dare_ties")
    eff_drop = float(drop_rate) if use_dare else 0.0
    eff_density = float(ties_density) if use_ties else 1.0
    two_pass = use_ties

    output = reference_patcher.clone()
    ref_sd = reference_patcher.model_state_dict(prefix)

    ref_skipped: set = set()
    child_skipped = 0
    missing_or_mismatch = 0
    n_children = len(child_loaders)
    math_dev = compute_device if compute_device is not None else torch.device("cpu")

    def _contrib_inner(i, key, ref_tensor, child_tensor, profile, weight):
        if clip_mode and should_skip_clip_key(key):
            return None, "ref_skip"
        if not tensor_can_merge(ref_tensor):
            return None, "ref_skip"
        if child_tensor is None:
            return None, "missing"
        if child_tensor.shape != ref_tensor.shape:
            return None, "missing"
        if not tensor_can_merge(child_tensor):
            return None, "child_skip"

        block_factor = 1.0
        if not clip_mode and profile is not None:
            bidx = block_index_for_key(key)
            if bidx is not None:
                bw = profile.get("block_weights")
                if isinstance(bw, list) and 0 <= bidx < len(bw):
                    block_factor = float(bw[bidx])

        eff_weight = float(weight) * block_factor
        ref_float = ref_tensor.detach().to(dtype=torch.float32, device=math_dev)
        child_float = child_tensor.detach().to(dtype=torch.float32, device=math_dev)
        delta = child_float - ref_float
        del child_float, ref_float

        if eff_drop > 0.0:
            delta = dare_drop_and_rescale(
                delta,
                drop_rate=eff_drop,
                seed=stable_key_seed(seed, key, i),
            )
        if eff_density < 1.0:
            delta = ties_trim_by_density(delta, eff_density)

        return eff_weight * delta, "ok"

    def run_child_loop(pass_idx, bucket, sign_mask_dict=None):
        nonlocal child_skipped, missing_or_mismatch
        for i in range(n_children):
            weight = float(child_weights[i])
            if weight == 0.0:
                if pbar is not None:
                    pbar.update(len(ref_sd))
                continue

            child_patcher = child_loaders[i]()
            child_sd = child_patcher.model_state_dict(prefix)
            profile = (
                child_profiles[i]
                if child_profiles is not None and i < len(child_profiles)
                else None
            )

            for key, ref_tensor in ref_sd.items():
                if pbar is not None:
                    pbar.update(1)

                if pass_idx == 0 and i == 0:
                    if clip_mode and should_skip_clip_key(key):
                        ref_skipped.add(key)
                    elif not tensor_can_merge(ref_tensor):
                        ref_skipped.add(key)

                child_tensor = child_sd.get(key, None)
                contrib, status = _contrib_inner(i, key, ref_tensor, child_tensor, profile, weight)

                if status == "ref_skip":
                    continue
                if status == "missing":
                    if pass_idx == 0:
                        missing_or_mismatch += 1
                    continue
                if status == "child_skip":
                    if pass_idx == 0:
                        child_skipped += 1
                    continue

                if two_pass and pass_idx == 1 and sign_mask_dict is not None and key not in sign_mask_dict:
                    del contrib
                    continue

                if not two_pass:
                    if key in bucket:
                        bucket[key] += contrib
                    else:
                        bucket[key] = contrib
                    del contrib
                    continue

                if pass_idx == 0:
                    if key in bucket:
                        bucket[key] += contrib
                    else:
                        bucket[key] = contrib.clone()
                    del contrib
                else:
                    sm = sign_mask_dict[key]
                    sign_c = torch.sign(contrib).to(torch.int8)
                    mask = (sign_c == sm).to(contrib.dtype)
                    part = contrib * mask
                    del contrib, sign_c, mask
                    if key in bucket:
                        bucket[key] += part
                    else:
                        bucket[key] = part
                    del part

            del child_sd, child_patcher
            gc.collect()

    if not two_pass:
        accum: dict = {}
        run_child_loop(0, accum, None)
        final_bucket = accum
    else:
        accum_signed: dict = {}
        run_child_loop(0, accum_signed, None)
        sign_mask: dict[str, torch.Tensor] = {}
        for key in list(accum_signed.keys()):
            s = accum_signed.pop(key)
            sign_mask[key] = torch.sign(s).to(torch.int8)
            del s
        gc.collect()

        aligned: dict = {}
        run_child_loop(1, aligned, sign_mask)
        del sign_mask
        gc.collect()
        final_bucket = aligned

    patches = {}
    zero_delta_keys = 0

    for key in list(final_bucket.keys()):
        merged_delta = final_bucket.pop(key)
        merged_delta *= float(delta_strength)

        if torch.count_nonzero(merged_delta).item() == 0:
            zero_delta_keys += 1
            del merged_delta
            continue

        ref_tensor = ref_sd[key]
        patches[key] = (
            "diff",
            (
                merged_delta.to(
                    device=ref_tensor.device,
                    dtype=ref_tensor.dtype,
                ),
            ),
        )

    if patches:
        output.add_patches(patches, strength_patch=1.0, strength_model=1.0)

    return output, {
        "merged_keys": len(patches),
        "skipped_keys": len(ref_skipped) + child_skipped + zero_delta_keys,
        "missing_or_mismatch": missing_or_mismatch,
    }


class DARETIESMergeModels:
    """
    Applies a chained stack of Illustrious/SDXL-derived checkpoints against a normal MODEL/CLIP/VAE reference.

    Expected graph:

        Load Checkpoint, Illustrious SDXL
            MODEL -> reference_model
            CLIP  -> reference_clip
            VAE   -> reference_vae

        DARE TIES Model Stack(s)
            -> model_stack

        DARE TIES Merge Models
            -> merged MODEL, CLIP, VAE
    """

    DESCRIPTION = (
        "Task-arithmetic / DARE / TIES merge of an SDXL stack against a reference model.\n"
        "\n"
        "Per child i, base delta is (child_i - reference). Then optionally DARE drop+rescale, "
        "optionally TIES trim (keep top ties_density fraction by magnitude). Weighted contribution "
        "is w_i * block_scale_i(k) * trimmed_delta.\n"
        "\n"
        "merge_mode:\n"
        "  weighted_delta   - sum weighted contributions (plain task arithmetic).\n"
        "  dare_delta       - DARE each child delta, then sum.\n"
        "  ties_delta       - TIES trim each child, two-pass sign election on signed sum, "
        "then sum sign-aligned contributions only.\n"
        "  dare_ties_delta  - DARE then TIES trim, then same two-pass TIES as ties_delta.\n"
        "\n"
        "Final: out = reference + delta_strength * merged_delta (same for CLIP via merge_clip).\n"
        "\n"
        "Order semantics:\n"
        "  weighted_delta is mathematically commutative across stack order (subject to fp32 rounding).\n"
        "  dare_delta / ties_delta / dare_ties_delta are deterministic for a fixed (stack order, seed, "
        "key, child index). stable_key_seed(seed, key, i) binds DARE masks to slot index i, so "
        "reordering entries changes masks and can change TIES sign election — order-sensitive.\n"
        "\n"
        "Optional per-child profiles multiply each child's delta per UNet block (21 samples: "
        "9 IN + 3 MID + 9 OUT). CLIP merge ignores profiles.\n"
        "\n"
        "VAE is passed through from the reference. CLIP merging is opt-in via merge_clip.\n"
        "\n"
        "**merge_math_gpu:** when True (and CUDA is available), run delta / DARE / TIES accumulate "
        "math on the GPU. Often faster than CPU fp32 at the cost of **much higher VRAM** during merge "
        "(especially ties_delta / dare_ties_delta). Leave False if you OOM."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_model": (
                    "MODEL",
                    {"tooltip": "Base / origin model. Children are merged in as deltas relative to this. Typically the base Illustrious or SDXL checkpoint."},
                ),
                "reference_clip": (
                    "CLIP",
                    {"tooltip": "Reference CLIP. Used as origin for CLIP delta computation, or passed straight through if merge_clip='off'."},
                ),
                "reference_vae": (
                    "VAE",
                    {"tooltip": "Reference VAE. Always passed through unchanged; included so the node can return a complete (MODEL, CLIP, VAE) triplet."},
                ),
                "model_stack": (
                    STACK_TYPE,
                    {"tooltip": "Stack of child checkpoints from one or more DARE TIES Model Stack nodes."},
                ),
                "merge_mode": (
                    ["weighted_delta", "dare_delta", "ties_delta", "dare_ties_delta"],
                    {
                        "default": "dare_delta",
                        "tooltip": (
                            "weighted_delta: plain weighted task arithmetic. Stable baseline; ignores drop_rate/ties_density.\n"
                            "dare_delta: DARE drop-and-rescale per child delta, then sum. Uses drop_rate.\n"
                            "ties_delta: TIES trim per child, then two-pass sign-aligned sum. Uses ties_density. "
                            "Resolves sign conflicts between checkpoints (style vs anatomy fights, opposing directions).\n"
                            "dare_ties_delta: DARE then TIES trim, then two-pass sign-aligned sum. Uses both. "
                            "Recommended starting recipe: drop_rate=0.10, ties_density=0.50."
                        ),
                    },
                ),
                "drop_rate": (
                    "FLOAT",
                    {
                        "default": 0.10,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.01,
                        "tooltip": (
                            "DARE drop probability p. Each delta element is dropped with prob p, "
                            "survivors rescaled by 1/(1-p), preserving expectation.\n"
                            "Used when merge_mode or merge_clip is dare_delta or dare_ties_delta. Ignored otherwise.\n"
                            "Sane ranges: 0.05-0.10 conservative, 0.10-0.25 normal, 0.25-0.40 aggressive, "
                            "0.50+ experimental.\n"
                            "Larger stacks tolerate less drop: 9 children -> start at 0.05-0.10."
                        ),
                    },
                ),
                "delta_strength": (
                    "FLOAT",
                    {
                        "default": 1.00,
                        "min": -2.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": (
                            "Scalar multiplier on the summed model delta. Applied after DARE/TIES, before patching.\n"
                            "1.0 = full merge (with normalize_model_weights=True this is a true weighted average), "
                            "<1.0 stays closer to reference, >1.0 extrapolates beyond children, "
                            "negative values invert the merge direction.\n"
                            "Sane ranges: 0.7-1.0 closer to base, 1.0 normal, 1.0-1.25 stronger child influence."
                        ),
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 1234,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": (
                            "Seed for the DARE Bernoulli mask. Combined per-key and per-child slot index via blake2b "
                            "for deterministic, reproducible masks. Same seed + same stack order -> identical merge.\n"
                            "Only affects modes that use DARE (dare_delta, dare_ties_delta)."
                        ),
                    },
                ),
                "normalize_model_weights": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "If True, model_weight values across the active stack entries are rescaled to sum to 1.0 "
                            "(true weighted average; combined with delta_strength=1.0 this is a clean N-way blend).\n"
                            "If False, raw weights are used as multipliers (sums can exceed 1.0; effectively boosts "
                            "child influence)."
                        ),
                    },
                ),
                "merge_clip": (
                    ["off", "weighted_delta", "dare_delta", "ties_delta", "dare_ties_delta"],
                    {
                        "default": "off",
                        "tooltip": (
                            "off: pass reference CLIP through unchanged (recommended default for SDXL; text encoders "
                            "are sensitive to merging).\n"
                            "weighted_delta / dare_delta / ties_delta / dare_ties_delta: same semantics as merge_mode, "
                            "applied to the text encoder stack. Reuses drop_rate and ties_density from above.\n"
                            "Test only when prompts feel too close to base or children clearly altered text behavior."
                        ),
                    },
                ),
                "normalize_clip_weights": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Same as normalize_model_weights but applied to clip_weight values across active "
                            "stack entries. Ignored when merge_clip='off'."
                        ),
                    },
                ),
                "clip_delta_strength": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": -2.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": (
                            "Scalar multiplier on the summed CLIP delta (analogue of delta_strength for the text encoder). "
                            "Default 0.5 is conservative because text encoders are sensitive to merging.\n"
                            "Sane ranges: 0.25-0.50 conservative, 0.50-0.75 normal, 0.75-1.00 aggressive.\n"
                            "Ignored when merge_clip='off'."
                        ),
                    },
                ),
                "ties_density": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.01,
                        "max": 1.00,
                        "step": 0.01,
                        "tooltip": (
                            "TIES trim density: keep the largest-magnitude ties_density fraction of each child delta "
                            "(zero the rest), then run sign-aligned merge. 1.0 keeps everything (sign election only); "
                            "lower values discard more of each child's small noise.\n"
                            "Used when merge_mode or merge_clip is ties_delta or dare_ties_delta. Ignored otherwise.\n"
                            "Sane ranges: 0.70-1.00 conservative, 0.40-0.70 normal, 0.20-0.40 aggressive."
                        ),
                    },
                ),
                "merge_math_gpu": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "If True (and CUDA is available), run weighted delta / DARE / TIES math on GPU — "
                            "often faster than CPU fp32.\n"
                            "Uses substantially more VRAM while merging (TIES two-pass keeps large fp32 "
                            "tensors hot). Disable if you hit OOM; keep False for lowest VRAM.\n"
                            "Placed last so saved workflows match earlier widgets by index (don’t reorder above)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "STRING")
    RETURN_NAMES = ("model", "clip", "vae", "merge_report")
    OUTPUT_TOOLTIPS = (
        "Merged MODEL: reference_model with summed child deltas applied as a single 'diff' patch per merged key.",
        "Merged CLIP (cloned reference if merge_clip='off' or unchanged on the off-path).",
        "Reference VAE, passed through unchanged.",
        "Human-readable report: stack contents, profiles, effective weights, drop rate, TIES density, "
        "delta strengths, and per-section merged/skipped/mismatch key counts.",
    )
    FUNCTION = "apply_merge"
    CATEGORY = "advanced/model_merging/dare_ties"

    def apply_merge(
        self,
        reference_model,
        reference_clip,
        reference_vae,
        model_stack,
        merge_mode,
        drop_rate,
        delta_strength,
        seed,
        normalize_model_weights,
        merge_clip,
        normalize_clip_weights,
        clip_delta_strength,
        ties_density,
        merge_math_gpu,
    ):
        entries = list(model_stack)

        if len(entries) == 0:
            raise ValueError("DARE TIES Merge Models: model_stack is empty.")

        compute_device = resolve_merge_compute_device(bool(merge_math_gpu))

        if normalize_model_weights:
            model_weights = normalize_weights(entries, "model_weight")
        else:
            model_weights = [max(0.0, float(e.get("model_weight", 0.0))) for e in entries]

        if normalize_clip_weights:
            clip_weights = normalize_weights(entries, "clip_weight")
        else:
            clip_weights = [max(0.0, float(e.get("clip_weight", 0.0))) for e in entries]

        n_model_keys = len(reference_model.model_state_dict("diffusion_model."))
        need_clip = merge_clip != "off"
        n_clip_keys = len(reference_clip.patcher.model_state_dict()) if need_clip else 0
        n = len(entries)

        model_passes = 2 if merge_mode in ("ties_delta", "dare_ties_delta") else 1
        clip_passes = 2 if need_clip and merge_clip in ("ties_delta", "dare_ties_delta") else 1

        pbar_total = model_passes * (n + n * n_model_keys)
        if need_clip:
            pbar_total += clip_passes * (n + n * n_clip_keys)
        pbar = comfy.utils.ProgressBar(pbar_total)

        loaded_names = [e["ckpt_name"] for e in entries]
        child_profiles = [e.get("profile") for e in entries]

        model_merge_method = merge_mode.removesuffix("_delta")

        def make_model_loader(idx):
            def _load():
                ckpt_name = entries[idx]["ckpt_name"]
                m, _ = load_checkpoint_components(ckpt_name, output_clip=False)
                pbar.update(1)
                return m
            return _load

        model_loaders = [make_model_loader(i) for i in range(n)]

        merged_model, model_stats = merge_patcher_against_reference(
            reference_patcher=reference_model,
            child_loaders=model_loaders,
            child_weights=model_weights,
            prefix="diffusion_model.",
            merge_method=model_merge_method,
            drop_rate=float(drop_rate),
            ties_density=float(ties_density),
            delta_strength=delta_strength,
            seed=seed,
            clip_mode=False,
            pbar=pbar,
            child_profiles=child_profiles,
            compute_device=compute_device,
        )

        gc.collect()

        if not need_clip:
            merged_clip = reference_clip.clone()
            clip_stats = {
                "merged_keys": 0,
                "skipped_keys": 0,
                "missing_or_mismatch": 0,
            }
        else:
            clip_merge_method = merge_clip.removesuffix("_delta")

            def make_clip_loader(idx):
                def _load():
                    ckpt_name = entries[idx]["ckpt_name"]
                    _, c = load_checkpoint_components(ckpt_name, output_clip=True)
                    pbar.update(1)
                    return c.patcher
                return _load

            clip_loaders = [make_clip_loader(i) for i in range(n)]

            merged_clip_patcher, clip_stats = merge_patcher_against_reference(
                reference_patcher=reference_clip.patcher,
                child_loaders=clip_loaders,
                child_weights=clip_weights,
                prefix=None,
                merge_method=clip_merge_method,
                drop_rate=float(drop_rate),
                ties_density=float(ties_density),
                delta_strength=clip_delta_strength,
                seed=int(seed) + 7777777,
                clip_mode=True,
                pbar=pbar,
                child_profiles=[None] * n,
                compute_device=compute_device,
            )
            merged_clip = reference_clip.clone()
            merged_clip.patcher = merged_clip_patcher
            gc.collect()

        merged_vae = reference_vae

        prof_summaries = []
        for i, e in enumerate(entries):
            p = e.get("profile")
            if p is None:
                prof_summaries.append(f"  [{i}] none")
            else:
                nm = p.get("name", "?")
                dn = p.get("display_name") or ""
                label = f"{nm} ({dn})" if dn and dn != nm else nm
                prof_summaries.append(f"  [{i}] {label}")

        model_drop_report = float(drop_rate) if merge_mode in ("dare_delta", "dare_ties_delta") else 0.0
        clip_drop_report = float(drop_rate) if need_clip and merge_clip in ("dare_delta", "dare_ties_delta") else 0.0

        report_lines = [
            "DARE TIES Merge Models",
            f"Stack entries: {len(entries)}",
            f"Merge math device: {'CUDA ' + str(compute_device) if compute_device is not None else 'CPU (fp32)'}",
            f"Loaded checkpoints: {', '.join(loaded_names)}",
            "Per-slot profiles:",
            *prof_summaries,
            f"Model merge mode: {merge_mode}",
            f"Model drop rate: {model_drop_report}",
            f"Model delta strength: {delta_strength}",
            f"Model weights: {model_weights}",
            f"Model merged keys: {model_stats['merged_keys']}",
            f"Model skipped keys: {model_stats['skipped_keys']}",
            f"Model missing/mismatch: {model_stats['missing_or_mismatch']}",
        ]
        if merge_mode in ("ties_delta", "dare_ties_delta"):
            report_lines.append(f"Model TIES trim density: {float(ties_density)}")
        report_lines += [
            f"CLIP merge mode: {merge_clip}",
            f"CLIP drop rate: {clip_drop_report}",
            f"CLIP delta strength: {clip_delta_strength}",
            f"CLIP weights: {clip_weights}",
            f"CLIP merged keys: {clip_stats['merged_keys']}",
            f"CLIP skipped keys: {clip_stats['skipped_keys']}",
            f"CLIP missing/mismatch: {clip_stats['missing_or_mismatch']}",
        ]
        if need_clip and merge_clip in ("ties_delta", "dare_ties_delta"):
            report_lines.append(f"CLIP TIES trim density: {float(ties_density)}")
        report_lines.append("VAE: reference VAE passed through")

        gc.collect()
        comfy.model_management.soft_empty_cache()

        return (
            merged_model,
            merged_clip,
            merged_vae,
            "\n".join(report_lines),
        )
