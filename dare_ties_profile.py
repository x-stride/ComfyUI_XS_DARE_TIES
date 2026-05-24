"""
Disk-backed quadratic-bezier UNet block profiles for DARE TIES merge.

Profiles live under user/default/dare_ties_profiles/*.json
REST API under /dare_ties_profiles/* for the frontend editor.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil

from aiohttp import web

import folder_paths

PROFILE_TYPE = "DARE_TIES_PROFILE"
PROFILE_INLINE = "<inline>"
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
DEFAULT_BEZIER = [{"x": 0.0, "y": 1.0}, {"x": 0.5, "y": 1.0}, {"x": 1.0, "y": 1.0}]
_VERSION = 1
_ROUTES_REGISTERED = False
_STARTER_SEEDED = False

STARTER_PROFILES: dict[str, dict] = {
    "flat_full": {
        "bezier": [{"x": 0.0, "y": 1.0}, {"x": 0.5, "y": 1.0}, {"x": 1.0, "y": 1.0}],
        "display_name": "Flat - full strength",
        "description": "Pass-through: full child delta at every UNet block. Equivalent to no profile.",
    },
    "flat_half": {
        "bezier": [{"x": 0.0, "y": 0.5}, {"x": 0.5, "y": 0.5}, {"x": 1.0, "y": 0.5}],
        "display_name": "Flat - half strength",
        "description": "Half child delta everywhere. Subtle merge that stays close to the reference.",
    },
    "transfer_style": {
        "bezier": [{"x": 0.0, "y": 0.0}, {"x": 0.5, "y": 0.5}, {"x": 1.0, "y": 1.0}],
        "display_name": "Transfer style only",
        "description": "Child contributes mostly OUT blocks (style/color/detail). Reference IN composition is preserved. Use to graft a look onto an existing base.",
    },
    "preserve_style": {
        "bezier": [{"x": 0.0, "y": 1.0}, {"x": 0.5, "y": 0.5}, {"x": 1.0, "y": 0.0}],
        "display_name": "Preserve base style",
        "description": "Child contributes mostly IN blocks (composition/layout). Reference OUT style/colors are kept. Use to import poses or framing without restyling.",
    },
    "boost_coherence": {
        "bezier": [{"x": 0.0, "y": 0.0}, {"x": 0.5, "y": 1.5}, {"x": 1.0, "y": 0.0}],
        "display_name": "Boost global coherence",
        "description": "Strong middle-block bell (extrapolated 1.5x). Pulls in child lighting and scene-level structure while leaving IN/OUT untouched.",
    },
    "keep_coherence": {
        "bezier": [{"x": 0.0, "y": 1.0}, {"x": 0.5, "y": -0.5}, {"x": 1.0, "y": 1.0}],
        "display_name": "Keep base coherence",
        "description": "MID inverted; child IN+OUT blended in. Keeps reference lighting/scene framing while remixing layout edges and surface details.",
    },
    "soft_boost_coherence": {
        "bezier": [{"x": 0.0, "y": 0.0}, {"x": 0.5, "y": 1.0}, {"x": 1.0, "y": 0.0}],
        "display_name": "Soft boost coherence",
        "description": "Gentler middle-block bell, peak at 1.0. Same intent as boost_coherence without extrapolation.",
    },
    "soft_keep_coherence": {
        "bezier": [{"x": 0.0, "y": 1.0}, {"x": 0.5, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        "display_name": "Soft keep coherence",
        "description": "Trough at MID stops at 0.0. Suppresses child global structure but keeps IN+OUT contributions.",
    },
}


def profile_dir() -> str:
    base = os.path.join(folder_paths.get_user_directory(), "default", "dare_ties_profiles")
    os.makedirs(base, exist_ok=True)
    return base


def _migrate_legacy_profile_dir() -> None:
    """Rename the old dare_sdxl_profiles dir to dare_ties_profiles if present and target absent."""
    base_user = os.path.join(folder_paths.get_user_directory(), "default")
    old = os.path.join(base_user, "dare_sdxl_profiles")
    new = os.path.join(base_user, "dare_ties_profiles")
    if os.path.isdir(old) and not os.path.exists(new):
        try:
            shutil.move(old, new)
            logging.info(
                "[ComfyUI_XS_DARE_TIES] migrated profile dir %s -> %s", old, new
            )
        except OSError as e:
            logging.warning(
                "[ComfyUI_XS_DARE_TIES] could not migrate legacy profile dir %s: %s",
                old,
                e,
            )


def seed_starter_profiles() -> None:
    """Write the starter pack to disk if the profile dir contains no profiles yet."""
    global _STARTER_SEEDED
    if _STARTER_SEEDED:
        return
    _STARTER_SEEDED = True
    _migrate_legacy_profile_dir()
    try:
        if list_profiles():
            return
        for name, meta in STARTER_PROFILES.items():
            try:
                write_profile(
                    name,
                    meta["bezier"],
                    display_name=meta.get("display_name"),
                    description=meta.get("description"),
                )
            except Exception as e:
                logging.warning("[ComfyUI_XS_DARE_TIES] could not seed profile %r: %s", name, e)
        logging.info(
            "[ComfyUI_XS_DARE_TIES] Seeded %d starter profiles in %s",
            len(STARTER_PROFILES),
            profile_dir(),
        )
    except Exception as e:
        logging.warning("[ComfyUI_XS_DARE_TIES] seed_starter_profiles failed: %s", e)


def _safe_profile_path(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"Invalid profile name: {name!r}")
    base = os.path.abspath(profile_dir())
    candidate = os.path.abspath(os.path.join(base, name + ".json"))
    try:
        common = os.path.commonpath([base, candidate])
    except ValueError:
        raise ValueError("Invalid profile path") from None
    if common != base:
        raise ValueError("Profile path escapes profile directory")
    return candidate


def list_profiles() -> list[str]:
    d = profile_dir()
    out = []
    for fn in os.listdir(d):
        if fn.endswith(".json") and os.path.isfile(os.path.join(d, fn)):
            out.append(fn[:-5])
    return sorted(out)


def read_profile(name: str) -> dict:
    path = _safe_profile_path(name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Profile not found: {name}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    bezier = data.get("bezier")
    _validate_bezier(bezier)
    return {
        "name": data.get("name", name),
        "bezier": bezier,
        "version": data.get("version", _VERSION),
        "display_name": _coerce_text(data.get("display_name")),
        "description": _coerce_text(data.get("description")),
    }


def write_profile(name: str, bezier: list, display_name: str | None = None, description: str | None = None) -> None:
    path = _safe_profile_path(name)
    _validate_bezier(bezier)
    payload: dict = {"name": name, "bezier": bezier, "version": _VERSION}
    dn = _coerce_text(display_name)
    ds = _coerce_text(description)
    if dn:
        payload["display_name"] = dn
    if ds:
        payload["description"] = ds
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    shutil.move(tmp, path)


def _coerce_text(v) -> str:
    if v is None:
        return ""
    if not isinstance(v, str):
        return ""
    return v.strip()[:512]


def list_profiles_meta() -> list[dict]:
    out = []
    for name in list_profiles():
        try:
            data = read_profile(name)
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        out.append(
            {
                "name": name,
                "display_name": data.get("display_name") or "",
                "description": data.get("description") or "",
            }
        )
    return out


def delete_profile(name: str) -> None:
    path = _safe_profile_path(name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Profile not found: {name}")
    os.remove(path)


def _validate_bezier(bezier) -> None:
    if not isinstance(bezier, list) or len(bezier) != 3:
        raise ValueError("bezier must be a list of exactly 3 points")
    for p in bezier:
        if not isinstance(p, dict) or "x" not in p or "y" not in p:
            raise ValueError("each bezier point must be a dict with x and y")


def sample_bezier_y_21(bezier: list) -> list[float]:
    """Quadratic Bezier y-component at t = i/20 for i in 0..20."""
    _validate_bezier(bezier)
    y0 = float(bezier[0]["y"])
    y1 = float(bezier[1]["y"])
    y2 = float(bezier[2]["y"])
    out = []
    for i in range(21):
        t = i / 20.0
        mt = 1.0 - t
        y = mt * mt * y0 + 2 * mt * t * y1 + t * t * y2
        out.append(float(y))
    return out


def build_profile_dict(name: str, bezier: list, display_name: str = "", description: str = "") -> dict:
    return {
        "name": name,
        "display_name": display_name or "",
        "description": description or "",
        "bezier": bezier,
        "block_weights": sample_bezier_y_21(bezier),
    }


def register_profile_routes() -> None:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    try:
        from server import PromptServer
    except ImportError:
        logging.warning("[ComfyUI_XS_DARE_TIES] PromptServer not available; profile REST API skipped")
        return
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        logging.warning("[ComfyUI_XS_DARE_TIES] PromptServer.instance is None; profile REST API skipped")
        return
    routes = inst.routes

    @routes.get("/dare_ties_profiles/list")
    async def route_list(_request):
        try:
            return web.json_response({"profiles": list_profiles_meta()})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    @routes.get("/dare_ties_profiles/get/{name}")
    async def route_get(request):
        name = request.match_info["name"]
        try:
            data = read_profile(name)
            return web.json_response(
                {
                    "name": data["name"],
                    "bezier": data["bezier"],
                    "display_name": data.get("display_name", ""),
                    "description": data.get("description", ""),
                }
            )
        except FileNotFoundError as e:
            return web.json_response({"error": str(e)}, status=404)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

    @routes.post("/dare_ties_profiles/save")
    async def route_save(request):
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid JSON"}, status=400)
        name = body.get("name")
        bezier = body.get("bezier")
        if not isinstance(name, str):
            return web.json_response({"error": "missing name"}, status=400)
        try:
            write_profile(
                name,
                bezier,
                display_name=body.get("display_name"),
                description=body.get("description"),
            )
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except OSError as e:
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({"ok": True})

    @routes.delete("/dare_ties_profiles/{name}")
    async def route_delete(request):
        name = request.match_info["name"]
        try:
            delete_profile(name)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        except FileNotFoundError as e:
            return web.json_response({"error": str(e)}, status=404)
        return web.json_response({"ok": True})

    _ROUTES_REGISTERED = True
    logging.info("[ComfyUI_XS_DARE_TIES] Registered /dare_ties_profiles REST routes")


class DARETIESProfileNode:
    """
    Loads or edits a quadratic bezier curve; outputs 21 UNet block multipliers (SDXL: 9 IN + 3 MID + 9 OUT).
    """

    DESCRIPTION = (
        "Bezier-driven per-block weight curve for DARE TIES Merge Models.\n"
        "Sampled at 21 points along the SDXL UNet depth (9 IN + 3 MID + 9 OUT).\n"
        "\n"
        "Curve x-axis maps to UNet depth:\n"
        "  left  (IN00..IN08) -> composition / spatial layout (esp. IN07-IN08)\n"
        "  middle (MID00..MID02) -> global coherence, background, lighting\n"
        "  right (OUT00..OUT08) -> style, color, texture, fine detail\n"
        "                          (OUT00 = subject features, OUT01 = style adjectives)\n"
        "\n"
        "Curve y-axis is the per-block multiplier on each child's delta. y=1 means full child\n"
        "delta at that block, y=0 means no contribution, y<0 inverts, y>1 extrapolates.\n"
        "Range -0.5..+1.5 covers all common merge presets (flat, bell, trough, gradient).\n"
        "\n"
        "Save/load JSON profiles under user/default/dare_ties_profiles/. Each profile may include\n"
        "a human display_name and description, shown beneath the curve and in the merge report.\n"
        "A starter pack is seeded on first run (transfer_style, preserve_style, boost_coherence,\n"
        "keep_coherence, flat_full, flat_half, plus 'soft' variants). Connect the output to a\n"
        "stack slot's optional profile input."
    )

    @classmethod
    def INPUT_TYPES(cls):
        names = [PROFILE_INLINE] + list_profiles()
        return {
            "required": {
                "profile_name": (
                    names,
                    {
                        "default": PROFILE_INLINE,
                        "tooltip": (
                            "Pick a saved profile or '<inline>' to use only the curve from this node "
                            "(not persisted until you Save)."
                        ),
                    },
                ),
                "bezier": (
                    "STRING",
                    {
                        "default": json.dumps(DEFAULT_BEZIER),
                        "tooltip": "Three control points as JSON [{x,y},{x,y},{x,y}]. Edited visually when the frontend loads.",
                    },
                ),
            },
        }

    RETURN_TYPES = (PROFILE_TYPE,)
    RETURN_NAMES = ("profile",)
    OUTPUT_TOOLTIPS = (
        "Profile dict: name, bezier control points, block_weights[21] for UNet input/middle/output blocks.",
    )
    FUNCTION = "make_profile"
    CATEGORY = "advanced/model_merging/dare_ties"

    def make_profile(self, profile_name: str, bezier: str):
        if profile_name != PROFILE_INLINE:
            try:
                disk = read_profile(profile_name)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"DARE TIES Profile: saved profile {profile_name!r} not found. Refresh the list or pick '<inline>'."
                ) from None
            return (
                build_profile_dict(
                    disk["name"],
                    disk["bezier"],
                    display_name=disk.get("display_name", ""),
                    description=disk.get("description", ""),
                ),
            )
        try:
            bezier_list = json.loads(bezier)
        except json.JSONDecodeError as e:
            raise ValueError(f"DARE TIES Profile: invalid bezier JSON: {e}") from e
        _validate_bezier(bezier_list)
        return (build_profile_dict(PROFILE_INLINE, bezier_list),)


NODE_CLASS_MAPPINGS_PROFILE = {
    "DARETIESProfile": DARETIESProfileNode,
}

NODE_DISPLAY_NAME_MAPPINGS_PROFILE = {
    "DARETIESProfile": "\U0001f9ec XS \u00b7 DARE TIES Profile",
}
