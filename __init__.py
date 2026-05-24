from .dare_ties_profile import (
    NODE_CLASS_MAPPINGS_PROFILE,
    NODE_DISPLAY_NAME_MAPPINGS_PROFILE,
    register_profile_routes,
    seed_starter_profiles,
)
from .dare_ties_stack import DARETIESModelStack
from .dare_ties_stack_visualizer import DARETIESStackVisualizer
from .dare_ties_apply import DARETIESMergeModels

seed_starter_profiles()
register_profile_routes()

NODE_CLASS_MAPPINGS = {
    **NODE_CLASS_MAPPINGS_PROFILE,
    "DARETIESModelStack": DARETIESModelStack,
    "DARETIESStackVisualizer": DARETIESStackVisualizer,
    "DARETIESMergeModels": DARETIESMergeModels,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **NODE_DISPLAY_NAME_MAPPINGS_PROFILE,
    "DARETIESModelStack": "\U0001f9ec XS \u00b7 DARE TIES Model Stack",
    "DARETIESStackVisualizer": "\U0001f9ec XS \u00b7 DARE TIES Stack Visualizer",
    "DARETIESMergeModels": "\U0001f9ec XS \u00b7 DARE TIES Merge Models",
}

WEB_DIRECTORY = "./js"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]

print("[ComfyUI_XS_DARE_TIES] Loaded")
