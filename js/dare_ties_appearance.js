/**
 * XS · DARE TIES brand appearance.
 * Paints the branded nodes with a blue title bar + pink body for instant recognition.
 */
import { app } from "../../scripts/app.js";

const TITLE_COLOR = "#1e3a8a";
const BODY_COLOR = "#831843";

const BRANDED_CLASSES = new Set([
    "DARETIESModelStack",
    "DARETIESMergeModels",
    "DARETIESProfile",
    "DARETIESStackVisualizer",
]);

app.registerExtension({
    name: "ComfyUI_XS_DARE_TIES.appearance",

    nodeCreated(node) {
        if (!BRANDED_CLASSES.has(node.comfyClass)) return;
        node.color = TITLE_COLOR;
        node.bgcolor = BODY_COLOR;
    },
});
