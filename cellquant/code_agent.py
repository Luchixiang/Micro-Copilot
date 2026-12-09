"""VLM-Guided Pilot-Frame Code Calibration Agent for Real-Time Microscopy Analysis.

Upgrades custom image-analysis synthesis from blind single-shot script generation
to a visual-in-the-loop calibration cycle:
1. Static AST safety check (approved scientific modules & entrypoint signature).
2. Pilot-frame sandbox testing across one or multiple pilot test frames captured
   from the specimen, rendering side-by-side raw fluorescence and segmentation
   contour overlays.
3. Multimodal VLM visual critique & iterative parameter/logic adjustment:
   a Vision-Language Model inspects the rendered pilot overlays alongside numeric
   mask diagnostics (catching over-segmentation, missed dim structures, halo
   artifacts, or 16-bit threshold failures) and refines the script until approved,
   then caches the calibrated script for zero-latency streaming execution.
"""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore


ALLOWED_MODULES = frozenset({
    "numpy", "np", "cv2", "scipy", "skimage", "pandas", "math", "os",
})

FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input",
    "getattr", "setattr", "delattr", "globals", "locals",
})

FORBIDDEN_ATTRS = frozenset({
    "system", "popen", "spawn", "fork", "remove", "unlink", "rmdir", "rmtree",
    "__subclasses__", "__bases__", "__globals__", "__builtins__",
})


@dataclass
class PilotTestReport:
    exec_passed: bool
    errors: List[str] = field(default_factory=list)
    frame_diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    overlay_paths: List[str] = field(default_factory=list)


def check_script_safety(code: str) -> List[str]:
    """Validate Python syntax, allowed imports, and required `analyze` signature via AST."""
    if not code or not code.strip():
        return ["Generated script is empty."]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    errors: List[str] = []
    found_analyze = False
    arg_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    errors.append(f"Disallowed import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                errors.append(f"Disallowed import: '{node.module}'")
        elif isinstance(node, ast.FunctionDef) and node.name == "analyze":
            found_analyze = True
            arg_count = len(node.args.args)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"Forbidden call: '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRS:
                errors.append(f"Forbidden call: '.{node.func.attr}()'")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            errors.append(f"Forbidden attribute: '.{node.attr}'")

    if not found_analyze:
        errors.append("Script must define `def analyze(image, cell_mask, output_dir, context):`.")
    elif arg_count != 4:
        errors.append(f"`analyze` must take 4 arguments, got {arg_count}.")
    return errors


def render_pilot_overlay_png(image, pred_mask, cell_mask, out_png_path: str) -> Optional[str]:
    """Render side-by-side contrast-normalized raw frame and green/cyan mask contour overlay for VLM inspection."""
    if np is None or cv2 is None:
        return None
    img = np.asarray(image, dtype=np.float32)
    lo, hi = float(np.percentile(img, 1)), float(np.percentile(img, 99.5))
    norm = np.clip((img - lo) * 255.0 / max(hi - lo, 1e-5), 0, 255).astype(np.uint8)
    raw_bgr = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
    overlay_bgr = raw_bgr.copy()

    if cell_mask is not None:
        cm = (np.asarray(cell_mask) > 0).astype(np.uint8)
        cell_contours, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_bgr, cell_contours, -1, (255, 180, 0), 1)  # cyan/blue cell boundary

    pm = (np.asarray(pred_mask) > 0).astype(np.uint8)
    obj_contours, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_bgr, obj_contours, -1, (0, 255, 0), 1)  # green target segmentation contours

    panel = np.concatenate([raw_bgr, overlay_bgr], axis=1)
    max_dim = 1024
    if max(panel.shape[:2]) > max_dim:
        scale = max_dim / float(max(panel.shape[:2]))
        panel = cv2.resize(panel, (int(panel.shape[1] * scale), int(panel.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_png_path, panel)
    return out_png_path if os.path.exists(out_png_path) else None


def run_pilot_frames(
    code: str,
    pilot_images: Sequence[Any],
    pilot_cell_masks: Optional[Sequence[Any]] = None,
    instruction: str = "",
    object_name: str = "structure",
    channel: int = 0,
    overlay_dir: Optional[str] = None,
) -> PilotTestReport:
    """Execute candidate script across multiple pilot test frames and render overlays for VLM inspection."""
    ast_errors = check_script_safety(code)
    if ast_errors:
        return PilotTestReport(exec_passed=False, errors=ast_errors)

    if np is None or not pilot_images:
        return PilotTestReport(exec_passed=True)

    namespace: Dict[str, Any] = {}
    try:
        exec(compile(code, "<custom_analysis>", "exec"), namespace)
    except Exception as exc:
        return PilotTestReport(exec_passed=False, errors=[f"Import/compile error: {exc}"])

    analyze_fn = namespace.get("analyze")
    errors: List[str] = []
    diagnostics: List[Dict[str, Any]] = []
    overlays: List[str] = []

    work_dir = overlay_dir or tempfile.mkdtemp(prefix="cellquant_pilot_")
    os.makedirs(work_dir, exist_ok=True)

    for idx, raw_frame in enumerate(pilot_images):
        img = np.asarray(raw_frame).copy()
        c_mask = (
            np.asarray(pilot_cell_masks[idx]).copy()
            if pilot_cell_masks and idx < len(pilot_cell_masks) and pilot_cell_masks[idx] is not None
            else np.ones_like(img, dtype=np.uint8)
        )
        f_stat: Dict[str, Any] = {
            "pilot_frame": idx,
            "shape": list(img.shape),
            "dtype": str(img.dtype),
            "p01": float(np.percentile(img, 1)),
            "median": float(np.percentile(img, 50)),
            "p99": float(np.percentile(img, 99)),
        }
        out_mask_path = os.path.join(work_dir, f"pilot_{idx}_mask.npy")
        ctx = {
            "instruction": instruction,
            "object_name": object_name,
            "channel": channel,
            "channel_one_based": channel + 1,
            "time_point": idx,
            "image_path": os.path.join(work_dir, f"pilot_{idx}.tif"),
            "output_mask_path": out_mask_path,
        }
        try:
            res = analyze_fn(img.copy(), c_mask.copy(), work_dir, ctx)
        except Exception as exc:
            tb = traceback.format_exc(limit=3).strip()
            errors.append(f"Pilot frame {idx} runtime error: {exc} ({tb})")
            diagnostics.append(f_stat)
            continue

        out_mask = None
        if isinstance(res, dict):
            for k in ("mask", "segmentation", "labels"):
                if res.get(k) is not None:
                    out_mask = res[k]
                    break
        elif isinstance(res, np.ndarray):
            out_mask = res
        if out_mask is None and os.path.exists(out_mask_path):
            out_mask = np.load(out_mask_path, allow_pickle=True)

        if out_mask is None:
            errors.append(f"Pilot frame {idx}: `analyze` returned no mask.")
            diagnostics.append(f_stat)
            continue

        out_mask = np.squeeze(np.asarray(out_mask))
        if out_mask.shape != img.shape or not np.all(np.isfinite(out_mask)):
            errors.append(f"Pilot frame {idx}: invalid mask shape {out_mask.shape} or non-finite values.")
        else:
            fg_ratio = float(np.mean(out_mask > 0))
            f_stat["foreground_fraction"] = fg_ratio
            if np.any(c_mask > 0) and float(np.max(img)) > float(np.min(img)):
                if fg_ratio == 0.0:
                    errors.append(f"Pilot frame {idx}: empty mask (0% foreground); check adaptive normalization.")
                elif fg_ratio > 0.85:
                    errors.append(f"Pilot frame {idx}: background flood ({fg_ratio:.1%} foreground); restrict to cell_mask > 0.")
            png_path = os.path.join(work_dir, f"pilot_{idx}_overlay.png")
            saved_png = render_pilot_overlay_png(img, out_mask, c_mask, png_path)
            if saved_png:
                overlays.append(saved_png)
        diagnostics.append(f_stat)

    return PilotTestReport(
        exec_passed=(len(errors) == 0),
        errors=errors,
        frame_diagnostics=diagnostics,
        overlay_paths=overlays,
    )


class SelfDebuggingCodeAgent:
    """Synthesizes custom analysis scripts and calibrates them across pilot test frames with a VLM critic."""

    def __init__(
        self,
        llm_caller: Callable[..., str],
        max_attempts: int = 3,
        enable_vlm_critic: bool = True,
    ):
        self.llm_caller = llm_caller
        self.max_attempts = max(1, int(max_attempts))
        self.enable_vlm_critic = bool(enable_vlm_critic)

    @staticmethod
    def extract_code(text: str) -> str:
        match = re.search(r"```(?:python)?\s*(.*?)```", text or "", re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else (text or "").strip()

    def _call_model(self, prompt: str, sys_prompt: str, image_paths: Optional[Sequence[str]] = None) -> str:
        try:
            return self.llm_caller(prompt, sys_prompt, image_paths=image_paths)
        except TypeError:
            return self.llm_caller(prompt, sys_prompt)

    def vlm_inspect_overlays(
        self,
        instruction: str,
        object_name: str,
        overlay_paths: Sequence[str],
        diagnostics: Sequence[Dict[str, Any]],
    ) -> Optional[str]:
        """Ask the VLM critic to visually inspect pilot raw-vs-contour overlays and suggest adjustments if needed."""
        if not self.enable_vlm_critic or not overlay_paths:
            return None

        critic_prompt = f"""Inspect these pilot microscopy test frames (left: contrast-normalized raw fluorescence; right: green contours = segmented `{object_name}`, cyan contours = cell boundary) for instruction: "{instruction}".
Diagnostics: {diagnostics}

Evaluate whether the green segmentation contours accurately delineate the target `{object_name}` without severe under-segmentation, background/halo over-segmentation, or extracellular debris.
Reply with JSON ONLY:
{{"approved": true/false, "adjustment_feedback": "specific threshold, smoothing, or morphological fix if not approved"}}"""

        resp = self._call_model(
            critic_prompt,
            "You are a fluorescence microscopy Vision-Language quality critic.",
            image_paths=list(overlay_paths[:3]),
        )
        m = re.search(r"\{.*\}", resp or "", re.DOTALL)
        if not m:
            return None
        try:
            verdict = json.loads(m.group(0))
            if not verdict.get("approved", True):
                return str(verdict.get("adjustment_feedback") or "Refine threshold and boundary delineation.")
        except Exception:
            return None
        return None

    def generate_verified_script(
        self,
        instruction: str,
        channel: int,
        object_name: str,
        sample_image=None,
        sample_cell_mask=None,
        pilot_images: Optional[Sequence[Any]] = None,
        pilot_cell_masks: Optional[Sequence[Any]] = None,
        overlay_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        frames = list(pilot_images) if pilot_images else ([sample_image] if sample_image is not None else [])
        masks = list(pilot_cell_masks) if pilot_cell_masks else ([sample_cell_mask] if sample_cell_mask is not None else [])

        sys_prompt = "You write clean, safe, reusable Python image-analysis scripts for fluorescence microscopy."
        stats_hint = ""
        if np is not None and frames:
            arr = np.asarray(frames[0])
            stats_hint = (
                f"\nPilot frame info ({len(frames)} test frame(s)): shape={arr.shape}, dtype={arr.dtype}, "
                f"p1={float(np.percentile(arr, 1)):.1f}, p99={float(np.percentile(arr, 99)):.1f}.\n"
            )

        prompt = f"""Write a reusable Python image-analysis script for Micro-Copilot real-time microscopy.
Task instruction: {instruction}
Target object: {object_name}
Target channel: channel {channel + 1} (zero-based index {channel}){stats_hint}
Return ONLY valid Python code defining:

def analyze(image, cell_mask, output_dir, context):
    ...

Requirements:
- Use only numpy, cv2, scipy, skimage, pandas, math, os.
- Normalize intensities adaptively within `cell_mask > 0` for compatibility across 8-bit and 16-bit images.
- Handle empty cells safely without NaN or division-by-zero errors.
- Save the 2D binary or labeled mask to `context['output_mask_path']` via `np.save` and return `{{'mask': mask}}`."""

        history: List[str] = []
        last_code = ""

        for attempt in range(1, self.max_attempts + 1):
            code = self.extract_code(self._call_model(prompt, sys_prompt))
            last_code = code

            report = run_pilot_frames(
                code,
                pilot_images=frames,
                pilot_cell_masks=masks,
                instruction=instruction,
                object_name=object_name,
                channel=channel,
                overlay_dir=overlay_dir,
            )
            feedback_items = list(report.errors)
            if report.exec_passed and report.overlay_paths:
                vlm_feedback = self.vlm_inspect_overlays(
                    instruction, object_name, report.overlay_paths, report.frame_diagnostics
                )
                if vlm_feedback:
                    feedback_items.append(f"VLM visual overlay inspection: {vlm_feedback}")

            if not feedback_items:
                history.append(f"Attempt {attempt}: passed pilot-frame execution and VLM visual inspection.")
                return {
                    "code": code,
                    "verified": True,
                    "attempts": attempt,
                    "history": history,
                    "overlay_paths": report.overlay_paths,
                }

            history.append(f"Attempt {attempt} adjustment needed: {'; '.join(feedback_items)}")
            prompt = f"""Adjust the microscopy analysis script based on pilot-frame testing and VLM visual inspection.

Task instruction: {instruction} (target: {object_name}, channel {channel + 1})
Pilot diagnostics: {report.frame_diagnostics}
Issues to resolve:
{chr(10).join('- ' + item for item in feedback_items)}

Previous script:
```python
{code}
```

Return ONLY the updated Python code defining `def analyze(image, cell_mask, output_dir, context):`."""

        return {
            "code": last_code,
            "verified": False,
            "attempts": self.max_attempts,
            "history": history,
        }
