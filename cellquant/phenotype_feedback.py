"""Online phenotype feedback controller connecting Real-Time Analysis to Smart Imaging.

Implements the closed-loop feedback arrow in Fig. 1a (`Real-Time Analysis -> Smart Imaging`):
1. Readout-Intensity-Agnostic Spatial Yield Weighting: consumes streaming per-FOV valid
   reporter-positive cell fractions and organelle detection counts from `result_queue`,
   up-weighting viable reporter-expressing neighborhoods while down-weighting blank or
   untransfected regions without biasing target fluorescence intensity distributions.
2. Information-Gain Adaptive Stopping: monitors marginal batch-to-batch distributional
   information gain (Jensen-Shannon divergence in bits between cumulative empirical
   phenotype distributions across successive cell batches) and terminates acquisition once
   additional batches yield negligible new phenotypic information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


def batch_js_information_gain_bits(
    prev_vals: Sequence[float],
    cur_vals: Sequence[float],
    n_bins: int = 16,
) -> float:
    """Compute Jensen-Shannon distributional information gain D_JS(P_cur || P_prev) in bits."""
    if not prev_vals or not cur_vals or n_bins < 2:
        return 0.0
    lo = min(min(prev_vals), min(cur_vals))
    hi = max(max(prev_vals), max(cur_vals))
    if hi <= lo + 1e-12:
        return 0.0

    inv_w = n_bins / (hi - lo)
    c_prev = [0] * n_bins
    c_cur = [0] * n_bins
    for v in prev_vals:
        b = min(n_bins - 1, max(0, int((v - lo) * inv_w)))
        c_prev[b] += 1
    for v in cur_vals:
        b = min(n_bins - 1, max(0, int((v - lo) * inv_w)))
        c_cur[b] += 1

    n_p = float(len(prev_vals))
    n_c = float(len(cur_vals))
    js_bits = 0.0
    for cp, cc in zip(c_prev, c_cur):
        if cp == 0 and cc == 0:
            continue
        p = cp / n_p
        q = cc / n_c
        m = 0.5 * (p + q)
        if p > 0.0:
            js_bits += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            js_bits += 0.5 * q * math.log2(q / m)
    return float(js_bits)


@dataclass
class FOVPhenotypeRecord:
    x: float
    y: float
    valid_cell_fraction: float
    mean_organelle_count: float
    informativeness: float


class PhenotypeFeedbackController:
    """Streams Real-Time Analysis outputs back into Smart Imaging navigation and stopping."""

    def __init__(
        self,
        neighborhood_radius_um: float = 180.0,
        min_cells_for_stopping: int = 50,
        batch_step_cells: int = 25,
        info_gain_tol_bits: float = 1.0e-3,
        patience_batches: int = 3,
        n_hist_bins: int = 16,
        convergence_tol: Optional[float] = None,
    ):
        self.radius_um = max(1.0, float(neighborhood_radius_um))
        self.min_cells = max(10, int(min_cells_for_stopping))
        self.batch_step = max(5, int(batch_step_cells))
        self.info_gain_tol_bits = float(
            convergence_tol if convergence_tol is not None else info_gain_tol_bits
        )
        self.patience = max(1, int(patience_batches))
        self.n_hist_bins = max(4, int(n_hist_bins))

        self.fov_records: List[FOVPhenotypeRecord] = []
        self.organelle_intensities: List[float] = []
        self.analyzed_cell_count: int = 0

        self._last_checkpoint_cells: int = 0
        self._prev_sample_len: int = 0
        self._stable_batches: int = 0
        self.last_info_gain: float = float("inf")

    @property
    def last_drift(self) -> float:
        return self.last_info_gain

    def ingest_analysis_result(
        self,
        stage_x: float,
        stage_y: float,
        organelle_detection_results: Dict[int, Any],
        colocalization_results: Optional[Dict[str, Any]] = None,
    ) -> Optional[FOVPhenotypeRecord]:
        """Process `(organelle_deteciton_results, co_localization_result)` from `result_queue`."""
        if not organelle_detection_results:
            return None

        primary_chan = sorted(organelle_detection_results.keys())[0]
        blobs_per_cell, _, intensities_per_cell = organelle_detection_results[primary_chan]
        if not blobs_per_cell:
            return None

        n_cells = len(blobs_per_cell)
        valid_cells = 0
        total_organelles = 0
        fov_intensities: List[float] = []

        for cell_blobs, cell_ints in zip(blobs_per_cell, intensities_per_cell):
            cnt = len(cell_blobs)
            total_organelles += cnt
            if cnt > 0:
                valid_cells += 1
            for val in cell_ints:
                fv = float(val)
                if math.isfinite(fv):
                    fov_intensities.append(fv)

        self.organelle_intensities.extend(fov_intensities)
        self.analyzed_cell_count += n_cells

        valid_frac = valid_cells / max(1, n_cells)
        mean_count = total_organelles / max(1, n_cells)

        # Readout-intensity-agnostic local yield score in [0.55, 1.35]:
        # strictly decoupled from target fluorescence intensity magnitude
        # to preserve unbiased spatial sampling across viable cell neighborhoods.
        if valid_frac == 0.0:
            info = 0.55
        else:
            activity = min(1.0, mean_count / 15.0)
            info = 0.80 + 0.50 * (0.6 * valid_frac + 0.4 * activity)
            info = max(0.55, min(1.35, info))

        rec = FOVPhenotypeRecord(
            x=float(stage_x),
            y=float(stage_y),
            valid_cell_fraction=valid_frac,
            mean_organelle_count=mean_count,
            informativeness=info,
        )
        self.fov_records.append(rec)
        self._update_convergence_checkpoint()
        return rec

    def spatial_priority_weight(self, target_x: float, target_y: float) -> float:
        """Return local phenotypic reward multiplier w_pheno in [0.6, 1.4] at candidate stage position."""
        if not self.fov_records:
            return 1.0

        inv_2r2 = 0.5 / (self.radius_um ** 2)
        w_sum = 0.0
        k_sum = 0.0
        for rec in self.fov_records[-40:]:
            d2 = (target_x - rec.x) ** 2 + (target_y - rec.y) ** 2
            if d2 > 9.0 * (self.radius_um ** 2):
                continue
            k = math.exp(-d2 * inv_2r2)
            w_sum += k * rec.informativeness
            k_sum += k

        if k_sum < 1e-4:
            return 1.0
        # Blend smoothly with neutral prior weight 1.0
        posterior = (1.0 + w_sum) / (1.0 + k_sum)
        return max(0.6, min(1.4, posterior))

    def _update_convergence_checkpoint(self) -> None:
        if self.analyzed_cell_count < self.min_cells or len(self.organelle_intensities) < 50:
            return
        if (
            self._prev_sample_len > 0
            and (self.analyzed_cell_count - self._last_checkpoint_cells) < self.batch_step
        ):
            return

        if self._prev_sample_len > 0:
            prev_vals = self.organelle_intensities[: self._prev_sample_len]
            info_gain = batch_js_information_gain_bits(
                prev_vals, self.organelle_intensities, n_bins=self.n_hist_bins
            )
            self.last_info_gain = info_gain
            if info_gain <= self.info_gain_tol_bits:
                self._stable_batches += 1
            else:
                self._stable_batches = 0

        self._prev_sample_len = len(self.organelle_intensities)
        self._last_checkpoint_cells = self.analyzed_cell_count

    @property
    def distribution_converged(self) -> bool:
        return self._stable_batches >= self.patience
