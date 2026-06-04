"""Helpers for tabulated ``sqrt(gstar)(T)`` inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class GStarTableSummary:
    """Lightweight metadata summary for a tabulated thermodynamics input."""

    path: Path
    n_rows: int
    n_columns: int
    header_lines: tuple[str, ...]
    column_labels: tuple[str, ...]
    temperature_min: float
    temperature_max: float
    column_mins: tuple[float, ...]
    column_maxs: tuple[float, ...]


class SqrtGStarTable:
    """Interpolated ``sqrt(gstar)(T)`` table with optional ``heff(T)``."""

    def __init__(
        self,
        path: Path,
        temperature: np.ndarray,
        sqrt_gstar: np.ndarray,
        heff: np.ndarray | None = None,
    ) -> None:
        self.path = path
        self.temperature = temperature
        self.sqrt_gstar = sqrt_gstar
        self.heff = heff
        self._temperature_min = float(temperature[0])
        self._temperature_max = float(temperature[-1])
        self._sqrt_interp = PchipInterpolator(
            np.log(temperature),
            np.log(sqrt_gstar),
            extrapolate=False,
        )
        self._heff_interp = (
            PchipInterpolator(np.log(temperature), np.log(heff), extrapolate=False)
            if heff is not None
            else None
        )

    def _evaluate_positive(
        self,
        interp: PchipInterpolator,
        temperature: float | np.ndarray,
    ) -> float | np.ndarray:
        array = np.asarray(temperature, dtype=float)
        if np.any(array <= 0.0):
            raise ValueError("temperature must be positive")
        clipped = np.clip(array, self._temperature_min, self._temperature_max)
        values = np.exp(interp(np.log(clipped)))
        if array.ndim == 0:
            return float(values)
        return np.asarray(values, dtype=float)

    def sqrt_gstar_at(self, temperature: float | np.ndarray) -> float | np.ndarray:
        """Return ``sqrt(gstar)(T)`` with edge clamping outside the table."""
        return self._evaluate_positive(self._sqrt_interp, temperature)

    def heff_at(self, temperature: float | np.ndarray) -> float | np.ndarray:
        """Return ``heff(T)`` when the input table provides it."""
        if self._heff_interp is None:
            raise ValueError(f"table {self.path} does not provide a heff column")
        return self._evaluate_positive(self._heff_interp, temperature)


def _read_header_lines(path: Path) -> tuple[str, ...]:
    lines: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped.startswith("#"):
                break
            lines.append(stripped)
    return tuple(lines)


def _infer_column_labels(header_lines: tuple[str, ...], n_columns: int) -> tuple[str, ...]:
    default = tuple(f"column_{idx}" for idx in range(1, n_columns + 1))
    if not header_lines:
        return default
    last = header_lines[-1].lstrip("#").strip()
    tokens = [token for token in last.replace(",", " ").split() if token]
    if len(tokens) < n_columns:
        return default
    return tuple(tokens[:n_columns])


def inspect_sqrt_gstar_table(path: str | Path) -> GStarTableSummary:
    """Inspect a thermodynamics table and summarize its basic metadata."""
    table_path = Path(path)
    header_lines = _read_header_lines(table_path)
    raw = np.loadtxt(table_path, comments="#", ndmin=2)
    if raw.size == 0:
        raise ValueError(f"{table_path} does not contain any numeric rows")
    n_rows, n_columns = raw.shape
    temperature = np.asarray(raw[:, 0], dtype=float)
    return GStarTableSummary(
        path=table_path,
        n_rows=int(n_rows),
        n_columns=int(n_columns),
        header_lines=header_lines,
        column_labels=_infer_column_labels(header_lines, int(n_columns)),
        temperature_min=float(np.min(temperature)),
        temperature_max=float(np.max(temperature)),
        column_mins=tuple(float(np.min(raw[:, idx])) for idx in range(n_columns)),
        column_maxs=tuple(float(np.max(raw[:, idx])) for idx in range(n_columns)),
    )


def load_sqrt_gstar_table(path: str | Path) -> SqrtGStarTable:
    """Load a table with columns ``T`` and ``sqrt(gstar)``, plus optional ``heff``."""
    table_path = Path(path)
    raw = np.loadtxt(table_path, comments="#", ndmin=2)
    if raw.shape[1] < 2:
        raise ValueError(
            f"{table_path} must have at least two columns: T[GeV] and sqrt(gstar)"
        )

    temperature = np.asarray(raw[:, 0], dtype=float)
    sqrt_gstar = np.asarray(raw[:, 1], dtype=float)
    heff = np.asarray(raw[:, 2], dtype=float) if raw.shape[1] >= 3 else None

    mask = np.isfinite(temperature) & np.isfinite(sqrt_gstar)
    mask &= (temperature > 0.0) & (sqrt_gstar > 0.0)
    if heff is not None:
        mask &= np.isfinite(heff) & (heff > 0.0)

    temperature = temperature[mask]
    sqrt_gstar = sqrt_gstar[mask]
    if heff is not None:
        heff = heff[mask]

    if temperature.size < 2:
        raise ValueError(f"{table_path} does not contain enough positive table rows")

    order = np.argsort(temperature)
    temperature = temperature[order]
    sqrt_gstar = sqrt_gstar[order]
    if heff is not None:
        heff = heff[order]

    unique_temperature, unique_idx = np.unique(temperature, return_index=True)
    temperature = unique_temperature
    sqrt_gstar = sqrt_gstar[unique_idx]
    if heff is not None:
        heff = heff[unique_idx]

    if temperature.size < 2:
        raise ValueError(f"{table_path} must contain at least two unique temperatures")

    return SqrtGStarTable(
        path=table_path,
        temperature=temperature,
        sqrt_gstar=sqrt_gstar,
        heff=heff,
    )
