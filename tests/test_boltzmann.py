import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.boltzmann import (
    solve_boltzmann_from_sigma_grid,
    solve_boltzmann_relic,
    thermal_average_sigma_v,
)
from simp.parameters import ModelParams
from simp.tree_level import sigma_ann_v_tree
from simp.universal import sigma_canonical_geV2


def test_constant_thermal_average_returns_constant_rate():
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.3,
        lambda_3=0.0,
        mu=2000.0,
    )
    expected = sigma_ann_v_tree(params)

    assert math.isclose(
        thermal_average_sigma_v(params, x=20.0, mode="tree", y_max=8.0),
        expected,
        rel_tol=1.0e-10,
    )
    assert math.isclose(
        thermal_average_sigma_v(params, x=100.0, mode="tree", y_max=8.0),
        expected,
        rel_tol=1.0e-10,
    )


def test_relic_abundance_scales_inverse_with_cross_section():
    base_params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.20,
        lambda_3=0.0,
        mu=1000.0,
    )
    scaled_params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=base_params.lambda_m * math.sqrt(10.0),
        lambda_3=0.0,
        mu=1000.0,
    )

    result_base = solve_boltzmann_relic(base_params, mode="tree", x_final=1e4)
    result_scaled = solve_boltzmann_relic(scaled_params, mode="tree", x_final=1e4)

    ratio = result_base["omega_h2"] / result_scaled["omega_h2"]
    assert math.isclose(ratio, 10.0, rel_tol=0.5)


def test_canonical_cross_section_produces_order_one_relic_density():
    GEV2_TO_CM3_S = 0.389379e-27 * 2.99792458e10
    target_cv = 2.5e-26

    params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.15,
        lambda_3=0.0,
        mu=1000.0,
    )
    sigma_geV2 = sigma_ann_v_tree(params)
    sigma_cm3_s = sigma_geV2 * GEV2_TO_CM3_S

    assert 1.0e-26 < sigma_cm3_s < 5.0e-26
    result = solve_boltzmann_relic(params, mode="tree", x_final=1e5)
    assert 0.02 < result["omega_h2"] < 0.5


def test_zero_u_override_makes_full_mode_match_standard_for_free_tree_rate():
    params = ModelParams(
        M=1500.0,
        mphi=15.0,
        kappa=1500.0 / 4.0,
        lambda_h=0.8,
        lambda_m=0.4,
        lambda_3=0.0,
        mu=1500.0,
    )
    sigma_input = sigma_canonical_geV2()

    standard = solve_boltzmann_relic(
        params,
        mode="standard",
        x_final=300.0,
        n_x_average=40,
        sigma_v_tree_input=sigma_input,
    )
    full = solve_boltzmann_relic(
        params,
        mode="full",
        x_final=300.0,
        n_x_average=40,
        sigma_v_tree_input=sigma_input,
        u_override=0.0 + 0.0j,
    )

    assert math.isclose(full["omega_h2"], standard["omega_h2"], rel_tol=2.0e-4)


def test_table_gstar_mode_matches_constant_mode_for_constant_table(tmp_path: Path):
    params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.20,
        lambda_3=0.0,
        mu=1000.0,
    )
    gstar = 90.0
    gstar_s = 90.0
    sqrt_gstar_value = gstar_s / math.sqrt(gstar)
    temperatures = np.array([1.0e-3, 1.0e-1, 1.0, 10.0, 1.0e3], dtype=float)
    table_path = tmp_path / "constant_sqrt_gstar.dat"
    np.savetxt(
        table_path,
        np.column_stack([temperatures, np.full_like(temperatures, sqrt_gstar_value)]),
    )

    constant = solve_boltzmann_relic(
        params,
        mode="tree",
        x_final=1.0e4,
        n_x_average=60,
        gstar=gstar,
        gstar_s=gstar_s,
    )
    from_table = solve_boltzmann_relic(
        params,
        mode="tree",
        x_final=1.0e4,
        n_x_average=60,
        gstar=gstar,
        gstar_s=gstar_s,
        gstar_mode="table",
        sqrt_gstar_table=table_path,
    )

    assert math.isclose(from_table["omega_h2"], constant["omega_h2"], rel_tol=1.0e-6)


def test_table_heff_mode_matches_constant_mode_for_constant_table(tmp_path: Path):
    params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.20,
        lambda_3=0.0,
        mu=1000.0,
    )
    x_grid = np.logspace(0.0, 4.0, 40)
    sigma_grid = np.full_like(x_grid, sigma_ann_v_tree(params), dtype=float)
    gstar = 90.0
    gstar_s = 90.0
    sqrt_gstar_value = gstar_s / math.sqrt(gstar)
    temperatures = np.array([1.0e-3, 1.0e-1, 1.0, 10.0, 1.0e3], dtype=float)
    table_path = tmp_path / "constant_sqrt_gstar_heff.dat"
    np.savetxt(
        table_path,
        np.column_stack(
            [
                temperatures,
                np.full_like(temperatures, sqrt_gstar_value),
                np.full_like(temperatures, gstar_s),
            ]
        ),
    )

    constant = solve_boltzmann_from_sigma_grid(
        params,
        x_grid,
        sigma_grid,
        gstar=gstar,
        gstar_s=gstar_s,
    )
    from_table = solve_boltzmann_from_sigma_grid(
        params,
        x_grid,
        sigma_grid,
        gstar=gstar,
        gstar_s=gstar_s,
        gstar_mode="table",
        sqrt_gstar_table=table_path,
        use_table_heff_for_yeq=True,
    )

    assert math.isclose(from_table["omega_h2"], constant["omega_h2"], rel_tol=1.0e-6)
