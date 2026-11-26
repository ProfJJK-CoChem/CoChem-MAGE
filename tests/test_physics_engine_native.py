import math
import os
from pathlib import Path

import h5py
import pytest

from cochem_mage_executor import (
    compute_mcgowan_volume,
    execute_genuine_physics,
    parse_orca_properties,
)


def test_mcgowan_characteristic_volume_authentic() -> None:
    """Verify exact Abraham & McGowan (1987) characteristic volumes V_x."""
    # Ethanol C2H6O: 2*16.35 + 6*8.71 + 12.43 - 8*6.56 = 44.91 -> 0.4491
    v_ethanol = compute_mcgowan_volume("CCO")
    assert math.isclose(v_ethanol, 0.4491, abs_tol=1e-4)

    # Benzene C6H6: 6*16.35 + 6*8.71 - 12*6.56 = 71.64 -> 0.7164
    v_benzene = compute_mcgowan_volume("c1ccccc1")
    assert math.isclose(v_benzene, 0.7164, abs_tol=1e-4)

    with pytest.raises(ValueError, match="Invalid SMILES"):
        compute_mcgowan_volume("NOT_A_VALID_SMILES")


def test_execute_genuine_physics_fail_closed_boundaries(tmp_path: Path) -> None:
    """Executor must fail closed on invalid SMILES or missing ORCA binary (zero fabricated outputs)."""
    with pytest.raises(ValueError, match="Non-empty SMILES"):
        execute_genuine_physics("", tmp_path / "empty")

    with pytest.raises(ValueError, match="Invalid SMILES"):
        execute_genuine_physics("NOT_A_SMILES", tmp_path / "bad_smi")

    missing_orca = str(tmp_path / "nonexistent_orca_binary")
    with pytest.raises(RuntimeError, match="ORCA engine not found"):
        execute_genuine_physics("CCO", tmp_path / "no_orca", orca_binary=missing_orca)


def test_parse_orca_properties_strict_and_fail_closed(tmp_path: Path) -> None:
    """ORCA property parser must extract genuine values and fail closed if any observable is missing."""
    incomplete_log = tmp_path / "incomplete.out"
    incomplete_log.write_text("FINAL SINGLE POINT ENERGY      -154.912345678\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Incomplete ORCA property output"):
        parse_orca_properties(incomplete_log)

    complete_log = tmp_path / "complete.out"
    complete_log.write_text(
        "FINAL SINGLE POINT ENERGY      -154.912345678901\n"
        "Magnitude (Debye)      :       1.69420\n"
        "Isotropic polarizability :      32.45180\n",
        encoding="utf-8",
    )
    parsed = parse_orca_properties(complete_log)
    assert math.isclose(parsed["electronic_energy_eh"], -154.912345678901, rel_tol=1e-12)
    assert math.isclose(parsed["dipole_debye"], 1.69420, abs_tol=1e-5)
    assert math.isclose(parsed["isotropic_polarizability_bohr3"], 32.45180, abs_tol=1e-5)


@pytest.mark.skipif(
    not os.environ.get("COCHEM_RUN_LIVE_ORCA"),
    reason="Live ORCA quantum execution requires COCHEM_RUN_LIVE_ORCA=1 (dispatched via host-guard)",
)
def test_genuine_physics_execution_live_orca(tmp_path: Path) -> None:
    """
    Zero-Mock PyTest demanding genuine live ORCA quantum execution when COCHEM_RUN_LIVE_ORCA=1.
    Asserts authentic ORCA observables are stored and Abraham E/S/A/B are NOT fabricated.
    """
    output_dir = tmp_path / "artifacts"
    smiles = "O"  # Water for fast r2SCAN-3c verification

    success = execute_genuine_physics(smiles, output_dir, method="r2SCAN-3c", nprocs=1)
    assert success is True

    h5_path = output_dir / "landscape.h5"
    assert h5_path.exists()
    assert (output_dir / "opt_final.out").exists()

    with h5py.File(h5_path, "r") as f:
        assert smiles in f
        grp = f[smiles]
        assert grp.attrs["electronic_energy_eh"] < -70.0
        assert grp.attrs["dipole_debye"] > 0.0
        assert grp.attrs["isotropic_polarizability_bohr3"] > 0.0
        assert grp.attrs["mcgowan_volume_v"] > 0.0
        assert grp.attrs["abraham_source"] == "UNAVAILABLE_REQUIRES_COSMO_RS_OR_EXPERIMENTAL_DB"
        for fabricated_key in ("E", "S", "A", "B"):
            assert fabricated_key not in grp.attrs
