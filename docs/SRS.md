---
schema: cochem-srs/5.0
repo: CoChem-MAGE
status: ACTIVE_SECONDARY (Phase 1 torch packaging, fail-closed Abraham, O/S/Si isotopes, and path fixes landed; CLI and UI wiring pending)
pipeline_baseline: 5.0.0
source_commit: 9566f15561ff71c2a8962e64fffb43c3d72e34f6
decision_ref: swarm-1126-8efd
---

# Software Requirements Specification: CoChem-MAGE (Pipeline 5.0.0)

## 1. Purpose, Scope & System Classification

`CoChem-MAGE` (`ProfJJK-CoChem/CoChem-MAGE`, Python distribution `cochem-mage` v0.1.0) is classified as an **`ACTIVE_SECONDARY`** (`wave2_secondary_10`) private pathway repository in the CoChem Pipeline 5.0.0 ecosystem. Its authoritative implemented scope is **Mass and Gas-Chromatography Emulation (GC-IMS-MS)**: ORCA 2-stage geometry + polarizability execution, Abraham solvation partitioning, XGBoost Kovats Retention Index (RI) and Golay/van Deemter HETP chromatography simulation, L-BFGS-B temperature-program (TPGC) ramp optimization, EI-MS RRKM fragmentation, and high-resolution mass-spectrometry (HRMS) isotope-cluster generation.

Current production modules (16 `.py` files at repository root): `cochem_mage_main.py`, `cochem_mage_executor.py`, `cochem_mage_sim.py`, `cochem_mage_opt.py`, `mage_column_registry.py`, `mage_fragmenter.py`, `mage_graph_setup.py`, `mage_isotope.py`, `cochem_mage_cache.py`, `cochem_mage_config.py`, `cochem_mage_export.py`, `cochem_mage_telemetry.py`, `cochem_mage_web.py`, `cochem_node_bridge.py`, `cochem_data_helper.py`, and `cochem_unity_installer.py`.

## 2. Pipeline 5.0.0 Architecture Alignment & Resolved Conflicts

`CoChem-MAGE` aligns with signed Portal decision `swarm-1126-8efd` and resolves the 3-way historical identity conflict (`README.md` MLFF OOD description vs `CoChem-MAGE-MethMatrixPlan.md` rotational spend-priority DAG vs actual GC-IMS-MS codebase): **GC-IMS-MS chromatography + EI-MS RRKM/isotope simulation is the normative identity of `CoChem-MAGE`.**
- **`CONTRA-01` (Compute Topology & `HC-1`):** Real ORCA polarizability/optimization runs execute via local WSL2 (`host-guard`) or Pipeline 5.0.0 compute lanes. `.github/workflows/zero_mock_ci.yml` executes zero-cron verification only.
- **Landed Phase 1 P0 Remediations (Commit `9566f155`, Opus 5.5 Verified — `111 passed, 1 skipped`):**
  1. Restored `torch` (and removed unused `jax`/`jaxlib`, moving `parsl` to optional `[hpc]`) in `pyproject.toml`, fixing unconditional `import torch` crashes in `mage_fragmenter.py` and `mage_graph_setup.py`.
  2. Eliminated silent Abraham `E/S/A/B` zero-defaulting across `cochem_mage_executor.py` and `cochem_mage_sim.py` — missing solvation descriptors now fail closed with explicit `[MISSING DATA]` errors instead of corrupting polar DB-Wax partitioning.
  3. Wired IUPAC `O`, `S`, and `Si` isotopic abundances into `mage_isotope.py`.
  4. Removed banned `dask` imports and hardcoded Windows developer paths (`cochem_data_helper.py`, `cochem_mage_config.py`, `cochem_mage_sim.py`, `cochem_mage_export.py`).
- **`CONTRA-06` (Unified Contracts):** Retention indices, HETP curves, and HRMS clusters target `cochem-job-handoff/1` and `cochem-quantities/1` (`OWN-117`) DRAFT schemas in `CoChem-BASE`.

## 3. Authoritative Scientific Engines, Methods & Method Matrix Constraints

- **ORCA Quantum Property Executor (`cochem_mage_executor.py`):** Runs authentic 2-stage ORCA optimization + polarizability calculations and computes exact McGowan characteristic volume `V`, refusing to fabricate Abraham `E/S/A/B` parameters without COSMO-RS or experimental database input.
- **Chromatography & Ramp Optimizer (`cochem_mage_sim.py`, `cochem_mage_opt.py`, `mage_column_registry.py`):** Implements XGBoost RI prediction (`cochem_mage_data/mage_ri_dataset.json`), isothermal and temperature-programmed Kovats formulas, fail-closed Golay/van Deemter HETP, and SciPy L-BFGS-B ramp optimization.
- **EI-MS RRKM & HRMS Isotopes (`mage_fragmenter.py`, `mage_isotope.py`):** Implements Beyer-Swinehart RRKM fragmentation and multinomial HRMS isotope-cluster calculations covering `C`, `H`, `N`, `O`, `S`, `Si`, `Cl`, and `Br`.
- **Method Matrix Constraints:** `cochem_mage_executor.py` (lines 200, 228) currently emits `! TightOpt` shorthand and is tracked in Section 6 for conversion to explicit 5-threshold `%geom` controls per Method Matrix §4.4.

## 4. Cross-Repo Interfaces, Contracts & Canonical Schemas

- **Current Cross-Repo Integration:** Production modules do not yet import `cochem_base` or declare a `cochem.modules` entry point or `[project.scripts]` CLI in `pyproject.toml`. `cochem_node_bridge.py` (optional `parsl` bridge) remains unwired while `CoChem-NODE` is `QUARANTINED_NODE`.
- **Canonical Pipeline 5.0.0 Schemas:** HDF5/Parquet/Plotly exports (`cochem_mage_export.py`) target `cochem-quantities/1` (`QUANTITIES.json`, `OWN-117`) and `cochem-job-handoff/1` DRAFT schemas hosted in `CoChem-BASE`.

## 5. Verification, Zero-Mock CI Gates & Acceptance Criteria

- **Zero-Mock CI Gate:** `tests/test_zero_mock_and_no_sim_gate.py` enforces AST scanning across `.py` and `.ipynb` files (`.anti_spoof_amnesty.json` strictly `[]`), passing `zero_mock_gate` on PR #1 via `.github/workflows/zero_mock_ci.yml` (`main` branch-protected requiring `zero_mock_gate`).
- **Domain, Fuzz, Stress & Native ORCA Tests (`111 passed, 1 opt-in skip`):** `tests/test_mage.py`, `tests/test_adversarial_m7_fuzz.py`, `tests/test_challenger_m7_empirical.py`, `tests/test_stress_m7_deep.py`, and `tests/test_physics_engine_native.py` (only secondary repo with an opt-in native ORCA execution test).

## 6. Verified Implementation Gaps, Known Holds & Non-Goals

Following Phase 1 P0 fixes (`9566f155`), the following verified gaps remain open:
1. **Method Matrix `! TightOpt` Drift (`P2`):** `cochem_mage_executor.py` (lines 200, 228) emits `! TightOpt` shorthand instead of explicit 5-criterion `%geom` convergence thresholds.
2. **RRKM & CCS Modeling Approximations (`P1`):** `mage_fragmenter.py` approximates all `3N-6` vibrational modes as uniform `1000 cm^-1` and scales 1 deterministic trajectory instead of sampling `num_trajectories`; `cochem_mage_cache.py` uses an RDKit Labute ASA/4 projection proxy for CCS (not 3D trajectory/MOBCAL) and is unwired from `cochem_mage_main.py`; `cochem_mage_opt.py` uses a linear isothermal retention-time proxy.
3. **CLI, Web UI & Orphan Modules (`P1`):** `pyproject.toml` lacks `[project.scripts]` (`cochem-mage` CLI missing) and `README.md` still describes an unrelated MLFF OOD tool; `cochem_mage_web.py` runs `execute_genuine_physics` only without rendering `MAGEOrchestrator` chromatography/RRKM results; `cochem_mage_telemetry.py`, `cochem_node_bridge.py`, and `cochem_unity_installer.py` are unwired orphans.
4. **Non-Goals:** `CoChem-MAGE` is NOT an MLFF potential trainer (superseded by `CoChem-TOPOS` / Pipeline 5.0.0 ML accelerator) and MUST NEVER silently default missing Abraham solvation descriptors to `0.0`.

## 7. Legacy Specification Disposition (Non-Normative Archive)

Prior to `swarm-1126-8efd`, `CoChem-MAGE` had zero formal SRS and zero `docs/USER_GUIDE.md`.
- `Physics_Autopsy_Report.md` and `remedy.md` are retained as historical incident/remediation records (noting that `remedy.md`'s JAX migration proposal was superseded by retaining `torch` in `pyproject.toml` at commit `9566f155`).
- `README.md` MLFF OOD claims and external `CoChem-MAGE-MethMatrixPlan.md` rotational spend-priority DAG text are non-normative and superseded by this `docs/SRS.md`.
