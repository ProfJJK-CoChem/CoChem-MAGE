import logging
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Union

logger = logging.getLogger("cochem-mage-executor")

# Abraham & McGowan (1987) atomic characteristic volumes (cm^3 / mol)
# Reference: M. H. Abraham & J. C. McGowan, Chromatographia 23, 243-246 (1987)
MCGOWAN_ATOMIC_VOLUMES: Dict[int, float] = {
    1: 8.71,    # H
    5: 18.32,   # B
    6: 16.35,   # C
    7: 14.39,   # N
    8: 12.43,   # O
    9: 10.48,   # F
    14: 26.83,  # Si
    15: 24.87,  # P
    16: 22.91,  # S
    17: 20.95,  # Cl
    35: 26.21,  # Br
    53: 34.53,  # I
}
MCGOWAN_BOND_DECREMENT = 6.56


def compute_mcgowan_volume(smiles_or_mol: Union[str, object]) -> float:
    """
    Compute exact McGowan characteristic volume V_x ((cm^3/mol) / 100) from molecular graph.
    Fails closed on invalid SMILES or unsupported atomic numbers.
    """
    from rdkit import Chem

    if isinstance(smiles_or_mol, str):
        if not smiles_or_mol.strip():
            raise ValueError("[MISSING DATA] Empty SMILES string supplied to compute_mcgowan_volume.")
        mol = Chem.MolFromSmiles(smiles_or_mol)
        if mol is None:
            raise ValueError(f"[MISSING DATA] Invalid SMILES string: {smiles_or_mol!r}")
    elif isinstance(smiles_or_mol, Chem.Mol):
        mol = smiles_or_mol
    else:
        raise ValueError(f"[MISSING DATA] Expected SMILES string or RDKit Mol, got {type(smiles_or_mol).__name__}")

    mol_h = Chem.AddHs(mol)
    total_atomic_vol = 0.0
    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        if z not in MCGOWAN_ATOMIC_VOLUMES:
            raise ValueError(
                f"[MISSING DATA] Unsupported element Z={z} ({atom.GetSymbol()}) for McGowan characteristic volume."
            )
        total_atomic_vol += MCGOWAN_ATOMIC_VOLUMES[z]

    n_bonds = mol_h.GetNumBonds()
    v_x = (total_atomic_vol - MCGOWAN_BOND_DECREMENT * n_bonds) / 100.0
    if not math.isfinite(v_x) or v_x <= 0.0:
        raise ValueError(f"[PHYSICS WALL] Computed non-positive McGowan volume V_x={v_x}")
    return round(float(v_x), 6)


def parse_orca_properties(out_file: Path) -> Dict[str, float]:
    """
    Strictly parse verified quantum observables from an ORCA output log.
    Fails closed with RuntimeError if energy, dipole magnitude (Debye), or
    isotropic polarizability is absent or unparseable (zero silent 0.0 defaults).
    """
    if not out_file.exists():
        raise FileNotFoundError(f"[MISSING DATA] ORCA output file not found: {out_file}")

    text = out_file.read_text(encoding="utf-8", errors="replace")
    energy: Optional[float] = None
    dipole_debye: Optional[float] = None
    polar_bohr3: Optional[float] = None

    for line in text.splitlines():
        if "FINAL SINGLE POINT ENERGY" in line:
            match = re.search(r"FINAL SINGLE POINT ENERGY\s+(-?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)", line)
            if match:
                energy = float(match.group(1).replace("D", "E").replace("d", "e"))
        elif "Magnitude (Debye)" in line:
            match = re.search(r"Magnitude \(Debye\)\s*:\s*(-?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)", line)
            if match:
                dipole_debye = float(match.group(1).replace("D", "E").replace("d", "e"))
        elif "Isotropic polarizability" in line:
            match = re.search(r"Isotropic polarizability\s*:\s*(-?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)", line)
            if match:
                polar_bohr3 = float(match.group(1).replace("D", "E").replace("d", "e"))

    missing = []
    if energy is None or not math.isfinite(energy):
        missing.append("FINAL SINGLE POINT ENERGY")
    if dipole_debye is None or not math.isfinite(dipole_debye):
        missing.append("Magnitude (Debye)")
    if polar_bohr3 is None or not math.isfinite(polar_bohr3):
        missing.append("Isotropic polarizability")

    if missing:
        raise RuntimeError(
            f"[MISSING DATA] Incomplete ORCA property output in {out_file}: missing {', '.join(missing)}"
        )

    return {
        "electronic_energy_eh": float(energy),
        "dipole_debye": float(dipole_debye),
        "isotropic_polarizability_bohr3": float(polar_bohr3),
    }


def _validate_abraham_reference(abraham_reference: Dict[str, float]) -> Dict[str, float]:
    """Validate an externally verified (COSMO-RS / experimental) Abraham parameter set."""
    required = ("E", "S", "A", "B", "V")
    missing = [key for key in required if key not in abraham_reference]
    if missing:
        raise ValueError(
            f"[MISSING DATA] Abraham reference missing required descriptors: {', '.join(missing)}."
        )
    validated: Dict[str, float] = {}
    for key in required:
        val = float(abraham_reference[key])
        if not math.isfinite(val):
            raise ValueError(f"[PHYSICS WALL] Non-finite Abraham descriptor '{key}': {val}")
        validated[key] = val
    return validated


def execute_genuine_physics(
    smiles: str,
    output_dir: Path,
    *,
    orca_binary: Optional[str] = None,
    method: str = "r2SCAN-3c",
    nprocs: int = 1,
    abraham_reference: Optional[Dict[str, float]] = None,
) -> bool:
    """
    Execute genuine quantum chemistry engines (RDKit ETKDGv3 + ORCA) with zero fabricated observables.
    - Parses authentic ORCA electronic energy, dipole magnitude (Debye), and isotropic polarizability.
    - Computes exact analytical McGowan characteristic volume V_x from molecular topology.
    - NEVER fabricates Abraham E/S/A/B descriptors via arbitrary dipole/polarizability multipliers;
      writes Abraham E/S/A/B only when verified COSMO-RS/experimental parameters are explicitly supplied.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("[MISSING DATA] Non-empty SMILES string is required for execute_genuine_physics.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate authentic 3D geometry from SMILES using RDKit ETKDGv3 + MMFF94/UFF
    xyz_path = output_dir / "seed.xyz"
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles!r}")
        mcgowan_v = compute_mcgowan_volume(mol)
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mol_h, params) == -1:
            if AllChem.EmbedMolecule(mol_h, randomSeed=42) == -1:
                raise RuntimeError(f"RDKit 3D conformer embedding failed for {smiles!r}")
        if AllChem.MMFFGetMoleculeProperties(mol_h) is not None:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
        Chem.rdmolfiles.MolToXYZFile(mol_h, str(xyz_path))
    except ValueError:
        raise
    except Exception as exc:
        logger.error("[MISSING DATA] Failed to generate 3D structure for SMILES %s: %s", smiles, exc)
        raise RuntimeError(f"[MISSING DATA] RDKit structure generation failed: {exc}") from exc

    # 2. Require authentic ORCA binary (fail closed when missing)
    resolved_orca = orca_binary or shutil.which("orca")
    if not resolved_orca or not Path(resolved_orca).exists():
        raise RuntimeError("[MISSING DATA] ORCA engine not found in PATH.")

    nprocs_int = max(1, int(nprocs))

    # 3. Optional CREST conformer search if binary is present
    crest_path = shutil.which("crest")
    if crest_path:
        try:
            subprocess.run(
                [crest_path, xyz_path.name, "--nci", "--gfn2", "--nocross", "--noreftopo"],
                cwd=str(output_dir),
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception as exc:
            logger.warning("CREST conformer step exited non-zero: %s", exc)

    # 4. Stage 1 ORCA geometry optimization (DEFGRID1)
    opt_inp = output_dir / "opt.inp"
    opt_inp.write_text(
        f"! {method} TightOpt TightSCF DEFGRID1 CPCM\n"
        f'%base "optimized_state"\n'
        f"%pal nprocs {nprocs_int} end\n"
        f"%maxcore 2000\n"
        f"* xyzfile 0 1 {xyz_path.name}\n",
        encoding="utf-8",
    )

    try:
        with open(output_dir / "opt.out", "w", encoding="utf-8") as out_f:
            subprocess.run(
                [str(resolved_orca), opt_inp.name],
                cwd=str(output_dir),
                check=True,
                stdout=out_f,
                stderr=subprocess.STDOUT,
            )
    except subprocess.CalledProcessError as exc:
        logger.error("[PHYSICS WALL] ORCA Stage 1 optimization failed (rc=%s)", exc.returncode)
        raise RuntimeError(f"[PHYSICS WALL] ORCA Stage 1 optimization failed (rc={exc.returncode})") from exc

    stage1_xyz = output_dir / "optimized_state.xyz"
    if not stage1_xyz.exists():
        raise RuntimeError("[PHYSICS WALL] ORCA Stage 1 optimization did not produce optimized_state.xyz")

    # 5. Stage 2 ORCA tight optimization + electric property calculation (DEFGRID3 + Polar)
    opt_final_inp = output_dir / "opt_final.inp"
    opt_final_inp.write_text(
        f"! {method} TightOpt TightSCF DEFGRID3 CPCM\n"
        f'%base "optimized_state_final"\n'
        f"%pal nprocs {nprocs_int} end\n"
        f"%maxcore 2000\n"
        f"%elprop\n"
        f"  Polar 1\n"
        f"end\n"
        f"* xyzfile 0 1 {stage1_xyz.name}\n",
        encoding="utf-8",
    )

    try:
        with open(output_dir / "opt_final.out", "w", encoding="utf-8") as out_f:
            subprocess.run(
                [str(resolved_orca), opt_final_inp.name],
                cwd=str(output_dir),
                check=True,
                stdout=out_f,
                stderr=subprocess.STDOUT,
            )
    except subprocess.CalledProcessError as exc:
        logger.error("[PHYSICS WALL] ORCA Stage 2 tight optimization failed (rc=%s)", exc.returncode)
        raise RuntimeError(f"[PHYSICS WALL] ORCA Stage 2 tight optimization failed (rc={exc.returncode})") from exc

    # 6. Strictly parse genuine ORCA quantum observables (fail closed if missing)
    props = parse_orca_properties(output_dir / "opt_final.out")

    validated_abraham: Optional[Dict[str, float]] = None
    if abraham_reference is not None:
        validated_abraham = _validate_abraham_reference(abraham_reference)

    # 7. Serialize verified quantum observables to HDF5 without fabricating E/S/A/B
    import h5py

    h5_path = output_dir / "landscape.h5"
    with h5py.File(h5_path, "a", libver="latest") as f:
        f.swmr_mode = True
        grp = f.require_group(smiles)
        grp.attrs["method"] = method
        grp.attrs["electronic_energy_eh"] = props["electronic_energy_eh"]
        grp.attrs["dipole_debye"] = props["dipole_debye"]
        grp.attrs["isotropic_polarizability_bohr3"] = props["isotropic_polarizability_bohr3"]
        grp.attrs["mcgowan_volume_v"] = mcgowan_v
        grp.attrs["V"] = mcgowan_v
        if validated_abraham is not None:
            for key, val in validated_abraham.items():
                grp.attrs[key] = val
            grp.attrs["abraham_source"] = "verified_reference"
        else:
            grp.attrs["abraham_source"] = "UNAVAILABLE_REQUIRES_COSMO_RS_OR_EXPERIMENTAL_DB"

    return True
