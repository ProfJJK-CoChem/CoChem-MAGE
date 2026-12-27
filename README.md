# CoChem-MAGE: Mass and Gas-Chromatography Emulator

**Author/PI:** Dr. Joshua John Klaassen (Cumberland University)  
**ORCiD:** [https://orcid.org/0009-0007-1506-4401](https://orcid.org/0009-0007-1506-4401)  
**GitHub Organization:** [https://github.com/ProfJJK-CoChem](https://github.com/ProfJJK-CoChem)  
**Core Platform:** [CoChem-BASE](https://github.com/ProfJJK-CoChem/CoChem-BASE)

---

## 1. Module Overview

`CoChem-MAGE` (**M**ass **a**nd **G**as-chromatography **E**mulator) is the analytical GC-MS retention-index (RI) prediction, chromatographic column simulation, and high-resolution mass spectrometry (HRMS) isotope-cluster & fragmentation engine for the **CoChem Pipeline 6.0.0** ecosystem.

### Core Modules

| Module | Role |
| --- | --- |
| `mage_isotope.py` | Exact monoisotopic & natural-abundance HRMS isotope-cluster generator (including Cl/Br halogen and deuterated isotopologue patterns) |
| `mage_fragmenter.py` | Molecular graph cleavage and EI/MS fragmentation pathway analysis (`MageFragmenter`) |
| `mage_column_registry.py` | Capillary GC stationary-phase column registry and temperature-program definitions |
| `mage_ri_xgboost.model` / `mage_ri_xgboost.json` | Trained XGBoost Kovats / Lee retention-index predictor for GC-MS elution ordering |
| `cochem_mage_sim.py` | Chromatographic elution & peak-shape simulator (`MageChromatographySim`) |
| `cochem_mage_opt.py` | Temperature-ramp & separation optimization engine (`MageOptimizationEngine`) |
| `cochem_mage_main.py` | Central orchestrator (`MAGEOrchestrator`) and HDF5 `cochem_state.h5` export |
| `cochem_mage_export.py` | Standardized JSON/CSV/HDF5 analytical report exporter (`MageExporter`) |
| `cochem_node_bridge.py` | Bridge for CoChem workflow orchestration |

---

## 2. Installation

```bash
pip install -e .
```

Optional extras defined in `pyproject.toml`:

```bash
pip install -e ".[test]"   # pytest zero-mock test suite
pip install -e ".[web]"    # FastAPI / Uvicorn / Streamlit interface
pip install -e ".[hpc]"    # Parsl workflow integration
```

---

## 3. Python API Usage

```python
from cochem_mage_main import MAGEOrchestrator

orchestrator = MAGEOrchestrator(config_file="cochem_mage_config.json")
orchestrator.initialize()
```

Run the zero-mock test suite locally:

```bash
python -B -m pytest -q
```

---

## 4. Citation Policy

If `CoChem-MAGE` is used in published work, please cite the CoChem ecosystem:
- *Klaassen, J. J. et al. "CoChem: An Open Computational & Analytical Chemistry Workflow Ecosystem." Cumberland University (2026–2027).*

---

## 5. License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms.
