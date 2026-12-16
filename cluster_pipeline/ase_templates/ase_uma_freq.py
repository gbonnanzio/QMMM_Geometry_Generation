#!/projects/p30041/gbf4422/envs/uma-env/bin/python3
"""
Partial-Hessian vibrational (frequency) calculation with ASE + UMA (FAIRChem).

Runs a finite-difference normal-mode analysis on a geometry that was optimized
with a set of atoms held fixed (see UMA_Opt_GPU.py). Only the atoms that were
allowed to relax are displaced — the frozen environment atoms are NOT at a
stationary point, so including them in the Hessian would give spurious modes.
Frozen-atom indices are 0-based (same convention as ORCA/ASE).
"""

from ase.io import read
from ase.vibrations import Vibrations

from fairchem.core import pretrained_mlip, FAIRChemCalculator

# ── calculation definition (0-based atom indices) ───────────────────────
FROZEN_ATOMS = [2,22,38,59,80,154 ,179 ,200 ,362 ,375 ,479 ,492 ,513 ,552 ,564 ,587 ,603 ,737 ,752 ,793 ,853 ,953 ,960 ,982 ,1000,1073,1090,1145,1152,1173,1225,1245,1264,1286,1335]

CHARGE, MULT = -3, 1
INPUT_STRUCTURE = "opt.final.xyz"        # optimized geometry to analyze
MODEL = "uma-s-1p1"
DEVICE = "cuda"                          # GPU node (H100); use "cpu" on a CPU node

# Which atoms to displace for the partial Hessian. None => every atom that was
# NOT frozen during the optimization. Set to an explicit list (e.g. just the
# substrate/cofactor) to make the calculation far cheaper.
VIB_ATOMS = None

VIB_NAME = "vib"                         # cache dir for the displacement results
DELTA = 0.02                             # Angstrom, finite-difference step
NFREE = 2                                # 2 = central difference (recommended)


def main():
    atoms = read(INPUT_STRUCTURE)
    # UMA omol is molecular (no PBC); force a non-periodic, cell-free system
    atoms.set_pbc(False)
    atoms.set_cell([0.0, 0.0, 0.0])
    atoms.info["charge"] = CHARGE
    atoms.info["spin"] = MULT

    if DEVICE == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE='cuda' but torch.cuda.is_available() is False — "
                "no GPU visible to this process (check the SLURM gres request)."
            )
        print(f"Running UMA on GPU: {torch.cuda.get_device_name(0)}", flush=True)
    elif DEVICE == "cpu":
        # Pin torch to the cores SLURM allocated so it doesn't oversubscribe the node.
        import os
        import torch
        n_threads = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count()))
        torch.set_num_threads(n_threads)
        print(f"Running UMA on CPU with {n_threads} torch threads", flush=True)

    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

    # Partial Hessian: displace only the atoms that were relaxed, not the frozen
    # environment (which is not at a stationary point).
    if VIB_ATOMS is None:
        frozen = set(FROZEN_ATOMS)
        vib_indices = [i for i in range(len(atoms)) if i not in frozen]
    else:
        vib_indices = list(VIB_ATOMS)

    n_disp = 3 * len(vib_indices) * NFREE
    print(f"Vibrational analysis on {len(vib_indices)} atoms "
          f"({len(atoms)} total, {len(FROZEN_ATOMS)} frozen) — "
          f"{n_disp} force evaluations required.", flush=True)

    vib = Vibrations(atoms, indices=vib_indices, name=VIB_NAME,
                     delta=DELTA, nfree=NFREE)
    vib.run()   # resumable: re-reads any finished displacements in ./vib/

    # Human-readable table (meV and cm^-1) + a plain frequency dump
    vib.summary(log="vib_summary.txt")
    vib.summary()

    freqs = vib.get_frequencies()        # cm^-1, complex entries are imaginary
    n_imag = int(sum(abs(f.imag) > 1e-6 for f in freqs))
    zpe = vib.get_zero_point_energy()    # eV

    with open("vib_frequencies.txt", "w") as fh:
        fh.write("# mode  frequency(cm^-1)   (i = imaginary)\n")
        for i, f in enumerate(freqs):
            tag = "i" if abs(f.imag) > 1e-6 else " "
            val = f.imag if abs(f.imag) > 1e-6 else f.real
            fh.write(f"{i:5d}  {val:14.4f} {tag}\n")

    print(f"Imaginary modes: {n_imag}   ZPE = {zpe:.6f} eV", flush=True)


if __name__ == "__main__":
    main()
