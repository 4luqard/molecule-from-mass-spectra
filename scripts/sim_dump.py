#!/usr/bin/env python3
"""Runs a simulator runner (ICEBERG's ice_runner.py or GLACIER's gl_runner.py) as main runs it, and also keeps what
its scoring compared: for each molecule, each covered spectrum as the runner prepared it (m/z, weights, adduct,
instrument token, energy bucket) and, for each candidate, the prediction it compared with each spectrum (the merged
one where the energy is unknown). Scoring variants (the similarity's intensity power, peak cut, tolerance, how a
molecule's spectra are combined) can then be read without simulating again.

Usage: python sim_dump.py RUNNER_PY DUMP_PICKLE [the runner's own arguments ...]
Writes DUMP_PICKLE: {"spectra": {mid: [(qm, qp, adduct, instr, ce_bucket), ...]},
                     "predictions": {mid: {smiles: [(pm, pp) or None per spectrum]}}}
"""
import importlib.util
import pickle
import sys


def main_() -> int:
    runner_path, dump_path, *arguments = sys.argv[1:]
    spec = importlib.util.spec_from_file_location("simulator_runner", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    spectra, predictions, owner = {}, {}, {}
    planned = runner.molecule_plan
    scored = runner.score_molecule

    def molecule_plan(mol):
        plan = planned(mol)
        owner[id(plan)] = str(mol.get("mid"))
        spectra[str(mol.get("mid"))] = [(qm, qp, adduct, instr, ce) for qm, qp, adduct, instr, ce in plan]
        return plan

    def score_molecule(plan, cands, cache):
        mid = owner.get(id(plan))
        if mid is not None:
            kept = predictions.setdefault(mid, {})
            for candidate in cands:
                found = []
                for _, _, adduct, instr, ce in plan:
                    if ce == ce:  # a known energy bucket
                        found.append(cache.get((candidate, adduct, instr, ce)))
                    else:
                        parts = [cache.get((candidate, adduct, instr, energy)) for energy in runner.SUM_CE]
                        parts = [part for part in parts if part is not None]
                        found.append(runner.merge(parts) if len(parts) == len(runner.SUM_CE) else None)
                kept[candidate] = found
        return scored(plan, cands, cache)

    runner.molecule_plan = molecule_plan
    runner.score_molecule = score_molecule
    code = runner.main(arguments)
    with open(dump_path, "wb") as file:
        pickle.dump({"spectra": spectra, "predictions": predictions}, file)
    print(f"sim_dump: {len(predictions)} molecules, {sum(len(v) for v in predictions.values())} candidates kept",
          flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main_())
