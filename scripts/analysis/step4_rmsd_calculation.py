"""
Copyright (C) Iktos - All Rights Reserved

Compute ligand RMSD between Boltz-2 predictions and reference PDB structures.

For each of the 172 entries:
1. Download the reference PDB from RCSB
2. Superimpose prediction protein onto reference protein (CA atoms)
3. Match ligand atoms using RDKit substructure matching
4. Compute heavy-atom RMSD on the matched atoms

If a full substructure match fails (e.g. different atom count due to the covalent
reaction modifying the molecule, formal charge differences, or bond order changes),
falls back to Maximum Common Substructure (MCS) RMSD and reports the reason.
"""

import os
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer
from rdkit import Chem
from rdkit.Chem import rdFMCS
from scipy.optimize import linear_sum_assignment

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREDICTIONS_DIR = os.path.join(BASE_DIR, "predictions")
PDB_CACHE_DIR = os.path.join(BASE_DIR, "pdb_cache")
os.makedirs(PDB_CACHE_DIR, exist_ok=True)


def download_pdb(pdb_id):
    """Download PDB file from RCSB, with local caching."""
    cache_path = os.path.join(PDB_CACHE_DIR, f"{pdb_id}.pdb")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return f.read()
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    try:
        content = urllib.request.urlopen(url, timeout=30).read().decode()
        with open(cache_path, "w") as f:
            f.write(content)
        return content
    except Exception:
        return None


def parse_conect_serials(line):
    """Parse all atom serial numbers from a CONECT line."""
    serials = []
    for i in range(6, len(line.rstrip()), 5):
        s = line[i : i + 5].strip()
        if s and s.isdigit():
            serials.append(int(s))
    return serials


def extract_ligand_pdb_block(pdb_lines, chain, resseq, resname):
    """Extract HETATM + intra-ligand CONECT lines for a specific residue."""
    hetatm_lines = []
    hetatm_serials = set()
    for l in pdb_lines:
        if l.startswith("HETATM"):
            l_chain = l[21]
            l_resseq = l[22:26].strip()
            l_resname = l[17:20].strip()
            if l_chain == chain and l_resseq == str(resseq) and l_resname == resname:
                hetatm_lines.append(l if l.endswith("\n") else l + "\n")
                hetatm_serials.add(int(l[6:11]))
    conect_lines = []
    for l in pdb_lines:
        if l.startswith("CONECT"):
            serials = parse_conect_serials(l)
            if serials and all(s in hetatm_serials for s in serials):
                conect_lines.append(l if l.endswith("\n") else l + "\n")
    return "".join(hetatm_lines + conect_lines + ["END\n"])


def extract_chain_pdb_block(pdb_lines, chain):
    """Extract all ATOM/HETATM + intra-chain CONECT lines for an entire chain (excl. water)."""
    chain_lines = []
    chain_serials = set()
    for l in pdb_lines:
        if (l.startswith("HETATM") or l.startswith("ATOM  ")) and l[21] == chain:
            if l[17:20].strip() == "HOH":
                continue
            chain_lines.append(l if l.endswith("\n") else l + "\n")
            chain_serials.add(int(l[6:11]))
    conect_lines = []
    for l in pdb_lines:
        if l.startswith("CONECT"):
            serials = parse_conect_serials(l)
            if serials and all(s in chain_serials for s in serials):
                conect_lines.append(l if l.endswith("\n") else l + "\n")
    return "".join(chain_lines + conect_lines + ["END\n"])


def extract_pred_ligand_pdb_block(pdb_path):
    """Extract HETATM + intra-ligand CONECT from Boltz prediction (chain B, LIG)."""
    with open(pdb_path) as f:
        lines = f.readlines()
    hetatm_lines = [l for l in lines if l.startswith("HETATM")]
    hetatm_serials = set(int(l[6:11]) for l in hetatm_lines)
    conect_lines = []
    for l in lines:
        if l.startswith("CONECT"):
            serials = parse_conect_serials(l)
            if serials and all(s in hetatm_serials for s in serials):
                conect_lines.append(l)
    return "".join(hetatm_lines + conect_lines + ["END\n"])


def _fix_altloc(pdb_block):
    """Keep only the first altloc conformer, clearing the altloc column."""
    seen_atoms = set()
    fixed_lines = []
    for line in pdb_block.split("\n"):
        if line.startswith("HETATM") or line.startswith("ATOM  "):
            atom_key = (line[21], line[22:26], line[12:16])  # chain, resseq, atom name
            if atom_key in seen_atoms:
                continue
            seen_atoms.add(atom_key)
            line = line[:16] + " " + line[17:]
        fixed_lines.append(line)
    return "\n".join(fixed_lines)


def pdb_block_to_mol(pdb_block):
    """Parse PDB block into an RDKit molecule (heavy atoms only)."""
    fixed = _fix_altloc(pdb_block)
    mol = Chem.MolFromPDBBlock(fixed, sanitize=False, removeHs=True)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
    except Exception:
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
            mol = Chem.RemoveHs(mol, sanitize=False)
        except Exception:
            pass
    return mol


def get_ligand_coords(structure, chain_id, resseq=None):
    """Get atom_name -> numpy coords for a HETATM ligand in a BioPython structure."""
    model = structure[0]
    chain = model[chain_id]
    coords = {}
    for res in chain:
        rid = res.get_id()
        if not rid[0].startswith("H"):
            continue
        if resseq is not None and rid[1] != resseq:
            continue
        for atom in res:
            if atom.element != "H":
                coords[atom.get_name().strip()] = atom.get_vector().get_array()
    return coords


def get_chain_atoms(structure, chain_id):
    """Get list of (element, coords) for ALL heavy atoms in a chain (excluding water)."""
    model = structure[0]
    chain = model[chain_id]
    atoms = []
    for res in chain:
        if res.get_resname() == "HOH":
            continue
        for atom in res:
            if atom.element != "H":
                atoms.append((atom.element, atom.get_vector().get_array()))
    return atoms


def get_ligand_atoms(structure, chain_id):
    """Get list of (element, coords) for HETATM heavy atoms in a chain."""
    model = structure[0]
    chain = model[chain_id]
    atoms = []
    for res in chain:
        if not res.get_id()[0].startswith("H"):
            continue
        for atom in res:
            if atom.element != "H":
                atoms.append((atom.element, atom.get_vector().get_array()))
    return atoms


def hungarian_rmsd(pred_atoms, ref_atoms):
    """Compute RMSD using Hungarian algorithm matching atoms by element + 3D distance.
    Handles both exact match and partial match (different atom counts per element).
    Returns (rmsd, n_matched) or (None, 0) if no common elements."""
    pred_elems = [a[0] for a in pred_atoms]
    ref_elems = [a[0] for a in ref_atoms]
    pred_coords = np.array([a[1] for a in pred_atoms])
    ref_coords = np.array([a[1] for a in ref_atoms])

    common_elems = set(pred_elems) & set(ref_elems)
    if not common_elems:
        return None, 0

    sq_dists = []
    for elem in common_elems:
        pred_idx = [i for i, e in enumerate(pred_elems) if e == elem]
        ref_idx = [i for i, e in enumerate(ref_elems) if e == elem]
        dist_matrix = np.zeros((len(pred_idx), len(ref_idx)))
        for pi, p in enumerate(pred_idx):
            for ri, r in enumerate(ref_idx):
                dist_matrix[pi, ri] = np.sum((pred_coords[p] - ref_coords[r]) ** 2)
        row_ind, col_ind = linear_sum_assignment(dist_matrix)
        for pi, ri in zip(row_ind, col_ind):
            sq_dists.append(dist_matrix[pi, ri])

    if not sq_dists:
        return None, 0
    return float(np.sqrt(np.mean(sq_dists))), len(sq_dists)


# Manual overrides for entries where the table has incorrect ligand location
ENTRY_OVERRIDES = {
    "CIS00087": {"lig_chain": "C", "lig_resseq": None, "lig_resname": None},
    "CIS00133": {"lig_chain": "A", "lig_resseq": 694, "lig_resname": "O6K"},
}


def align_proteins(pred_struct, ref_struct, pred_chain="A", ref_chain="A"):
    """Superimpose prediction onto reference using CA atoms. Returns CA RMSD."""
    pred_model = pred_struct[0]
    ref_model = ref_struct[0]
    pred_chain_obj = pred_model[pred_chain]
    ref_chain_obj = ref_model[ref_chain]

    pred_res = {r.get_id()[1]: r for r in pred_chain_obj if r.get_id()[0] == " "}
    ref_res = {r.get_id()[1]: r for r in ref_chain_obj if r.get_id()[0] == " "}

    pred_atoms = []
    ref_atoms = []
    for resnum in sorted(set(pred_res.keys()) & set(ref_res.keys())):
        if pred_res[resnum].get_resname() == ref_res[resnum].get_resname():
            if "CA" in pred_res[resnum] and "CA" in ref_res[resnum]:
                pred_atoms.append(pred_res[resnum]["CA"])
                ref_atoms.append(ref_res[resnum]["CA"])

    if len(pred_atoms) < 10:
        return None

    sup = Superimposer()
    sup.set_atoms(ref_atoms, pred_atoms)
    sup.apply(pred_struct.get_atoms())
    return sup.rms


def compute_rmsd_for_entry(
    entry_id, pdb_id, lig_chain, lig_resseq, lig_resname, resi_chain="A"
):
    """Compute ligand RMSD for one entry. Returns dict with results."""
    result = {
        "ID": entry_id,
        "PDB": pdb_id,
        "rmsd": None,
        "n_atoms_matched": None,
        "n_atoms_pred": None,
        "n_atoms_ref": None,
        "method": None,
        "mcs_reason": None,
        "protein_ca_rmsd": None,
        "error": None,
    }

    # Apply manual overrides for entries with incorrect table data
    if entry_id in ENTRY_OVERRIDES:
        ov = ENTRY_OVERRIDES[entry_id]
        lig_chain = ov["lig_chain"]
        if ov["lig_resseq"] is not None:
            lig_resseq = ov["lig_resseq"]
        if ov["lig_resname"] is not None:
            lig_resname = ov["lig_resname"]

    # When the ligand is on a different chain than the protein, extract the
    # entire ligand chain (PDB often splits peptidomimetics into multiple residues)
    whole_chain = lig_chain != resi_chain

    # Check prediction file exists
    pred_pdb_path = os.path.join(PREDICTIONS_DIR, entry_id, f"{entry_id}_model_0.pdb")
    if not os.path.exists(pred_pdb_path):
        result["error"] = "prediction file not found"
        return result

    # Download reference PDB
    ref_pdb_content = download_pdb(pdb_id)
    if ref_pdb_content is None:
        result["error"] = f"failed to download PDB {pdb_id}"
        return result

    # Parse structures with BioPython
    parser = PDBParser(QUIET=True)
    pred_struct = parser.get_structure("pred", pred_pdb_path)

    tmp = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False, mode="w")
    tmp.write(ref_pdb_content)
    tmp.close()
    ref_struct = parser.get_structure("ref", tmp.name)
    os.unlink(tmp.name)

    # Align proteins (align pred chain A to the reference chain that holds the covalent residue)
    ca_rmsd = align_proteins(
        pred_struct, ref_struct, pred_chain="A", ref_chain=resi_chain
    )
    if ca_rmsd is None:
        result["error"] = "protein alignment failed (< 10 matching CA atoms)"
        return result
    result["protein_ca_rmsd"] = round(ca_rmsd, 3)

    # Get aligned ligand atoms from BioPython
    pred_atoms_list = get_ligand_atoms(pred_struct, "B")
    if whole_chain:
        ref_atoms_list = get_chain_atoms(ref_struct, lig_chain)
    else:
        ref_atoms_list = get_ligand_atoms(ref_struct, lig_chain)
        if not whole_chain:
            # Filter to specific residue
            model = ref_struct[0]
            chain_obj = model[lig_chain]
            ref_atoms_list = []
            for res in chain_obj:
                rid = res.get_id()
                if rid[0].startswith("H") and rid[1] == int(lig_resseq):
                    for atom in res:
                        if atom.element != "H":
                            ref_atoms_list.append(
                                (atom.element, atom.get_vector().get_array())
                            )

    if not pred_atoms_list:
        result["error"] = "no ligand atoms in prediction (chain B)"
        return result
    if not ref_atoms_list:
        result["error"] = (
            f"no ligand atoms in reference (chain {lig_chain}, res {lig_resseq} {lig_resname})"
        )
        return result

    result["n_atoms_pred"] = len(pred_atoms_list)
    result["n_atoms_ref"] = len(ref_atoms_list)

    # For whole-chain extraction (peptidomimetic ligands on separate chain),
    # use Hungarian matching (element + 3D distance) since PDB multi-residue
    # peptides cannot be reliably parsed as a single RDKit molecule
    if whole_chain:
        rmsd_val, n_matched = hungarian_rmsd(pred_atoms_list, ref_atoms_list)
        if rmsd_val is not None:
            result["rmsd"] = round(rmsd_val, 3)
            result["n_atoms_matched"] = n_matched
            n_total = max(len(pred_atoms_list), len(ref_atoms_list))
            result["method"] = "full" if n_matched == n_total else "partial"
            if n_matched < n_total:
                result["mcs_reason"] = (
                    f"partial element match (pred={len(pred_atoms_list)}, "
                    f"ref={len(ref_atoms_list)}, matched={n_matched})"
                )
            return result
        else:
            result["error"] = "Hungarian matching failed: no common elements"
            return result

    # For single-residue ligands: use RDKit graph-based matching
    # Build name-based coordinate dicts (no duplicates for single residue)
    pred_lig_coords = {}
    for res in pred_struct[0]["B"]:
        for atom in res:
            if atom.element != "H":
                pred_lig_coords[atom.get_name().strip()] = atom.get_vector().get_array()
    ref_lig_coords = {}
    for res in ref_struct[0][lig_chain]:
        rid = res.get_id()
        if rid[0].startswith("H") and rid[1] == int(lig_resseq):
            for atom in res:
                if atom.element != "H":
                    ref_lig_coords[atom.get_name().strip()] = (
                        atom.get_vector().get_array()
                    )

    # Build RDKit molecules for atom matching
    pred_pdb_block = extract_pred_ligand_pdb_block(pred_pdb_path)
    mol_pred = pdb_block_to_mol(pred_pdb_block)

    ref_lines = ref_pdb_content.split("\n")
    ref_pdb_block = extract_ligand_pdb_block(
        ref_lines, lig_chain, lig_resseq, lig_resname
    )
    mol_ref = pdb_block_to_mol(ref_pdb_block)

    if mol_pred is None:
        result["error"] = "failed to parse prediction ligand with RDKit"
        return result
    if mol_ref is None:
        result["error"] = "failed to parse reference ligand with RDKit"
        return result

    # Build name -> rdkit_idx maps
    pred_names = []
    for i in range(mol_pred.GetNumAtoms()):
        info = mol_pred.GetAtomWithIdx(i).GetPDBResidueInfo()
        pred_names.append(info.GetName().strip() if info else f"UNK{i}")

    ref_names = []
    for i in range(mol_ref.GetNumAtoms()):
        info = mol_ref.GetAtomWithIdx(i).GetPDBResidueInfo()
        ref_names.append(info.GetName().strip() if info else f"UNK{i}")

    # Try full substructure match
    match = None
    mcs_reason = None

    if mol_pred.GetNumAtoms() == mol_ref.GetNumAtoms():
        match = mol_ref.GetSubstructMatch(mol_pred)
        if not match:
            match = mol_pred.GetSubstructMatch(mol_ref)
            if match:
                # match[ref_idx] = pred_idx -> invert
                inv_match = [0] * mol_pred.GetNumAtoms()
                for ref_idx, pred_idx in enumerate(match):
                    inv_match[pred_idx] = ref_idx
                match = tuple(inv_match)
            else:
                mcs_reason = "same atom count but substructure match failed (likely bond order or formal charge difference)"
    else:
        mcs_reason = f"different heavy atom count (pred={mol_pred.GetNumAtoms()}, ref={mol_ref.GetNumAtoms()})"

    # If full match failed, use MCS
    if not match:
        mcs_result = rdFMCS.FindMCS(
            [mol_pred, mol_ref],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            matchValences=False,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
            timeout=10,
        )
        if mcs_result.numAtoms == 0:
            result["error"] = "MCS found no common atoms"
            result["mcs_reason"] = mcs_reason
            return result

        mcs_mol = Chem.MolFromSmarts(mcs_result.smartsString)
        pred_mcs_match = mol_pred.GetSubstructMatch(mcs_mol)
        ref_mcs_match = mol_ref.GetSubstructMatch(mcs_mol)

        if not pred_mcs_match or not ref_mcs_match:
            result["error"] = "MCS substructure match failed on one molecule"
            result["mcs_reason"] = mcs_reason
            return result

        # Compute RMSD on MCS atoms
        sq_dists = []
        for mcs_idx in range(len(pred_mcs_match)):
            pred_rdkit_idx = pred_mcs_match[mcs_idx]
            ref_rdkit_idx = ref_mcs_match[mcs_idx]
            pname = pred_names[pred_rdkit_idx]
            rname = ref_names[ref_rdkit_idx]
            if pname in pred_lig_coords and rname in ref_lig_coords:
                d = pred_lig_coords[pname] - ref_lig_coords[rname]
                sq_dists.append(np.sum(d**2))

        if not sq_dists:
            result["error"] = "no atom coordinates matched after MCS"
            result["mcs_reason"] = mcs_reason
            return result

        result["rmsd"] = round(np.sqrt(np.mean(sq_dists)), 3)
        result["n_atoms_matched"] = len(sq_dists)
        result["method"] = "MCS"
        result["mcs_reason"] = mcs_reason
        return result

    # Full match succeeded - compute RMSD
    # match[pred_idx] = ref_idx
    sq_dists = []
    for pred_rdkit_idx in range(mol_pred.GetNumAtoms()):
        ref_rdkit_idx = match[pred_rdkit_idx]
        pname = pred_names[pred_rdkit_idx]
        rname = ref_names[ref_rdkit_idx]
        if pname in pred_lig_coords and rname in ref_lig_coords:
            d = pred_lig_coords[pname] - ref_lig_coords[rname]
            sq_dists.append(np.sum(d**2))

    if not sq_dists:
        result["error"] = "no atom coordinates matched"
        return result

    result["rmsd"] = round(np.sqrt(np.mean(sq_dists)), 3)
    result["n_atoms_matched"] = len(sq_dists)
    result["method"] = "full"
    return result


def main():
    # Load mapping table
    table_path = os.path.join(BASE_DIR, "intermediate_table_forstep2.csv")
    df = pd.read_csv(table_path)

    results = []
    total = len(df)

    for idx, row in df.iterrows():
        entry_id = row["ID"]
        pdb_id = row["PDB"]
        lig_chain = row["Ligand_chain"]
        lig_resseq = row["Ligand_position"]
        lig_resname = row["Ligand_name"]
        resi_chain = row["Resi_chain"]

        print(
            f"[{idx + 1}/{total}] {entry_id} (PDB: {pdb_id}, ligand: {lig_chain}/{lig_resseq}/{lig_resname})"
        )

        result = compute_rmsd_for_entry(
            entry_id, pdb_id, lig_chain, lig_resseq, lig_resname, resi_chain
        )
        results.append(result)

        if result["error"]:
            print(f"  ERROR: {result['error']}")
        else:
            method_str = result["method"]
            if method_str == "MCS":
                method_str += (
                    f" ({result['n_atoms_matched']}/{result['n_atoms_pred']} atoms)"
                )
            print(
                f"  RMSD = {result['rmsd']:.3f} A ({method_str}), protein CA RMSD = {result['protein_ca_rmsd']:.3f} A"
            )
            if result["mcs_reason"]:
                print(f"  MCS reason: {result['mcs_reason']}")

        # Be polite to RCSB servers
        time.sleep(0.5)

    # Save results
    results_df = pd.DataFrame(results)
    output_path = os.path.join(BASE_DIR, "rmsd_results.csv")
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    # Summary
    valid = results_df[results_df["rmsd"].notna()]
    print("\nSummary:")
    print(f"  Total entries: {total}")
    print(f"  Successful RMSD: {len(valid)}")
    print(f"  Errors: {total - len(valid)}")
    if len(valid) > 0:
        print(f"  Full match: {(valid['method'] == 'full').sum()}")
        print(f"  MCS match: {(valid['method'] == 'MCS').sum()}")
        print(
            f"  Mean RMSD (full): {valid[valid['method'] == 'full']['rmsd'].mean():.3f} A"
        )
        print(
            f"  Median RMSD (full): {valid[valid['method'] == 'full']['rmsd'].median():.3f} A"
        )
        if (valid["method"] == "MCS").sum() > 0:
            print(
                f"  Mean RMSD (MCS): {valid[valid['method'] == 'MCS']['rmsd'].mean():.3f} A"
            )


if __name__ == "__main__":
    main()
