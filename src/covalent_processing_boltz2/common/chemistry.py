"""
Copyright (C) Iktos - All Rights Reserved

Shared molecular standardization, reaction, and atom-naming operations.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem, rdChemReactions
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdchem import Mol

# ChEMBL-derived exclusions and normalization transforms retained from the
# original analysis workflow so atom identifiers remain reproducible.
METALS = frozenset(
    {
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Ga",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Cd",
        "In",
        "Sn",
        "La",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "Ac",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
        "Lr",
        "Ge",
        "Sb",
    }
)

_NORMALIZATION_TRANSFORMS = """
// Name\tSMIRKS
Nitro to N+(O-)=O\t[N;X3:1](=[O:2])=[O:3]>>[*+1:1]([*-1:2])=[*:3]
Diazonium N\t[*:1]-[N;X2:2]#[N;X1:3]>>[*:1]-[*+1:2]#[*:3]
Quaternary N\t[N;X4;v4;+0:1]>>[*+1:1]
Trivalent O\t[*:1]=[O;X2;v3;+0:2]-[#6:3]>>[*:1]=[*+1:2]-[*:3]
Sulfoxide to -S+(O-)\t[!O:1][S+0;D3:2](=[O:3])[!O:4]>>[*:1][S+1:2]([O-:3])[*:4]
Sulfoxide to -S+(O-) 2\t[!O:1][SH1+1;D3:2](=[O:3])[!O:4]>>[*:1][S+1:2]([O-:3])[*:4]
Trivalent S\t[O:1]=[S;D2;+0:2]-[#6:3]>>[*:1]=[*+1:2]-[*:3]
Bad amide tautomer1\t[C:1]([OH1;D1:2])=;!@[NH1:3]>>[C:1](=[OH0:2])-[NH2:3]
Bad amide tautomer2\t[C:1]([OH1;D1:2])=;!@[NH0:3]>>[C:1](=[OH0:2])-[NH1:3]
Halogen with no neighbors\t[F,Cl,Br,I;X0;+0:1]>>[*-1:1]
Odd pyridine/pyridazine oxide structure\t[C,N;-;D2,D3:1]-[N+2;D3:2]-[O-;D1:3]>>[*-0:1]=[*+1:2]-[*-:3]
Odd azide\t[*:1][N-:2][N+:3]#[N:4]>>[*:1][N+0:2]=[N+:3]=[N-:4]
"""
_NORMALIZER = rdMolStandardize.NormalizerFromData(
    _NORMALIZATION_TRANSFORMS, rdMolStandardize.CleanupParameters()
)
_ALKoxide_PATTERN = Chem.MolFromSmarts("[Li,Na,K;+0]-[#7,#8;+0]")
_TARTRATE_PATTERN = Chem.MolFromSmarts("OC(=O)C(O)C(O)C(=O)O")


def _is_excluded(molecule: Mol) -> bool:
    """Return whether a molecule violates the retained ChEMBL exclusions."""
    symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    return any(symbol in METALS for symbol in symbols) or symbols.count("B") > 7


def _normalize_molecule(molecule: Mol) -> Mol:
    Chem.FastFindRings(molecule)
    if _ALKoxide_PATTERN is not None and molecule.HasSubstructMatch(_ALKoxide_PATTERN):
        editable = Chem.RWMol(molecule)
        for metal_idx, heteroatom_idx in editable.GetSubstructMatches(
            _ALKoxide_PATTERN
        ):
            editable.RemoveBond(metal_idx, heteroatom_idx)
            editable.GetAtomWithIdx(metal_idx).SetFormalCharge(1)
            editable.GetAtomWithIdx(heteroatom_idx).SetFormalCharge(-1)
        molecule = editable
    return _NORMALIZER.normalize(molecule)


def _remove_hydrogens(molecule: Mol) -> Mol:
    """Remove hydrogens while preserving stereochemical and valence exceptions."""
    Chem.FastFindRings(molecule)
    if molecule.NeedsUpdatePropertyCache():
        molecule.UpdatePropertyCache(strict=False)

    isotope_sentinel = 100
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() != 1 or atom.GetDegree() != 1 or atom.GetIsotope():
            continue

        neighbor = atom.GetNeighbors()[0]
        bond = atom.GetBonds()[0]
        preserve = bond.GetBondDir() in (
            Chem.BondDir.BEGINWEDGE,
            Chem.BondDir.BEGINDASH,
        ) or (
            bond.HasProp("_MolFileBondStereo")
            and bond.GetUnsignedProp("_MolFileBondStereo") in (1, 6)
        )

        if not preserve:
            is_protonated = (
                neighbor.GetFormalCharge() == 1
                and neighbor.GetExplicitValence()
                == Chem.GetPeriodicTable().GetDefaultValence(neighbor.GetAtomicNum())
                + 1
            )
            if neighbor.GetChiralTag() in (
                Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
                Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            ):
                preserve = True
            elif not is_protonated:
                if (
                    neighbor.GetExplicitValence()
                    > Chem.GetPeriodicTable().GetDefaultValence(neighbor.GetAtomicNum())
                ):
                    preserve = True
                else:
                    ring_bonds = [
                        candidate
                        for candidate in neighbor.GetBonds()
                        if molecule.GetRingInfo().NumBondRings(candidate.GetIdx())
                    ]
                    preserve = len(ring_bonds) >= 3

        if preserve:
            atom.SetIsotope(isotope_sentinel)

    result = Chem.RemoveHs(molecule, sanitize=False)
    for atom in result.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetIsotope() == isotope_sentinel:
            atom.SetIsotope(0)
    return result


def _flatten_tartrate_stereochemistry(molecule: Mol) -> Mol:
    if _TARTRATE_PATTERN is None:
        return molecule

    parameters = Chem.AdjustQueryParameters.NoAdjustments()
    parameters.adjustDegree = True
    parameters.adjustDegreeFlags = Chem.AdjustQueryWhichFlags.ADJUST_IGNORENONE
    query = Chem.AdjustQueryProperties(_TARTRATE_PATTERN, parameters)
    matches = molecule.GetSubstructMatches(query)
    if not matches:
        return molecule

    result = Chem.Mol(molecule)
    for match in matches:
        result.GetAtomWithIdx(match[3]).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        result.GetAtomWithIdx(match[5]).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return result


def standardize_molecule(molecule: Mol) -> Mol:
    """Apply the ChEMBL-derived standardization used by the source workflow."""
    result = Chem.Mol(molecule)
    result.UpdatePropertyCache(strict=False)
    Chem.ClearMolSubstanceGroups(result)
    Chem.Kekulize(result)
    result = _remove_hydrogens(result)
    result = _normalize_molecule(result)
    result = rdMolStandardize.Uncharger(canonicalOrder=True).uncharge(result)
    result.UpdatePropertyCache(strict=False)
    result = _flatten_tartrate_stereochemistry(result)
    Chem.SanitizeMol(result)
    return result


def standardize_smiles(smiles: str) -> str:
    """Select the largest fragment and return standardized canonical SMILES."""
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    if _is_excluded(molecule):
        raise ValueError("Molecule excluded by ChEMBL filters")

    molecule = rdMolStandardize.LargestFragmentChooser().choose(molecule)
    standardized = Chem.MolToSmiles(standardize_molecule(molecule))
    if Chem.MolFromSmiles(standardized) is None:
        raise ValueError("Standardized SMILES is not parseable")
    return standardized


def run_reaction_and_map_reacting_atoms(
    reactant_smiles: str, mapped_reaction_smarts: str
) -> str:
    """Run one reaction and map only atoms RDKit identifies as reacting.

    When a reaction yields several matches or products, the first product of the
    first match is selected to preserve the original analysis behavior.
    """
    molecule = Chem.MolFromSmiles(reactant_smiles)
    if molecule is None:
        raise ValueError(f"Invalid reactant SMILES: {reactant_smiles!r}")

    reaction = rdChemReactions.ReactionFromSmarts(mapped_reaction_smarts)
    if reaction is None:
        raise ValueError(f"Invalid reaction SMARTS: {mapped_reaction_smarts!r}")
    reaction.Initialize()
    if reaction.GetNumReactantTemplates() != 1:
        raise ValueError(
            "Expected exactly one reactant template, got "
            f"{reaction.GetNumReactantTemplates()}"
        )

    reacting_atom_indices = reaction.GetReactingAtoms(mappedAtomsOnly=True)[0]
    reactant_template = reaction.GetReactantTemplate(0)
    reacting_map_numbers = {
        reactant_template.GetAtomWithIdx(index).GetAtomMapNum()
        for index in reacting_atom_indices
        if reactant_template.GetAtomWithIdx(index).GetAtomMapNum()
    }
    if not reacting_map_numbers:
        raise ValueError("Reaction SMARTS contains no mapped reacting atoms")

    product_sets = reaction.RunReactants((molecule,))
    if not product_sets:
        raise ValueError("Reaction SMARTS did not match the reactant")

    product = Chem.Mol(product_sets[0][0])
    for atom in product.GetAtoms():
        atom.SetAtomMapNum(0)
    for atom in product.GetAtoms():
        if atom.HasProp("old_mapno"):
            old_map_number = atom.GetIntProp("old_mapno")
            if old_map_number in reacting_map_numbers:
                atom.SetAtomMapNum(old_map_number)

    try:
        Chem.SanitizeMol(product)
    except Exception:
        # Some valid reaction products cannot be sanitized at this point. The
        # downstream standardization provides the definitive validation.
        pass
    return Chem.MolToSmiles(product, isomericSmiles=True)


def assign_atom_names(molecule: Mol) -> None:
    """Assign element-plus-canonical-rank names, including explicit hydrogens."""
    canonical_ranks = AllChem.CanonicalRankAtoms(molecule)
    for atom, rank in zip(molecule.GetAtoms(), canonical_ranks, strict=True):
        name = f"{atom.GetSymbol().upper()}{rank + 1}"
        if len(name) > 4:
            raise ValueError(f"Atom name is longer than four characters: {name}")
        atom.SetProp("name", name)


def get_atom_name_by_map(smiles: str, map_number: int = 1) -> str:
    """Return the assigned name of the unique atom with a given map number."""
    standardized = standardize_smiles(smiles)
    molecule = Chem.MolFromSmiles(standardized)
    if molecule is None:
        raise ValueError("Failed to parse standardized SMILES")
    molecule = Chem.AddHs(molecule)
    assign_atom_names(molecule)

    matches = [
        atom for atom in molecule.GetAtoms() if atom.GetAtomMapNum() == map_number
    ]
    if not matches:
        raise ValueError(f"No atom with map number :{map_number} found in SMILES")
    if len(matches) > 1:
        raise ValueError(
            f"Multiple atoms with map number :{map_number} found in SMILES"
        )
    return matches[0].GetProp("name")
