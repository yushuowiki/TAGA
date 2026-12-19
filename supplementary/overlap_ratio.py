from rdkit import Chem
from rdkit.Chem import BRICS


def get_brics_fragments_atom_sets(mol):
    """Return BRICS reference fragments as sets of original atom indices."""
    if mol is None:
        raise ValueError("Invalid molecule")

    # Cut all BRICS bonds without adding dummy atoms or changing atom indices.
    # Each connected component is one occurrence of a BRICS fragment.
    brics_bonds = list(BRICS.FindBRICSBonds(mol))
    fragmented_mol = Chem.RWMol(mol)
    for (begin_idx, end_idx), _ in brics_bonds:
        fragmented_mol.RemoveBond(begin_idx, end_idx)

    atom_sets = []
    for component in Chem.GetMolFrags(fragmented_mol, asMols=False):
        # Exclude any dummy atoms already present in the input molecule.
        frag_atoms = {
            idx for idx in component
            if mol.GetAtomWithIdx(idx).GetAtomicNum() != 0
        }
        if frag_atoms:
            atom_sets.append(frag_atoms)

    return atom_sets


def compute_overlap_ratio(pred_atoms, frag_atoms):
    """Compute reference-fragment coverage: |M intersect B_i| / |B_i|."""
    if not pred_atoms or not frag_atoms:
        return 0.0

    intersection = pred_atoms & frag_atoms
    return len(intersection) / len(frag_atoms)


def best_overlap_for_motif(pred_atoms, brics_atom_sets):
    """Compute r_max = max_i |M intersect B_i| / |B_i|."""
    overlaps = [
        compute_overlap_ratio(pred_atoms, frag_atoms)
        for frag_atoms in brics_atom_sets
    ]
    return max(overlaps, default=0.0)


def evaluate_motif_quality(smiles, predicted_motifs):
    """
    smiles: str
    predicted_motifs: List[List[int]] of original molecule atom indices.
    Return one r_max value per predicted motif.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    brics_atom_sets = get_brics_fragments_atom_sets(mol)

    results = []
    for motif in predicted_motifs:
        pred_atoms = set(motif)
        best_overlap = best_overlap_for_motif(pred_atoms, brics_atom_sets)
        results.append(best_overlap)

    return results


def compute_hit_at_tau(overlaps, tau=0.7):
    """Return the fraction of predicted motifs with r_max >= tau."""
    hits = [1 if o >= tau else 0 for o in overlaps]
    return sum(hits) / len(hits) if hits else 0.0
