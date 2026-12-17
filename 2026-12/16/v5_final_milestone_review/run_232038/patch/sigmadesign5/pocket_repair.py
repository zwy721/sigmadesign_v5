"""Conservative recovery of a failed PDB proximity-bond assignment."""

from pathlib import Path

from rdkit import Chem
import torch

from sigmadock.chem.processing import get_global_protein_graph
from sigmadock.oracle import HPARAMS
from sigmadesign.joint.state import Pocket


_STANDARD = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def _residue(info):
    return info.GetChainId(), info.GetResidueNumber(), info.GetInsertionCode()


def repair_carbonyl_contact(pdb):
    """Only remove an inferred, excess O=C···C side-chain contact. Always re-sanitize."""
    lines = pdb.splitlines()
    if any(line.startswith("CONECT") for line in lines):
        raise ValueError("PDB contains explicit connectivity")
    records = [line for line in lines if line.startswith(("ATOM  ", "MODEL ", "ENDMDL", "TER"))
               and line[17:20].strip() not in {"HOH", "WAT", "DOD"}]
    mol = Chem.MolFromPDBBlock("\n".join([*records, "END", ""]), sanitize=False, removeHs=False)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Empty PDB input")
    errors = Chem.DetectChemistryProblems(mol)
    if len(errors) != 1 or errors[0].GetType() != "AtomValenceException":
        raise ValueError("Expected one atom valence error")
    oxygen = mol.GetAtomWithIdx(errors[0].GetAtomIdx())
    info = oxygen.GetPDBResidueInfo()
    if (oxygen.GetAtomicNum() != 8 or oxygen.GetFormalCharge() or oxygen.GetDegree() != 2
            or info.GetName().strip() != "O" or info.GetResidueName().strip() not in _STANDARD):
        raise ValueError("Expected an over-coordinated backbone carbonyl oxygen")
    carbonyl, contact = [], []
    for bond in oxygen.GetBonds():
        carbon = bond.GetOtherAtom(oxygen)
        other = carbon.GetPDBResidueInfo()
        if carbon.GetAtomicNum() != 6 or other.GetResidueName().strip() not in _STANDARD:
            continue
        if (_residue(info) == _residue(other) and other.GetName().strip() == "C"
                and bond.GetBondType() == Chem.BondType.DOUBLE):
            carbonyl.append(carbon)
        if (_residue(info) != _residue(other) and other.GetName().strip() not in {"CA", "C"}
                and bond.GetBondType() == Chem.BondType.SINGLE):
            contact.append(carbon)
    if len(carbonyl) != 1 or len(contact) != 1:
        raise ValueError("No unambiguous inter-residue side-chain contact")
    pair = oxygen.GetIdx(), contact[0].GetIdx()
    serials = info.GetSerialNumber(), contact[0].GetPDBResidueInfo().GetSerialNumber()
    edited = Chem.RWMol(mol)
    edited.RemoveBond(*pair)
    result = edited.GetMol()
    Chem.SanitizeMol(result)
    if Chem.DetectChemistryProblems(result):
        raise ValueError("Invalid chemistry after contact removal")
    return result, serials


def recover_pocket(path):
    path = Path(path)
    mol, _ = repair_carbonyl_contact(path.read_text())
    mol = Chem.RemoveAllHs(mol)
    graph = get_global_protein_graph(mol, path, distance_cutoff=HPARAMS.get_edge_spec("protein_v2v").r_max)
    xyz = graph["pos"]
    atoms = list(mol.GetAtoms())
    info = [atom.GetPDBResidueInfo() for atom in atoms]
    serials = torch.tensor([entry.GetSerialNumber() for entry in info])
    if not xyz.isfinite().all() or len(serials.unique()) != len(atoms):
        raise ValueError(f"Invalid pocket coordinates or atom serial numbers: {path}")
    return Pocket(path, graph, xyz, torch.tensor([atom.GetAtomicNum() for atom in atoms]),
                  tuple(entry.GetResidueName().strip() for entry in info), serials, xyz.mean(0))
