"""Every potential is an ASE calculator, so the search code never needs to know which model it uses.

Add a model: one line in MODELS, or pass --model my_module:my_function, where the function takes
(charge, multiplicity, device) and returns an ASE calculator. A new family also needs a loader in LOADERS."""
import hashlib, importlib, os, urllib.request
from dataclasses import dataclass, field
from pathlib import Path

OMOL = "wB97M-V/def2-TZVPD"
MACE = "https://github.com/ACEsuit/mace-foundations/releases/download/"
ORB = "https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields/"
DPA = "https://huggingface.co/deepmodelingcommunity/DPA4-OMol/resolve/main/DPA4-{}-OMol25-100M-v20260820.pt"


@dataclass(frozen=True)
class Model:
    family: str       # which loader, and which install option (uv sync --extra FAMILY)
    url: str
    sha256: str
    licence: str
    reference: str = OMOL  # the quantum method it was trained on: check it against this one
    options: dict = field(default_factory=dict)  # search settings this model needs


# OrbMol's forces change by up to about 0.02 eV/A when a molecule is turned, so asking for less is asking for noise.
NOISY = {"fmax_ts": 0.02}

MODELS = {
    "mace-omol": Model("mace", MACE + "mace_omol_0/MACE-omol-0-extra-large-1024.model", "9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469", "ASL (academic)"),
    "mace-polar-s": Model("mace", MACE + "mace_polar_1/MACE-POLAR-1-S.model", "e4495612037b3b3312633182882a38a694ecac9ea0be2b9889ac0b2a84a99510", "ASL (academic)"),
    "mace-polar-m": Model("mace", MACE + "mace_polar_1/MACE-POLAR-1-M.model", "fab8b8713c832f31a2a853aaa22fd638be8a369cbf5095e6b3e982a18d10e93a", "ASL (academic)"),
    "mace-polar-l": Model("mace", MACE + "mace_polar_1/MACE-POLAR-1-L.model", "9f65f8dc6ddaff1d631e299cb531376a7da5e68d1bef04f34a2d5073d5ef114b", "ASL (academic)"),
    "orbmol-v1": Model("orb", ORB + "orb-v3-conservative-omol-20250820.ckpt", "c284e99c45df928ae28443fb27223188cc2c33cced593488a4d28595e75cb6e8", "Apache-2.0", options=NOISY),
    # Forces are not the exact slope of the energy: fine for quick looks, not for final transition states.
    "orbmol-v1-direct": Model("orb", ORB + "orb-v3-direct-omol-20250820.ckpt", "f85f7d1ed91daf705dd80aafa81fc7cdd9cf590ae9eae6395c5c686ec6576f11", "Apache-2.0", options=NOISY),
    "orbmol-v2": Model("orb", ORB + "orbmol-v2-teqabfhg-20260523.ckpt", "3dbef70b5fdc9124392181b0d8686c79f1c02bf5fefcb878a4eaa51d03e4f5e8", "Apache-2.0", options=NOISY),
    "dpa4-nano": Model("dpa", DPA.format("Nano"), "cf47f6e407f2c7e57408d72bc7c23f8940c9016fcd744e9dbf2c07783fff84c0", "CC-BY-NC-4.0"),
    "dpa4-mini": Model("dpa", DPA.format("Mini"), "ae8c2574df58b527f84b5eac4631bd2f5722d99dc62c2b826bea365b02df033c", "CC-BY-NC-4.0"),
    "dpa4-neo": Model("dpa", DPA.format("Neo"), "cea42bb756ff4397005a4fe5b001069f016ed5440661a0e0fb281b2362419fb4", "CC-BY-NC-4.0"),
    "dpa4-air": Model("dpa", DPA.format("Air"), "7967e59eb0e9454f595a2116bec5daf6672b420c08c9d4d88a665ee363b9a1b6", "CC-BY-NC-4.0"),
    "dpa4-plus": Model("dpa", DPA.format("Plus"), "79167a61dedefb6d0c242377369856e45acfb4ee76a9268ce74d1baae88bb67a", "CC-BY-NC-4.0"),
}


def weights(name):
    """Local path of the weights. Downloads once and refuses a file whose checksum is wrong."""
    m = MODELS[name]
    folder = Path(os.environ.get("RXNPATH_MODELS", Path.home() / ".cache/rxnpath"))
    path = folder / m.url.rsplit("/", 1)[1]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".part{os.getpid()}")
        urllib.request.urlretrieve(m.url, part)
        part.replace(path)
    with open(path, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != m.sha256:
        raise ValueError(f"{path} has the wrong checksum; delete it to download it again")
    return str(path)


def _device(device):
    if device == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _mace(name, device):
    from mace.calculators import MACECalculator
    kind = {"model_type": "PolarMACE"} if "polar" in name else {}
    return MACECalculator(model_paths=weights(name), device=device, default_dtype="float64", **kind)


def _orb(name, device):
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator
    load = {"orbmol-v1": pretrained.orb_v3_conservative_omol, "orbmol-v1-direct": pretrained.orb_v3_direct_omol, "orbmol-v2": pretrained.orbmol_v2}[name]
    model, adapter = load(weights_path=weights(name), device=device, precision="float64", compile=False)
    return ORBCalculator(model, adapter, device=device)


def _dpa(name, device):
    if device == "cpu":
        os.environ.setdefault("DEVICE", "cpu")  # read by DeePMD-kit
    from deepmd.calculator import DP
    return DP(model=weights(name))


LOADERS = {"mace": _mace, "orb": _orb, "dpa": _dpa}


def tag(atoms, charge, multiplicity):
    """Store the total charge and spin multiplicity (2S+1) under the names each family reads."""
    import numpy as np
    atoms.info.update(charge=charge, spin=multiplicity, charge_spin=np.array([charge, multiplicity]))
    return atoms


def calculator(name, charge, multiplicity, device="auto"):
    if ":" in name:
        module, function = name.split(":")
        return getattr(importlib.import_module(module), function)(charge, multiplicity, device)
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {', '.join(MODELS)}")
    return LOADERS[MODELS[name].family](name, _device(device))
