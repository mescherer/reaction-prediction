"""Steady-state training-step time for the authors' architecture. usage: bench.py device dtype nthreads"""
import sys, time, numpy as np, torch, warnings; warnings.filterwarnings("ignore")
from ase.io import read
from e3nn import o3
from mace import data, modules, tools
from mace.tools import torch_geometric
dev, dt, nt = sys.argv[1], sys.argv[2], int(sys.argv[3]); torch.set_num_threads(nt)
torch.set_default_dtype(getattr(torch, dt)); torch.manual_seed(1)
at = [a for a in read("../data/rattled-0.02/train.xyz", ":") if len(a) > 1]
rng = np.random.default_rng(0); pick = [at[i] for i in rng.permutation(len(at))[:320]]
zt = tools.AtomicNumberTable([1, 6, 7, 8, 9, 17, 35])
ds = [data.AtomicData.from_config(data.config_from_atoms(a, energy_key="mp2_energy", forces_key="mp2_forces"), z_table=zt, cutoff=5.0) for a in pick]
dl = torch_geometric.dataloader.DataLoader(ds, batch_size=32, shuffle=False)
I = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
m = modules.ScaleShiftMACE(r_max=5.0, num_bessel=8, num_polynomial_cutoff=5, max_ell=3, interaction_cls=I, interaction_cls_first=I,
    num_interactions=2, num_elements=7, hidden_irreps=o3.Irreps("128x0e + 128x1o"), MLP_irreps=o3.Irreps("16x0e"), atomic_energies=np.zeros(7),
    avg_num_neighbors=13.7, atomic_numbers=zt.zs, correlation=3, gate=torch.nn.functional.silu, atomic_inter_scale=1.0, atomic_inter_shift=0.0,
    radial_MLP=[64, 64, 64]).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3, amsgrad=True); ts = []
t00 = time.time()
for ep in range(20):
    for b in dl:
        if dev == "mps": torch.mps.synchronize()
        t0 = time.time(); b = b.to(dev); o = m(b.to_dict(), training=True)
        loss = ((o["energy"] - 0) ** 2).mean() * 1e-6 + 10 * ((o["forces"] - b.forces) ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.); opt.step(); loss.item()
        ts.append(time.time() - t0)
        if time.time() - t00 > 45: break
    else: continue
    break
s = np.array(ts[3:]) if len(ts) > 5 else np.array(ts[1:])
print(f"{dev} {dt} threads={nt}: {len(ts)} steps, params={sum(p.numel() for p in m.parameters())}, median {np.median(s):.2f} s/step -> {np.median(s)*133.3:.0f} s/epoch -> 1000 epochs {np.median(s)*133333/3600:.0f} h", flush=True)
