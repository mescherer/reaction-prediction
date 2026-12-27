import os, mace.modules, mace.calculators, torch, warnings; warnings.filterwarnings("ignore")
from ase.io import read
A=os.path.dirname(os.path.abspath(__file__))+"/../external/organic_neb_mace/03_ethyl_cl_f_al/"
for i in (0,9):
    m=torch.load(A+f"iter{i}/MACE_1_swa.model",map_location="cpu")
    print(i,type(m).__name__,'r_max',float(m.r_max),'params',sum(p.numel() for p in m.parameters()),next(m.parameters()).dtype,'zs',m.atomic_numbers.tolist(),'E0',m.atomic_energies_fn.atomic_energies.tolist(),'avgn',[float(b.avg_num_neighbors) for b in m.interactions],'irreps',m.interactions[0].hidden_irreps,'ell',m.spherical_harmonics.irreps_out,'scale',float(m.scale_shift.scale))
for f in ("train.xyz","valid.xyz","test.xyz","r.xyz","p.xyz","iter9/train.xyz","iter9/neb.xyz","iter9/neb-climb.xyz","iter9/neb-mp2.xyz","iter0/neb-mp2.xyz","ab-initio-neb/11-images/neb-mp2.xyz"):
    x=read(A+f,":"); print(f,len(x),"natoms",len(x[-1]),"info",[k for k in x[-1].info if 'e' in k and ('energy' in k)],"arrays",list(x[-1].arrays),"calc",type(x[-1].calc).__name__, x[-1].get_chemical_formula())
    if f.startswith(("iter9/neb","ab")):
        e=[a.info.get("mp2_energy", a.calc.results.get("energy") if a.calc else None) for a in x]
        print("   E-E0:",[None if v is None else round(v-e[0],4) if e[0] is not None else round(v,3) for v in e], "max", )
