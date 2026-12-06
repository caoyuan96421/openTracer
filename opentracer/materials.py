"""Element data, chemical-formula parsing and the material database."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field, asdict

# (symbol, atomic weight g/mol, mean excitation energy I in eV [ICRU 37 where available])
_ELEMENTS = [
    ("H", 1.008, 19.2), ("He", 4.0026, 41.8), ("Li", 6.94, 40.0), ("Be", 9.0122, 63.7),
    ("B", 10.81, 76.0), ("C", 12.011, 78.0), ("N", 14.007, 82.0), ("O", 15.999, 95.0),
    ("F", 18.998, 115.0), ("Ne", 20.180, 137.0), ("Na", 22.990, 149.0), ("Mg", 24.305, 156.0),
    ("Al", 26.982, 166.0), ("Si", 28.085, 173.0), ("P", 30.974, 173.0), ("S", 32.06, 180.0),
    ("Cl", 35.45, 174.0), ("Ar", 39.948, 188.0), ("K", 39.098, 190.0), ("Ca", 40.078, 191.0),
    ("Sc", 44.956, 216.0), ("Ti", 47.867, 233.0), ("V", 50.942, 245.0), ("Cr", 51.996, 257.0),
    ("Mn", 54.938, 272.0), ("Fe", 55.845, 286.0), ("Co", 58.933, 297.0), ("Ni", 58.693, 311.0),
    ("Cu", 63.546, 322.0), ("Zn", 65.38, 330.0), ("Ga", 69.723, 334.0), ("Ge", 72.630, 350.0),
    ("As", 74.922, 347.0), ("Se", 78.971, 348.0), ("Br", 79.904, 343.0), ("Kr", 83.798, 352.0),
    ("Rb", 85.468, 363.0), ("Sr", 87.62, 366.0), ("Y", 88.906, 379.0), ("Zr", 91.224, 393.0),
    ("Nb", 92.906, 417.0), ("Mo", 95.95, 424.0), ("Tc", 98.0, 428.0), ("Ru", 101.07, 441.0),
    ("Rh", 102.91, 449.0), ("Pd", 106.42, 470.0), ("Ag", 107.87, 470.0), ("Cd", 112.41, 469.0),
    ("In", 114.82, 488.0), ("Sn", 118.71, 488.0), ("Sb", 121.76, 487.0), ("Te", 127.60, 485.0),
    ("I", 126.90, 491.0), ("Xe", 131.29, 482.0), ("Cs", 132.91, 488.0), ("Ba", 137.33, 491.0),
    ("La", 138.91, 501.0), ("Ce", 140.12, 523.0), ("Pr", 140.91, 535.0), ("Nd", 144.24, 546.0),
    ("Pm", 145.0, 560.0), ("Sm", 150.36, 574.0), ("Eu", 151.96, 580.0), ("Gd", 157.25, 591.0),
    ("Tb", 158.93, 614.0), ("Dy", 162.50, 628.0), ("Ho", 164.93, 650.0), ("Er", 167.26, 658.0),
    ("Tm", 168.93, 674.0), ("Yb", 173.05, 684.0), ("Lu", 174.97, 694.0), ("Hf", 178.49, 705.0),
    ("Ta", 180.95, 718.0), ("W", 183.84, 727.0), ("Re", 186.21, 736.0), ("Os", 190.23, 746.0),
    ("Ir", 192.22, 757.0), ("Pt", 195.08, 790.0), ("Au", 196.97, 790.0), ("Hg", 200.59, 800.0),
    ("Tl", 204.38, 810.0), ("Pb", 207.2, 823.0), ("Bi", 208.98, 823.0), ("Po", 209.0, 830.0),
    ("At", 210.0, 825.0), ("Rn", 222.0, 794.0), ("Fr", 223.0, 827.0), ("Ra", 226.0, 826.0),
    ("Ac", 227.0, 841.0), ("Th", 232.04, 847.0), ("Pa", 231.04, 878.0), ("U", 238.03, 890.0),
]
ELEMENTS = {sym: (z + 1, a, i) for z, (sym, a, i) in enumerate(_ELEMENTS)}

N_AVOGADRO = 6.02214076e23


def parse_formula(formula: str) -> dict[str, float]:
    """Parse a chemical formula such as 'C5H8O2', 'Si3N4', 'Ca(OH)2' or 'SiO1.5'
    into {symbol: number of atoms}."""
    tokens = re.findall(r"([A-Z][a-z]?|\(|\)|\d+(?:\.\d+)?)", formula.replace(" ", ""))
    if "".join(tokens) != formula.replace(" ", ""):
        raise ValueError(f"Cannot parse formula '{formula}'")
    stack: list[dict[str, float]] = [{}]
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            stack.append({})
        elif t == ")":
            if len(stack) < 2:
                raise ValueError(f"Unbalanced ')' in '{formula}'")
            grp = stack.pop()
            mult = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"\d+(?:\.\d+)?", tokens[i + 1]):
                mult = float(tokens[i + 1])
                i += 1
            for k, v in grp.items():
                stack[-1][k] = stack[-1].get(k, 0.0) + v * mult
        elif re.fullmatch(r"\d+(?:\.\d+)?", t):
            raise ValueError(f"Unexpected number in '{formula}'")
        else:
            if t not in ELEMENTS:
                raise ValueError(f"Unknown element '{t}' in '{formula}'")
            n = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"\d+(?:\.\d+)?", tokens[i + 1]):
                n = float(tokens[i + 1])
                i += 1
            stack[-1][t] = stack[-1].get(t, 0.0) + n
        i += 1
    if len(stack) != 1 or not stack[0]:
        raise ValueError(f"Invalid formula '{formula}'")
    return stack[0]


@dataclass
class Material:
    name: str
    formula: str
    density: float               # g/cm^3
    mean_excitation: float = 0.0  # eV; 0 = Bragg additivity from the elements
    description: str = ""
    builtin: bool = field(default=False, compare=False)

    # ---- derived quantities
    def composition(self) -> list[tuple[int, float, float, float]]:
        """[(Z, A, I_element, atoms per formula unit)]"""
        out = []
        for sym, n in parse_formula(self.formula).items():
            z, a, i = ELEMENTS[sym]
            out.append((z, a, i, n))
        return out

    def molar_mass(self) -> float:
        return sum(a * n for _, a, _, n in self.composition())

    def atom_densities(self) -> list[tuple[int, float]]:
        """[(Z, atoms per nm^3)]"""
        units_per_cm3 = self.density * N_AVOGADRO / self.molar_mass()
        return [(z, n * units_per_cm3 * 1e-21) for z, _, _, n in self.composition()]

    def electron_density(self) -> float:
        """electrons per nm^3"""
        return sum(z * n for z, n in self.atom_densities())

    def mean_excitation_energy(self) -> float:
        if self.mean_excitation > 0:
            return self.mean_excitation
        comp = self.composition()
        ne = sum(z * n for z, _, _, n in comp)
        return math.exp(sum(z * n * math.log(i) for z, _, i, n in comp) / ne)

    def mean_z(self) -> float:
        """mass-weighted mean atomic number"""
        comp = self.composition()
        m = sum(a * n for _, a, _, n in comp)
        return sum(z * a * n for z, a, _, n in comp) / m

    def mean_a(self) -> float:
        comp = self.composition()
        m = sum(a * n for _, a, _, n in comp)
        return sum(a * a * n for _, a, _, n in comp) / m

    def kanaya_okayama_range_nm(self, e_kev: float) -> float:
        """Kanaya-Okayama electron range (nm)"""
        return 27.6 * self.mean_a() * e_kev ** 1.67 / (self.mean_z() ** 0.889 * self.density)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("builtin", None)
        return d


_BUILTIN = [
    # resists
    Material("PMMA", "C5H8O2", 1.19, 74.0, "poly(methyl methacrylate)"),
    Material("ZEP520", "C13H15ClO2", 1.11, 0.0, "ZEP520A (methyl chloroacrylate / alpha-methylstyrene)"),
    Material("CSAR62", "C13H15ClO2", 1.18, 0.0, "AR-P 6200 (same polymer family as ZEP)"),
    Material("HSQ", "H8Si8O12", 1.40, 0.0, "hydrogen silsesquioxane"),
    Material("PS", "C8H8", 1.05, 68.7, "polystyrene"),
    Material("SU8", "C87H118O16", 1.19, 0.0, "SU-8 epoxy"),
    Material("Resist_generic", "C5H8O2", 1.20, 74.0, "generic organic resist"),
    # semiconductors / substrates
    Material("Si", "Si", 2.329, 173.0, "silicon"),
    Material("Ge", "Ge", 5.323, 350.0, "germanium"),
    Material("GaAs", "GaAs", 5.32, 384.9, "gallium arsenide"),
    Material("InP", "InP", 4.81, 0.0, "indium phosphide"),
    Material("GaN", "GaN", 6.15, 0.0, "gallium nitride"),
    Material("SiC", "SiC", 3.21, 0.0, "silicon carbide"),
    Material("C_diamond", "C", 3.51, 81.0, "diamond"),
    Material("C_graphite", "C", 2.21, 78.0, "graphite"),
    # dielectrics
    Material("SiO2", "SiO2", 2.20, 139.2, "silicon dioxide (thermal / fused silica)"),
    Material("Quartz", "SiO2", 2.65, 139.2, "crystalline quartz"),
    Material("Si3N4", "Si3N4", 3.10, 0.0, "silicon nitride (LPCVD)"),
    Material("Al2O3", "Al2O3", 3.97, 145.2, "alumina / sapphire"),
    Material("HfO2", "HfO2", 9.68, 0.0, "hafnium oxide"),
    Material("TiO2", "TiO2", 4.23, 179.5, "titanium dioxide"),
    Material("Ta2O5", "Ta2O5", 8.20, 0.0, "tantalum pentoxide"),
    Material("ZrO2", "ZrO2", 5.68, 0.0, "zirconium dioxide"),
    Material("ITO", "In2O3", 7.14, 0.0, "indium tin oxide (approx. In2O3)"),
    Material("CaF2", "CaF2", 3.18, 166.0, "calcium fluoride"),
    Material("LiNbO3", "LiNbO3", 4.65, 0.0, "lithium niobate"),
    Material("MoSi2", "MoSi2", 6.26, 0.0, "molybdenum silicide"),
    Material("Glass_BK7", "SiO2", 2.51, 139.2, "borosilicate glass (approx. SiO2)"),
    # metals
    Material("Al", "Al", 2.699, 166.0, "aluminium"),
    Material("Ti", "Ti", 4.506, 233.0, "titanium"),
    Material("Cr", "Cr", 7.19, 257.0, "chromium"),
    Material("Ni", "Ni", 8.908, 311.0, "nickel"),
    Material("Cu", "Cu", 8.96, 322.0, "copper"),
    Material("Mo", "Mo", 10.28, 424.0, "molybdenum"),
    Material("Ag", "Ag", 10.49, 470.0, "silver"),
    Material("Ta", "Ta", 16.69, 718.0, "tantalum"),
    Material("W", "W", 19.25, 727.0, "tungsten"),
    Material("Pt", "Pt", 21.45, 790.0, "platinum"),
    Material("Au", "Au", 19.32, 790.0, "gold"),
    Material("Pd", "Pd", 12.02, 470.0, "palladium"),
    Material("Nb", "Nb", 8.57, 417.0, "niobium"),
    Material("NbN", "NbN", 8.47, 0.0, "niobium nitride"),
    Material("TiN", "TiN", 5.22, 0.0, "titanium nitride"),
    Material("Water", "H2O", 1.0, 75.0, "water"),
]
for _m in _BUILTIN:
    _m.builtin = True


def user_materials_path() -> str:
    """Location of the user's custom materials: %APPDATA%/openTracer on Windows,
    ~/.config/opentracer elsewhere (override with the OPENTRACER_HOME variable)."""
    base = os.environ.get("OPENTRACER_HOME")
    if not base:
        if os.name == "nt" and os.environ.get("APPDATA"):
            base = os.path.join(os.environ["APPDATA"], "openTracer")
        else:
            base = os.path.join(os.path.expanduser("~"), ".config", "opentracer")
    return os.path.join(base, "materials_user.json")


class MaterialLibrary:
    """Built-in materials plus user-defined ones stored in materials_user.json."""

    def __init__(self, path: str | None = None):
        self.path = path or user_materials_path()
        self.materials: dict[str, Material] = {m.name: m for m in _BUILTIN}
        self._load_user()

    def _load_user(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for d in json.load(f):
                    m = Material(d["name"], d["formula"], float(d["density"]),
                                 float(d.get("mean_excitation", 0.0)), d.get("description", ""))
                    m.composition()  # validate
                    self.materials[m.name] = m
        except Exception as exc:  # corrupt user file must not break the program
            print(f"Warning: could not read {self.path}: {exc}")

    def save_user(self):
        user = [m.to_dict() for m in self.materials.values() if not m.builtin]
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(user, f, indent=2)

    def names(self) -> list[str]:
        return list(self.materials)

    def get(self, name: str) -> Material:
        if name in self.materials:
            return self.materials[name]
        # case-insensitive fallback
        for k, m in self.materials.items():
            if k.lower() == name.lower():
                return m
        raise KeyError(f"Unknown material '{name}'")

    def add(self, m: Material):
        m.composition()
        if m.name in self.materials and self.materials[m.name].builtin:
            raise ValueError(f"'{m.name}' is a built-in material; choose another name")
        m.builtin = False
        self.materials[m.name] = m

    def remove(self, name: str):
        m = self.materials.get(name)
        if m is None or m.builtin:
            raise ValueError(f"Cannot remove built-in material '{name}'")
        del self.materials[name]
