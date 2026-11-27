# BeamHeat Calc v11 - script export (code cells; run top to bottom)

# # BeamHeat Calc v11: Beam and Heat Transfer Toolkit
#
# Python port of the BeamHeat Android app (Harpreet Singh, MIT license), upgraded for notebook use.
#
# **What's new in v11**
# - **2-D steady conduction (section 10a):** finite-difference solution on a rectangular grid with fixed edge temperatures, tested against the exact linear solution.
# - **Fatigue check (section 10b):** Goodman check for the beam's stress range under dead and live load, plus Miner's rule for a block of stress cycles. Uses stated assumptions for ultimate strength, endurance limit and S-N slope.
# - **PDF report (section 10c):** a multi-page PDF with the design summary, load combinations, fatigue results and the conduction map.
#
# **What's new in v10**
# - **Beam from a JSON file (section 9c):** describe a beam in a small JSON file instead of editing cells. The loader validates it and checks the result against the in-notebook calculation.
# - **HTML report:** writes a self-contained `beam_report.html` with inputs, the design summary and the load-combination table.
#
# **What's new in v9**
# - **Load combinations (section 9b):** dead and live loads with user-set factors. Each combination is solved and tabled, and a linearity self-test checks that the solver's superposition holds.
#
# **What's new in v8**
# - **Real self-test summary:** each self-test block now records its own pass, and the summary reads those records instead of listing fixed results. A block that did not run shows NOT RUN.
#
# **What's new in v7**
# - **Material screening (section 9):** the design report now runs for every material in the library, with PASS/FAIL and the governing check.
# - **Automatic self-test summary:** one table lists each check area and its status at the end of the self-tests.
# - **Figures exported:** every figure is also saved as a PNG in the `figures/` folder of the download.
#
# **What's new in v6**
# - **Bug fix:** the vibration and buckling section used the section catalogue before it was defined, so running top to bottom failed. The catalogue now lives in the setup for section 6b.
# - **Design report (section 9):** one-page summary per design (mass, self-weight, service and factored results, PASS/FAIL), with optional CSV export.
# - **Transient solver:** solves the implicit system directly rather than forming a matrix inverse (same results, faster and better conditioned).
# - **Outputs saved:** every static cell (tables and figures) is already rendered in this copy. The interactive slider cell needs `ipywidgets` and a live kernel.
#
# **What's new in v5**
# - **Extra engineering tools (section 6b):** natural frequencies and mode shapes, column buckling (Euler and Johnson), ULS/SLS limit-state checks with load factors and self-weight, SI and imperial summary, Dittus-Boelter and Churchill-Chu convection correlations.
# - **Pre-rendered:** this copy ships with all outputs and figures already saved, so it reads without running; re-run any cell to refresh.
#
# **Added in v4**
# - **3D diagrams:** beam rendered in 3D for any section (coloured by bending stress, deflection exaggerated), bending-stress surface, strength and deflection design-space surfaces, 3D material × section bars, insulated-pipe cutaway, fin temperature field, transient slab surface, 3D Pareto scatter.
# - **Chart gallery:** grouped / horizontal / stacked bars, donut, waterfall, stacked area, histogram, box, violin, scatter, bubble-style Pareto, tornado sensitivity, heat maps, contours, radar, dual-axis lines, Monte Carlo uncertainty.
# - **Comparison tables:** sections, materials (with overall ranking), wall insulation, heat-exchanger arrangements and heat-transfer modes, colour-scaled.
# - Materials now carry density.
#
# **Added in v3**
# - **General beam solver (finite element):** pins and fixed ends anywhere, continuous beams, overhangs, propped cantilevers, partial UDLs, point loads and applied moments, with reactions, shear/moment/deflection diagrams and a model sketch. Verified against closed-form and textbook cases.
# - **Heat:** transient 1-D slab conduction (implicit finite differences) compared with the lumped model, grey parallel-plate radiation, and heat exchanger effectiveness-NTU with sizing plots.
#
# **Added in v2**
# - **Beam:** any number of point loads, material library with yield strength, five section types (rectangle, circle, hollow rectangle, hollow circle, I-section), factor-of-safety and deflection-limit checks, beam sketch with loads and supports, annotated diagrams, and a "minimum depth" design helper.
# - **Heat:** wall conduction with convective films, multi-layer insulated pipe with critical-radius demo, straight fin (three tip conditions), and lumped-capacitance transient cooling with a Biot check.
# - Type hints, a larger self-test suite, and optional CSV export.
#
# Beam units: m, kN, kN/m, GPa, mm in; kN, kN·m, MPa, mm out.
#
# *Educational tool: elastic, small-deflection, prismatic beams with downward loads; steady-state 1-D heat transfer (except lumped cooling). Verify real designs with the applicable code and a qualified engineer.*

# ## 1. Setup

from __future__ import annotations
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import pi, log, sqrt, exp, sinh, cosh, tanh

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from IPython.display import display as show
except ImportError:
    show = print

plt.rcParams.update({"figure.figsize": (9, 3.4), "axes.grid": True, "grid.alpha": .3})

TESTS_PASSED = []   # filled by each self-test block that completes


# ## 2. Beam calculation core

# ---------- Materials ----------
@dataclass(frozen=True)
class Material:
    name: str
    youngs_gpa: float
    yield_mpa: float
    density_kg_m3: float = 7850.0

MATERIALS = {m.name: m for m in [
    Material("Steel A36", 200, 250, 7850),
    Material("Steel S355", 210, 355, 7850),
    Material("Stainless 304", 193, 215, 8000),
    Material("Aluminium 6061-T6", 69, 276, 2700),
    Material("Titanium Ti-6Al-4V", 114, 880, 4430),
]}

# ---------- Sections (inputs in mm, outputs in m / m^4) ----------
@dataclass(frozen=True)
class Rectangle:
    width_mm: float
    height_mm: float
    @property
    def inertia(self): return (self.width_mm/1e3) * (self.height_mm/1e3)**3 / 12
    @property
    def c(self): return self.height_mm / 2000

@dataclass(frozen=True)
class Circle:
    diameter_mm: float
    @property
    def inertia(self): return pi * (self.diameter_mm/1e3)**4 / 64
    @property
    def c(self): return self.diameter_mm / 2000

@dataclass(frozen=True)
class HollowRect:
    width_mm: float
    height_mm: float
    wall_mm: float
    @property
    def inertia(self):
        bi, hi = self.width_mm - 2*self.wall_mm, self.height_mm - 2*self.wall_mm
        return (self.width_mm*self.height_mm**3 - bi*hi**3) / 12 / 1e12
    @property
    def c(self): return self.height_mm / 2000

@dataclass(frozen=True)
class HollowCircle:
    diameter_mm: float
    wall_mm: float
    @property
    def inertia(self):
        d_in = self.diameter_mm - 2*self.wall_mm
        return pi * (self.diameter_mm**4 - d_in**4) / 64 / 1e12
    @property
    def c(self): return self.diameter_mm / 2000

@dataclass(frozen=True)
class ISection:
    flange_width_mm: float
    flange_thick_mm: float
    web_height_mm: float
    web_thick_mm: float
    @property
    def total_height_mm(self): return self.web_height_mm + 2*self.flange_thick_mm
    @property
    def inertia(self):
        bf, tw, hw, H = self.flange_width_mm, self.web_thick_mm, self.web_height_mm, self.total_height_mm
        return (bf*H**3 - (bf - tw)*hw**3) / 12 / 1e12
    @property
    def c(self): return self.total_height_mm / 2000

def _validate_section(s):
    if isinstance(s, Rectangle) and not (s.width_mm > 0 and s.height_mm > 0):
        raise ValueError("Section width and height must be greater than 0")
    if isinstance(s, Circle) and not s.diameter_mm > 0:
        raise ValueError("Diameter must be greater than 0")
    if isinstance(s, HollowRect) and not (s.width_mm > 0 and s.height_mm > 0 and 0 < s.wall_mm < min(s.width_mm, s.height_mm)/2):
        raise ValueError("Hollow rectangle: wall must be positive and less than half the smaller side")
    if isinstance(s, HollowCircle) and not (s.diameter_mm > 0 and 0 < s.wall_mm < s.diameter_mm/2):
        raise ValueError("Hollow circle: wall must be positive and less than the radius")
    if isinstance(s, ISection) and not (min(s.flange_width_mm, s.flange_thick_mm, s.web_height_mm, s.web_thick_mm) > 0
                                        and s.web_thick_mm < s.flange_width_mm):
        raise ValueError("I-section: dimensions must be positive and web thinner than flange width")

# ---------- Beam model ----------
@dataclass(frozen=True)
class BeamInput:
    support: str                       # 'simply_supported' or 'cantilever' (fixed at x=0, free at x=L)
    length_m: float
    material: Material
    section: object
    udl_kn_per_m: float = 0.0          # full-span uniform load
    point_loads: tuple = ()            # ((kN, position_m), ...)

@dataclass
class BeamResult:
    reaction_a_kn: float
    reaction_b_kn: float
    fixed_end_moment_knm: float
    max_shear_kn: float
    max_moment_knm: float
    max_deflection_mm: float
    max_stress_mpa: float
    factor_of_safety: float            # yield / max stress
    span_over_deflection: float        # L / max deflection (compare with 250, 360, 480 ...)
    x_m: np.ndarray
    shear_kn: np.ndarray
    moment_knm: np.ndarray             # sagging positive
    deflection_mm: np.ndarray          # downwards positive

def validate_beam(b: BeamInput):
    if b.support not in ("simply_supported", "cantilever"):
        raise ValueError("support must be 'simply_supported' or 'cantilever'")
    if b.length_m <= 0: raise ValueError("Span must be greater than 0")
    if b.material.youngs_gpa <= 0: raise ValueError("Young's modulus must be greater than 0")
    _validate_section(b.section)
    if b.udl_kn_per_m < 0 or any(p < 0 for p, _ in b.point_loads):
        raise ValueError("Loads must not be negative (they act downwards)")
    if b.udl_kn_per_m == 0 and not any(p > 0 for p, _ in b.point_loads):
        raise ValueError("Enter at least one load")
    if any(not 0 <= a <= b.length_m for _, a in b.point_loads):
        raise ValueError("Point load positions must be between 0 and the span")

def compute_beam(b: BeamInput, samples: int = 801) -> BeamResult:
    validate_beam(b)
    L = b.length_m
    w = b.udl_kn_per_m * 1e3                                   # N/m
    loads = [(p*1e3, a) for p, a in b.point_loads]             # (N, m)
    I = b.section.inertia
    EI = b.material.youngs_gpa * 1e9 * I
    cant = b.support == "cantilever"

    if cant:
        ra, rb = w*L + sum(p for p, _ in loads), 0.0
        m0 = w*L*L/2 + sum(p*a for p, a in loads)
    else:
        ra = w*L/2 + sum(p*(L - a)/L for p, a in loads)
        rb = w*L/2 + sum(p*a/L for p, a in loads)
        m0 = 0.0

    x = np.unique(np.concatenate([np.linspace(0, L, max(samples, 11)), [a for _, a in loads]]))
    shear = ra - w*x
    moment = ra*x - m0 - w*x**2/2
    if cant:
        defl = w*x**2*(6*L**2 - 4*L*x + x**2) / (24*EI)
    else:
        defl = w*x*(L**3 - 2*L*x**2 + x**3) / (24*EI)

    for p, a in loads:                                         # superposition of point loads
        after = x > a
        shear = shear - np.where(after, p, 0.0)
        moment = moment - np.where(after, p*(x - a), 0.0)
        if cant:
            defl = defl + np.where(~after, p*x**2*(3*a - x)/(6*EI), p*a**2*(3*x - a)/(6*EI))
        else:
            bb = L - a
            defl = defl + np.where(~after,
                                   p*bb*x*(L**2 - bb**2 - x**2)/(6*EI*L),
                                   p*a*(L - x)*(L**2 - a**2 - (L - x)**2)/(6*EI*L))

    max_m = np.abs(moment).max()
    stress = max_m * b.section.c / I / 1e6
    max_d = np.abs(defl).max()
    return BeamResult(
        ra/1e3, rb/1e3, m0/1e3, max(ra, rb)/1e3, max_m/1e3, max_d*1e3, stress,
        b.material.yield_mpa/stress if stress > 0 else math.inf,
        L/max_d if max_d > 0 else math.inf,
        x, shear/1e3, moment/1e3, defl*1e3)

def beam_table(res: BeamResult, beam_in: BeamInput, defl_limit: float = 360) -> pd.DataFrame:
    rows = {
        "Reaction A (kN)": res.reaction_a_kn,
        "Reaction B (kN)": res.reaction_b_kn,
        "Fixed-end moment (kN·m)": res.fixed_end_moment_knm,
        "Max shear (kN)": res.max_shear_kn,
        "Max moment (kN·m)": res.max_moment_knm,
        "Max deflection (mm)": res.max_deflection_mm,
        "Max bending stress (MPa)": res.max_stress_mpa,
        "Factor of safety (yield/stress)": res.factor_of_safety,
        f"L/deflection (limit L/{defl_limit:g})": res.span_over_deflection,
    }
    return pd.Series(rows).round(4).to_frame("Value")

def min_rect_height(beam_in: BeamInput, width_mm: float, fos_target: float = 1.5,
                    defl_limit: float = 360, h_max_mm: float = 1500, step_mm: float = 5):
    # Smallest rectangular depth (to the nearest step) meeting both the strength and deflection targets.
    for h in np.arange(step_mm, h_max_mm + step_mm, step_mm):
        r = compute_beam(replace(beam_in, section=Rectangle(width_mm, float(h))))
        if r.factor_of_safety >= fos_target and r.span_over_deflection >= defl_limit:
            return float(h)
    return None

# ## 3. Heat transfer core

SIGMA = 5.670374419e-8  # W/(m^2 K^4)

def _nodes(t_start, q, resistances):
    temps = [t_start]
    for r in resistances: temps.append(temps[-1] - q*r)
    return temps

def plane_wall(t_hot_c, t_cold_c, area_m2, layers):
    # layers: [(thickness_m, k), ...]; temperatures are the two face temperatures.
    if area_m2 <= 0: raise ValueError("Area must be greater than 0")
    if not layers: raise ValueError("Enter at least one layer thickness")
    if any(t <= 0 or k <= 0 for t, k in layers): raise ValueError("Thickness and conductivity must be greater than 0")
    res = [t/(k*area_m2) for t, k in layers]
    q = (t_hot_c - t_cold_c) / sum(res)
    return dict(Q=q, flux=q/area_m2, R_total=sum(res), temps=_nodes(t_hot_c, q, res), resistances=res)

def wall_with_films(t_fluid_hot_c, t_fluid_cold_c, area_m2, layers, h_hot, h_cold):
    # Wall between two fluids. Nodes: hot fluid, hot face, interfaces..., cold face, cold fluid.
    if area_m2 <= 0 or h_hot <= 0 or h_cold <= 0: raise ValueError("Area and film coefficients must be greater than 0")
    if not layers or any(t <= 0 or k <= 0 for t, k in layers): raise ValueError("Layers need positive thickness and conductivity")
    res = [1/(h_hot*area_m2)] + [t/(k*area_m2) for t, k in layers] + [1/(h_cold*area_m2)]
    q = (t_fluid_hot_c - t_fluid_cold_c) / sum(res)
    return dict(Q=q, flux=q/area_m2, R_total=sum(res), U=1/(sum(res)*area_m2),
                temps=_nodes(t_fluid_hot_c, q, res), resistances=res)

def cylinder(t_in_c, t_out_c, k, length_m, r1_m, r2_m):
    if k <= 0 or length_m <= 0: raise ValueError("Conductivity and length must be greater than 0")
    if not (r1_m > 0 and r2_m > r1_m): raise ValueError("Outer radius must be larger than inner radius")
    return 2*pi*k*length_m*(t_in_c - t_out_c)/log(r2_m/r1_m)

def insulated_pipe(t_fluid_c, t_ambient_c, length_m, r_inner_m, layers, h_in, h_out):
    # Concentric layers from the pipe bore outward: [(thickness_m, k), ...]. Returns Q, radii, temperature nodes.
    if length_m <= 0 or r_inner_m <= 0 or h_in <= 0 or h_out <= 0: raise ValueError("Length, radius and h must be greater than 0")
    if any(t <= 0 or k <= 0 for t, k in layers): raise ValueError("Layers need positive thickness and conductivity")
    radii = [r_inner_m]
    for t, _ in layers: radii.append(radii[-1] + t)
    res = [1/(h_in*2*pi*radii[0]*length_m)]
    res += [log(radii[i+1]/radii[i])/(2*pi*k*length_m) for i, (_, k) in enumerate(layers)]
    res += [1/(h_out*2*pi*radii[-1]*length_m)]
    q = (t_fluid_c - t_ambient_c) / sum(res)
    return dict(Q=q, per_m=q/length_m, R_total=sum(res), radii=radii, temps=_nodes(t_fluid_c, q, res))

def critical_radius(k_insulation, h_out):
    # Cylinder: insulating below this outer radius INCREASES heat loss.
    return k_insulation / h_out

def convection(h, area_m2, t_surface_c, t_fluid_c):
    if h <= 0 or area_m2 <= 0: raise ValueError("h and area must be greater than 0")
    return h*area_m2*(t_surface_c - t_fluid_c)

def radiation(emissivity, area_m2, t_surface_c, t_surround_c):
    if not 0 <= emissivity <= 1: raise ValueError("Emissivity must be between 0 and 1")
    if area_m2 <= 0: raise ValueError("Area must be greater than 0")
    ts, tsur = t_surface_c + 273.15, t_surround_c + 273.15
    if ts <= 0 or tsur <= 0: raise ValueError("Temperature is below absolute zero")
    return emissivity*SIGMA*area_m2*(ts**4 - tsur**4)

def rect_fin(h, k, width_m, thickness_m, length_m, t_base_c, t_fluid_c, tip="convective"):
    # Straight rectangular fin. tip: 'convective', 'adiabatic' or 'infinite'.
    if min(h, k, width_m, thickness_m, length_m) <= 0: raise ValueError("All fin inputs must be greater than 0")
    if tip not in ("convective", "adiabatic", "infinite"): raise ValueError("tip must be convective, adiabatic or infinite")
    P, Ac = 2*(width_m + thickness_m), width_m*thickness_m
    m = sqrt(h*P/(k*Ac))
    M = sqrt(h*P*k*Ac) * (t_base_c - t_fluid_c)
    mL, hk = m*length_m, h/(m*k)
    q = {"infinite": M,
         "adiabatic": M*tanh(mL),
         "convective": M*(sinh(mL) + hk*cosh(mL))/(cosh(mL) + hk*sinh(mL))}[tip]
    area_s = P*length_m + (Ac if tip == "convective" else 0.0)      # wetted area (tip included when it convects)
    q_max = h*area_s*(t_base_c - t_fluid_c)
    return dict(Q=q, efficiency=q/q_max, m=m, mL=mL)

def lumped_cooling(rho, c, volume_m3, area_m2, h, k_solid, t_init_c, t_fluid_c, times_s):
    # T(t) = Tinf + (Ti - Tinf) exp(-t/tau); valid when Biot < ~0.1.
    if min(rho, c, volume_m3, area_m2, h, k_solid) <= 0: raise ValueError("All inputs must be greater than 0")
    tau = rho*volume_m3*c/(h*area_m2)
    bi = h*(volume_m3/area_m2)/k_solid
    t = np.asarray(times_s, dtype=float)
    return dict(tau=tau, biot=bi, valid=bi < 0.1, T=t_fluid_c + (t_init_c - t_fluid_c)*np.exp(-t/tau))

# ## 4. Self-tests
# Textbook closed-form checks, superposition and input validation. The notebook stops here if any check fails.

def close(a, b, rel=1e-9, abs_=1e-12):
    assert math.isclose(a, b, rel_tol=rel, abs_tol=abs_), f"{a} != {b}"

@contextmanager
def raises_value_error():
    try:
        yield
    except ValueError:
        return
    raise AssertionError("expected ValueError")

TEST_MAT = Material("test", 200, 250)
sec = Rectangle(100, 200)
EI = 200e9 * (0.1*0.2**3/12)
def beam(support, L, w, loads):
    return compute_beam(BeamInput(support, L, TEST_MAT, sec, w, tuple(loads)))

# Simply supported UDL: 5wL^4/384EI, wL^2/8
r = beam("simply_supported", 5, 10, [])
close(r.reaction_a_kn, 25); close(r.reaction_b_kn, 25); close(r.max_moment_knm, 31.25)
close(r.max_deflection_mm, 5*10e3*5**4/(384*EI)*1e3, rel=1e-6)
close(r.max_stress_mpa, 46.875, abs_=1e-3)
close(r.factor_of_safety, 250/46.875, rel=1e-6)

# Simply supported centre point load: PL^3/48EI, PL/4
r = beam("simply_supported", 4, 0, [(20, 2)])
close(r.reaction_a_kn, 10); close(r.max_moment_knm, 20)
close(r.max_deflection_mm, 20e3*4**3/(48*EI)*1e3, rel=1e-6)

# Cantilever tip load PL^3/3EI, UDL wL^4/8EI
r = beam("cantilever", 2, 0, [(5, 2)])
close(r.reaction_a_kn, 5); close(r.fixed_end_moment_knm, 10); close(r.max_moment_knm, 10)
close(r.max_deflection_mm, 5e3*2**3/(3*EI)*1e3, rel=1e-6)
r = beam("cantilever", 3, 8, [])
close(r.max_moment_knm, 36); close(r.max_deflection_mm, 8e3*3**4/(8*EI)*1e3, rel=1e-6)

# Superposition (UDL + two point loads) and equilibrium
both = beam("simply_supported", 6, 5, [(12, 3), (8, 1.5)])
parts = [beam("simply_supported", 6, 5, []), beam("simply_supported", 6, 0, [(12, 3)]), beam("simply_supported", 6, 0, [(8, 1.5)])]
summed = sum(np.interp(both.x_m, p.x_m, p.deflection_mm) for p in parts)   # compare whole curves, not just maxima
assert np.allclose(both.deflection_mm, summed, rtol=1e-4, atol=1e-9)
close(both.reaction_a_kn + both.reaction_b_kn, 5*6 + 12 + 8)
close(both.moment_knm[0], 0, abs_=1e-9); close(both.moment_knm[-1], 0, abs_=1e-6)
sym = beam("simply_supported", 6, 0, [(10, 2), (10, 4)])            # symmetric pair
close(sym.reaction_a_kn, 10); close(sym.max_moment_knm, 20)

# Sections (a wall almost filling the section must reproduce the solid one)
close(Circle(100).inertia, pi*0.1**4/64)
close(HollowCircle(100, 49.999999).inertia, Circle(100).inertia, rel=1e-6)
close(HollowRect(100, 200, 49.999999).inertia, Rectangle(100, 200).inertia, rel=1e-6)
close(ISection(100, 10, 180, 8).inertia, (0.1*0.2**3 - 0.092*0.18**3)/12)

# Library + design helper: 10 kN/m on 4 m, 100 mm wide steel S355 beam
bi = BeamInput("simply_supported", 4, MATERIALS["Steel S355"], Rectangle(100, 100), 10, ())
h = min_rect_height(bi, 100)
ok = compute_beam(replace(bi, section=Rectangle(100, h)))
assert ok.factor_of_safety >= 1.5 and ok.span_over_deflection >= 360

# Validation
for bad in [lambda: beam("simply_supported", 0, 10, []), lambda: beam("simply_supported", 5, 0, []),
            lambda: beam("simply_supported", 5, 0, [(10, 9)]), lambda: beam("fixed", 5, 10, []),
            lambda: compute_beam(BeamInput("cantilever", 2, TEST_MAT, HollowCircle(50, 30), 5, ()))]:
    with raises_value_error(): bad()

# Heat
w = plane_wall(100, 20, 2, [(0.2, 0.5)])
close(w["R_total"], 0.2); close(w["Q"], 400); close(w["flux"], 200)
close(plane_wall(100, 0, 1, [(0.1, 1), (0.2, 2)])["temps"][1], 50)
f = wall_with_films(80, 20, 2, [(0.2, 0.5)], 10, 20)
close(f["R_total"], 1/20 + 0.2 + 1/40); close(f["U"]*1, 1/f["R_total"]/2)
close(f["temps"][-1], 20)
close(cylinder(150, 30, 45, 10, 0.025, 0.030), 2*pi*45*10*120/log(0.030/0.025))
ip = insulated_pipe(100, 20, 5, 0.02, [(0.01, 0.5)], 1e12, 1e12)          # films negligible
close(ip["Q"], cylinder(100, 20, 0.5, 5, 0.02, 0.03), rel=1e-6)
close(critical_radius(0.17, 10), 0.017)
close(convection(25, 2, 80, 20), 3000)
close(radiation(1, 1, 100, 0), SIGMA*(373.15**4 - 273.15**4)); close(radiation(0.8, 1, 25, 25), 0, abs_=1e-9)
fin_inf = rect_fin(25, 200, 0.1, 0.005, 5.0, 100, 25, "infinite")
fin_long = rect_fin(25, 200, 0.1, 0.005, 5.0, 100, 25, "convective")
close(fin_long["Q"], fin_inf["Q"], rel=1e-6)
a = rect_fin(25, 200, 0.1, 0.005, 0.05, 100, 25, "adiabatic")
assert 0 < a["efficiency"] <= 1
lc = lumped_cooling(7800, 480, 1e-5, 1e-3, 50, 45, 200, 20, [0, 1e9])
tau_ball = 7800*1e-5*480/(50*1e-3)
close(lumped_cooling(7800, 480, 1e-5, 1e-3, 50, 45, 200, 20, [tau_ball])["T"][0], 20 + 180/math.e)
close(lc["T"][0], 200); close(lc["T"][1], 20, abs_=1e-6)
with raises_value_error(): convection(0, 1, 10, 5)
with raises_value_error(): radiation(1.5, 1, 10, 5)
with raises_value_error(): cylinder(100, 20, 40, 1, 0.03, 0.02)
with raises_value_error(): plane_wall(100, 20, 1, [])
with raises_value_error(): rect_fin(25, 200, 0.1, 0.005, 0.05, 100, 25, "free")
TESTS_PASSED.append("Beam closed form")
print("All checks passed.")

# ## 5. Beam calculator
# Edit the inputs and re-run the cells below. Add as many point loads as you like as `(kN, position_m)` pairs.

beam_in = BeamInput(
    support="simply_supported",                 # or "cantilever"
    length_m=6.0,
    material=MATERIALS["Steel S355"],
    section=Rectangle(150, 300),                # also: Circle(d), HollowRect(b, h, t), HollowCircle(D, t), ISection(bf, tf, hw, tw)
    udl_kn_per_m=10,
    point_loads=((25, 2.5), (15, 4.5)),
)
DEFL_LIMIT = 360                                # serviceability limit L/360
res = compute_beam(beam_in)
beam_table(res, beam_in, DEFL_LIMIT)

print("Strength check   :", "PASS" if res.factor_of_safety >= 1.5 else "FAIL", f"(FoS {res.factor_of_safety:.2f}, target 1.5)")
print("Deflection check :", "PASS" if res.span_over_deflection >= DEFL_LIMIT else "FAIL",
      f"(L/{res.span_over_deflection:.0f}, limit L/{DEFL_LIMIT})")

def sketch_beam(b: BeamInput):
    L = b.length_m
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.plot([0, L], [0, 0], lw=7, color="#444", solid_capstyle="butt")
    if b.support == "cantilever":
        ax.add_patch(plt.Rectangle((-0.04*L, -0.45), 0.04*L, 0.9, hatch="////", fill=False))
    else:
        ax.plot([0], [-0.14], "^", ms=15, color="k")
        ax.plot([L], [-0.14], "o", ms=12, mfc="white", mec="k")
    if b.udl_kn_per_m > 0:
        for xi in np.linspace(0, L, 16):
            ax.annotate("", xy=(xi, 0.1), xytext=(xi, 0.45), arrowprops=dict(arrowstyle="-|>", color="tab:blue"))
        ax.plot([0, L], [0.45, 0.45], color="tab:blue")
        ax.text(L/2, 0.52, f"{b.udl_kn_per_m:g} kN/m", ha="center", color="tab:blue")
    for p, a in b.point_loads:
        ax.annotate("", xy=(a, 0.1), xytext=(a, 1.0), arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=2))
        ax.text(a, 1.06, f"{p:g} kN", ha="center", color="tab:red")
    ax.annotate("", xy=(L, -0.55), xytext=(0, -0.55), arrowprops=dict(arrowstyle="<->"))
    ax.text(L/2, -0.8, f"L = {L:g} m", ha="center")
    ax.set_xlim(-0.08*L, 1.04*L); ax.set_ylim(-0.95, 1.4); ax.axis("off"); ax.grid(False)
    plt.show()

def plot_beam(res: BeamResult, beam_in: BeamInput):
    fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    x = res.x_m
    ax[0].plot(x, res.shear_kn, color="tab:blue");  ax[0].fill_between(x, res.shear_kn, alpha=.15, color="tab:blue")
    ax[0].set_ylabel("Shear V (kN)")
    ax[1].plot(x, res.moment_knm, color="tab:red"); ax[1].fill_between(x, res.moment_knm, alpha=.15, color="tab:red")
    ax[1].set_ylabel("Moment M (kN·m)")
    i = np.argmax(np.abs(res.moment_knm)); ax[1].plot(x[i], res.moment_knm[i], "ko")
    ax[1].annotate(f"{res.moment_knm[i]:.1f} kN·m @ {x[i]:.2f} m", (x[i], res.moment_knm[i]), textcoords="offset points", xytext=(8, 8))
    ax[2].plot(x, res.deflection_mm, color="tab:green"); ax[2].invert_yaxis()
    j = np.argmax(np.abs(res.deflection_mm)); ax[2].plot(x[j], res.deflection_mm[j], "ko")
    ax[2].annotate(f"{res.deflection_mm[j]:.2f} mm @ {x[j]:.2f} m", (x[j], res.deflection_mm[j]), textcoords="offset points", xytext=(8, -14))
    ax[2].set_ylabel("Deflection (mm, down)"); ax[2].set_xlabel("x (m)")
    for a_ in ax:
        a_.axhline(0, color="k", lw=.8)
        for _, pos in beam_in.point_loads: a_.axvline(pos, color="gray", ls="--", lw=.8)
    fig.tight_layout(); plt.show()

sketch_beam(beam_in)
plot_beam(res, beam_in)

# ### Design helper: minimum rectangular depth
# For the loading above and a chosen width, find the smallest depth meeting the factor-of-safety and deflection targets.

width = 150
h_req = min_rect_height(beam_in, width_mm=width, fos_target=1.5, defl_limit=DEFL_LIMIT)
print(f"Minimum depth for {width} mm wide section: {h_req:g} mm" if h_req else "No depth up to 1500 mm satisfies the targets.")

hs = np.arange(100, 601, 10)
rs = [compute_beam(replace(beam_in, section=Rectangle(width, float(h)))) for h in hs]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(hs, [r.factor_of_safety for r in rs]); ax[0].axhline(1.5, color="r", ls="--"); ax[0].set_xlabel("Depth (mm)"); ax[0].set_ylabel("Factor of safety")
ax[1].plot(hs, [r.span_over_deflection for r in rs]); ax[1].axhline(DEFL_LIMIT, color="r", ls="--"); ax[1].set_xlabel("Depth (mm)"); ax[1].set_ylabel("L / deflection")
fig.tight_layout(); plt.show()

# ### Compare sections and materials
# Same loading, same material, roughly comparable steel area: deflection depends strongly on how the material is distributed.

candidates = {
    "Rect 100x200": Rectangle(100, 200),
    "Circle d=160": Circle(160),
    "Hollow rect 100x200x6": HollowRect(100, 200, 6),
    "I-section 100/10/180/6": ISection(100, 10, 180, 6),
}
rows = []
for name, s in candidates.items():
    r = compute_beam(replace(beam_in, section=s))
    area_cm2 = {Rectangle: lambda s: s.width_mm*s.height_mm, Circle: lambda s: pi*s.diameter_mm**2/4,
                HollowRect: lambda s: s.width_mm*s.height_mm - (s.width_mm-2*s.wall_mm)*(s.height_mm-2*s.wall_mm),
                ISection: lambda s: 2*s.flange_width_mm*s.flange_thick_mm + s.web_height_mm*s.web_thick_mm}[type(s)](s)/100
    rows.append({"Section": name, "Area (cm²)": area_cm2, "Max stress (MPa)": r.max_stress_mpa,
                 "Deflection (mm)": r.max_deflection_mm, "FoS": r.factor_of_safety})
pd.DataFrame(rows).set_index("Section").round(2)

rows = [{"Material": m.name, "Deflection (mm)": compute_beam(replace(beam_in, material=m)).max_deflection_mm,
         "FoS": compute_beam(replace(beam_in, material=m)).factor_of_safety} for m in MATERIALS.values()]
pd.DataFrame(rows).set_index("Material").round(2)

# ### Export and interactive version (both optional)

EXPORT = False
if EXPORT:
    pd.DataFrame({"x_m": res.x_m, "shear_kN": res.shear_kn, "moment_kNm": res.moment_knm,
                  "deflection_mm": res.deflection_mm}).to_csv("beam_results.csv", index=False)
    print("Wrote beam_results.csv")

try:
    import ipywidgets as W
    from IPython.display import display

    def _run(support, L, material, w, P1, a1, P2, a2):
        try:
            loads = tuple((p, min(a, L)) for p, a in ((P1, a1), (P2, a2)) if p > 0)
            bi = BeamInput(support, L, MATERIALS[material], beam_in.section, w, loads)
            r_ = compute_beam(bi)
            print(f"RA={r_.reaction_a_kn:.2f} kN  RB={r_.reaction_b_kn:.2f} kN  Mmax={r_.max_moment_knm:.2f} kN·m  "
                  f"ymax={r_.max_deflection_mm:.3f} mm  sigma={r_.max_stress_mpa:.1f} MPa  FoS={r_.factor_of_safety:.2f}")
            plot_beam(r_, bi)
        except ValueError as e:
            print("Input error:", e)

    display(W.interactive(
        _run, support=["simply_supported", "cantilever"],
        L=W.FloatSlider(value=6, min=.5, max=20, step=.1), material=list(MATERIALS),
        w=W.FloatSlider(value=10, min=0, max=100, step=.5),
        P1=W.FloatSlider(value=25, min=0, max=200, step=.5), a1=W.FloatSlider(value=2.5, min=0, max=20, step=.1),
        P2=W.FloatSlider(value=0, min=0, max=200, step=.5), a2=W.FloatSlider(value=4.5, min=0, max=20, step=.1)))
except ImportError:
    print("ipywidgets not installed; use the cells above instead.")

# ## 5b. General beam solver
# The closed-form calculator above handles two support cases. This section adds a finite-element Euler-Bernoulli solver for **any arrangement of supports**: pins and fixed ends anywhere, continuous beams, overhangs, propped cantilevers. Loads can be partial UDLs, point loads and applied moments. It is checked against the closed-form results and standard textbook cases.
#
# Sign conventions: loads act downwards; applied moments are **clockwise positive**; reactions are upward positive; bending moment is sagging positive.

@dataclass(frozen=True)
class BeamModel:
    length_m: float
    material: Material
    section: object
    supports: tuple                  # ((x_m, 'pin' | 'fixed'), ...)
    udls: tuple = ()                 # ((x_start_m, x_end_m, kN/m), ...)
    point_loads: tuple = ()          # ((x_m, kN), ...)
    moments: tuple = ()              # ((x_m, kN·m clockwise), ...)

@dataclass
class GeneralResult:
    supports: list                   # [(x_m, kind, vertical reaction kN, moment reaction kN·m ccw on beam)]
    max_shear_kn: float
    max_moment_knm: float
    max_deflection_mm: float
    max_stress_mpa: float
    factor_of_safety: float
    span_over_deflection: float
    x_m: np.ndarray
    shear_left: np.ndarray           # just left / just right of each node (they differ at point loads and supports)
    shear_right: np.ndarray
    moment_left: np.ndarray
    moment_right: np.ndarray
    deflection_mm: np.ndarray        # downwards positive

def validate_model(m: BeamModel):
    L = m.length_m
    if L <= 0: raise ValueError("Span must be greater than 0")
    if m.material.youngs_gpa <= 0: raise ValueError("Young's modulus must be greater than 0")
    _validate_section(m.section)
    if not m.supports: raise ValueError("Add at least one support")
    if any(kind not in ("pin", "fixed") for _, kind in m.supports): raise ValueError("Support type must be 'pin' or 'fixed'")
    if any(not 0 <= x <= L for x, _ in m.supports): raise ValueError("Supports must lie on the beam")
    if len({x for x, _ in m.supports}) != len(m.supports): raise ValueError("Two supports at the same position")
    if not (any(k == "fixed" for _, k in m.supports) or len(m.supports) >= 2):
        raise ValueError("Unstable beam: use a fixed support or at least two supports")
    if any(not (0 <= a < b <= L) or w < 0 for a, b, w in m.udls): raise ValueError("UDL needs 0 <= start < end <= span and w >= 0")
    if any(not 0 <= x <= L or p < 0 for x, p in m.point_loads): raise ValueError("Point loads must be on the beam and downwards (>= 0)")
    if any(not 0 <= x <= L for x, _ in m.moments): raise ValueError("Applied moments must be on the beam")
    if not (any(w > 0 for *_, w in m.udls) or any(p > 0 for _, p in m.point_loads) or any(mo != 0 for _, mo in m.moments)):
        raise ValueError("Enter at least one load")

def solve_beam_model(m: BeamModel, target_elements: int = 240) -> GeneralResult:
    validate_model(m)
    L = m.length_m
    I, EI = m.section.inertia, m.material.youngs_gpa*1e9*m.section.inertia

    # Mesh: a node at every support, load and UDL end; remaining length split evenly.
    bp = sorted({0.0, L, *(x for x, _ in m.supports), *(x for x, _ in m.point_loads), *(x for x, _ in m.moments),
                 *(a for a, _, _ in m.udls), *(b for _, b, _ in m.udls)})
    xs = [bp[0]]
    for a, b in zip(bp[:-1], bp[1:]):
        n = max(2, math.ceil(target_elements*(b - a)/L))
        xs.extend(np.linspace(a, b, n + 1)[1:])
    x = np.array(xs)
    nn = len(x)
    node = lambda pos: int(np.argmin(np.abs(x - pos)))

    K = np.zeros((2*nn, 2*nn)); F = np.zeros(2*nn)
    for e in range(nn - 1):
        l = x[e+1] - x[e]
        ke = EI/l**3 * np.array([[12, 6*l, -12, 6*l], [6*l, 4*l*l, -6*l, 2*l*l],
                                  [-12, -6*l, 12, -6*l], [6*l, 2*l*l, -6*l, 4*l*l]])
        d = slice(2*e, 2*e + 4)
        K[d, d] += ke
        xc = (x[e] + x[e+1])/2
        for a, b, w in m.udls:
            if a < xc < b:
                F[d] += -w*1e3 * np.array([l/2, l*l/12, l/2, -l*l/12])
    for pos, p in m.point_loads: F[2*node(pos)] -= p*1e3
    for pos, mo in m.moments:    F[2*node(pos) + 1] -= mo*1e3      # clockwise positive -> counter-clockwise dof negative

    fixed_dofs = []
    for pos, kind in m.supports:
        i = node(pos)
        fixed_dofs += [2*i] + ([2*i + 1] if kind == "fixed" else [])
    free = np.setdiff1d(np.arange(2*nn), fixed_dofs)
    u = np.zeros(2*nn)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    react = K @ u - F

    sup_out, ups, couples = [], [], [(pos, mo*1e3) for pos, mo in m.moments]
    for pos, kind in m.supports:
        i = node(pos)
        rw = react[2*i]
        rm = react[2*i + 1] if kind == "fixed" else 0.0
        sup_out.append((pos, kind, rw/1e3, rm/1e3))
        ups.append((pos, rw))
        if kind == "fixed": couples.append((pos, -rm))                 # ccw reaction = negative clockwise couple

    def statics(strict):
        V, Mo = np.zeros_like(x), np.zeros_like(x)
        for pos, r in ups + [(a, -p*1e3) for a, p in m.point_loads]:
            mask = (x > pos) if strict else (x >= pos)
            V += np.where(mask, r, 0.0); Mo += np.where(mask, r*(x - pos), 0.0)
        for a, b, w in m.udls:
            c = np.clip(x, a, b)
            V -= w*1e3*(c - a); Mo -= w*1e3*(c - a)*(x - (a + c)/2)
        for pos, cw in couples:
            Mo += np.where((x > pos) if strict else (x >= pos), cw, 0.0)
        return V, Mo
    vl, ml = statics(True)
    vr, mr = statics(False)

    max_m = max(np.abs(ml).max(), np.abs(mr).max())
    stress = max_m*m.section.c/I/1e6
    defl = -u[0::2]*1e3
    max_d = np.abs(defl).max()
    return GeneralResult(
        sup_out, max(np.abs(vl).max(), np.abs(vr).max())/1e3, max_m/1e3, max_d, stress,
        m.material.yield_mpa/stress if stress > 0 else math.inf, L*1e3/max_d if max_d > 0 else math.inf,
        x, vl/1e3, vr/1e3, ml/1e3, mr/1e3, defl)

# Checks against closed-form and textbook results
S, E_ = Rectangle(100, 200), 200e9
EI_ = E_*(0.1*0.2**3/12)
mk = lambda L, sup, **kw: BeamModel(L, TEST_MAT, S, tuple(sup), **kw)
rx = lambda r: {round(s[0], 6): s for s in r.supports}

# Simply supported UDL
r = solve_beam_model(mk(5, [(0, "pin"), (5, "pin")], udls=((0, 5, 10),)))
close(r.supports[0][2], 25, rel=1e-6); close(r.max_moment_knm, 31.25, rel=1e-6)
close(r.max_deflection_mm, 5*10e3*5**4/(384*EI_)*1e3, rel=1e-4)

# Cantilever tip load
r = solve_beam_model(mk(2, [(0, "fixed")], point_loads=((2, 5),)))
close(r.supports[0][2], 5, rel=1e-6); close(abs(r.supports[0][3]), 10, rel=1e-6)
close(r.max_deflection_mm, 5e3*2**3/(3*EI_)*1e3, rel=1e-6)

# Fixed-fixed UDL: R = wL/2, |M_end| = wL^2/12, delta = wL^4/384EI
r = solve_beam_model(mk(4, [(0, "fixed"), (4, "fixed")], udls=((0, 4, 12),)))
close(r.supports[0][2], 24, rel=1e-6); close(abs(r.supports[0][3]), 12*16/12, rel=1e-6)
close(r.max_deflection_mm, 12e3*4**4/(384*EI_)*1e3, rel=1e-4)

# Propped cantilever UDL: R_prop = 3wL/8, R_fixed = 5wL/8
r = solve_beam_model(mk(4, [(0, "fixed"), (4, "pin")], udls=((0, 4, 8),)))
close(r.supports[1][2], 3*8*4/8, rel=1e-6); close(r.supports[0][2], 5*8*4/8, rel=1e-6)

# Two equal spans, UDL: ends 3wL/8, middle 5wL/4, hogging M = wL^2/8
r = solve_beam_model(mk(8, [(0, "pin"), (4, "pin"), (8, "pin")], udls=((0, 8, 10),)))
close(r.supports[0][2], 3*10*4/8, rel=1e-6); close(r.supports[1][2], 5*10*4/4, rel=1e-6)
close(r.max_moment_knm, 10*16/8, rel=1e-3)

# Overhang: pins at 0 and 4, load at tip x = 6 -> R_B = 15 up, R_A = 5 down
r = solve_beam_model(mk(6, [(0, "pin"), (4, "pin")], point_loads=((6, 10),)))
close(r.supports[1][2], 15, rel=1e-6); close(r.supports[0][2], -5, rel=1e-6)

# Clockwise couple at midspan: R_A = -M/L, R_B = +M/L
r = solve_beam_model(mk(6, [(0, "pin"), (6, "pin")], moments=((3, 12),)))
close(r.supports[0][2], -2, rel=1e-6); close(r.supports[1][2], 2, rel=1e-6)

# Agreement with the closed-form calculator for UDL + two point loads
cf = compute_beam(BeamInput("simply_supported", 6, TEST_MAT, S, 5, ((12, 3), (8, 1.5))))
g = solve_beam_model(mk(6, [(0, "pin"), (6, "pin")], udls=((0, 6, 5),), point_loads=((3, 12), (1.5, 8))))
close(g.supports[0][2], cf.reaction_a_kn, rel=1e-6); close(g.max_moment_knm, cf.max_moment_knm, rel=1e-3)
close(g.max_deflection_mm, cf.max_deflection_mm, rel=1e-3)

# Validation
for bad in [lambda: mk(5, [(2, "pin")], udls=((0, 5, 1),)), lambda: mk(5, [(0, "roller"), (5, "pin")], udls=((0, 5, 1),)),
            lambda: mk(5, [(0, "pin"), (0, "pin")], udls=((0, 5, 1),)), lambda: mk(5, [(0, "pin"), (5, "pin")]),
            lambda: mk(5, [(0, "pin"), (5, "pin")], point_loads=((7, 1),))]:
    with raises_value_error(): solve_beam_model(bad())
TESTS_PASSED.append("General beam solver")
print("General solver checks passed.")

def sketch_model(m: BeamModel):
    L = m.length_m
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot([0, L], [0, 0], lw=7, color="#444", solid_capstyle="butt")
    for xs_, kind in m.supports:
        if kind == "fixed": ax.add_patch(plt.Rectangle((xs_ - 0.012*L, -0.45), 0.024*L, 0.9, hatch="////", fill=False))
        else: ax.plot([xs_], [-0.14], "^", ms=15, color="k")
    for a, b, w in m.udls:
        for xi in np.linspace(a, b, max(3, int(16*(b - a)/L))):
            ax.annotate("", xy=(xi, 0.1), xytext=(xi, 0.45), arrowprops=dict(arrowstyle="-|>", color="tab:blue"))
        ax.plot([a, b], [0.45, 0.45], color="tab:blue"); ax.text((a + b)/2, 0.52, f"{w:g} kN/m", ha="center", color="tab:blue")
    for a, p in m.point_loads:
        ax.annotate("", xy=(a, 0.1), xytext=(a, 1.0), arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=2))
        ax.text(a, 1.06, f"{p:g} kN", ha="center", color="tab:red")
    for a, mo in m.moments:
        ax.text(a, 0.55, f"{'↻' if mo > 0 else '↺'} {abs(mo):g} kN·m", ha="center", fontsize=12, color="tab:purple")
    ax.set_xlim(-0.05*L, 1.04*L); ax.set_ylim(-0.7, 1.4); ax.axis("off"); ax.grid(False)
    plt.show()

def plot_model(res: GeneralResult, m: BeamModel):
    x2 = np.repeat(res.x_m, 2)
    V2 = np.column_stack([res.shear_left, res.shear_right]).ravel()
    M2 = np.column_stack([res.moment_left, res.moment_right]).ravel()
    fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    ax[0].plot(x2, V2, color="tab:blue"); ax[0].fill_between(x2, V2, alpha=.15, color="tab:blue"); ax[0].set_ylabel("Shear V (kN)")
    ax[1].plot(x2, M2, color="tab:red"); ax[1].fill_between(x2, M2, alpha=.15, color="tab:red"); ax[1].set_ylabel("Moment M (kN·m)")
    i = np.argmax(np.abs(M2)); ax[1].plot(x2[i], M2[i], "ko")
    ax[1].annotate(f"{M2[i]:.1f} kN·m @ {x2[i]:.2f} m", (x2[i], M2[i]), textcoords="offset points", xytext=(8, 8))
    ax[2].plot(res.x_m, res.deflection_mm, color="tab:green"); ax[2].invert_yaxis()
    j = np.argmax(np.abs(res.deflection_mm)); ax[2].plot(res.x_m[j], res.deflection_mm[j], "ko")
    ax[2].annotate(f"{res.deflection_mm[j]:.2f} mm @ {res.x_m[j]:.2f} m", (res.x_m[j], res.deflection_mm[j]), textcoords="offset points", xytext=(8, -14))
    ax[2].set_ylabel("Deflection (mm, down)"); ax[2].set_xlabel("x (m)")
    for a_ in ax:
        a_.axhline(0, color="k", lw=.8)
        for xs_, _ in m.supports: a_.axvline(xs_, color="gray", ls=":", lw=.8)
    fig.tight_layout(); plt.show()

def model_table(res: GeneralResult) -> pd.DataFrame:
    rows = [{"Item": f"Support at x = {x:g} m ({kind})", "Vertical reaction (kN)": rv, "Moment reaction (kN·m)": rm if kind == "fixed" else None}
            for x, kind, rv, rm in res.supports]
    rows += [{"Item": "Max shear (kN)", "Vertical reaction (kN)": res.max_shear_kn},
             {"Item": "Max moment (kN·m)", "Vertical reaction (kN)": res.max_moment_knm},
             {"Item": "Max deflection (mm)", "Vertical reaction (kN)": res.max_deflection_mm},
             {"Item": "Max bending stress (MPa)", "Vertical reaction (kN)": res.max_stress_mpa},
             {"Item": "Factor of safety", "Vertical reaction (kN)": res.factor_of_safety}]
    return pd.DataFrame(rows).set_index("Item").round(3).rename(columns={"Vertical reaction (kN)": "Value / vertical reaction"})

# ### Example: two-span continuous beam with pattern loading
# UDL on the first span only, a point load and a clockwise moment on the second span.

model = BeamModel(
    length_m=9.0,
    material=MATERIALS["Steel S355"],
    section=ISection(flange_width_mm=150, flange_thick_mm=12, web_height_mm=276, web_thick_mm=8),
    supports=((0, "pin"), (4.5, "pin"), (9, "pin")),     # use "fixed" for a built-in end
    udls=((0, 4.5, 20),),
    point_loads=((7, 30),),
    moments=((6, 15),),
)
gres = solve_beam_model(model)
sketch_model(model)
plot_model(gres, model)
model_table(gres)

# ## 6. Heat transfer

# ### Wall conduction (layers only, known face temperatures)

layers = [(0.200, 0.72),   # (thickness m, k W/m·K): brick
          (0.050, 0.04)]   # insulation
wall = plane_wall(t_hot_c=100, t_cold_c=20, area_m2=1.0, layers=layers)
print(f"Q = {wall['Q']:.4g} W   q'' = {wall['flux']:.4g} W/m²   R_total = {wall['R_total']:.4g} K/W")

# ### Wall between two fluids (with convective films)
# Solves for the surface temperatures instead of requiring them. `U` is the overall heat transfer coefficient.

wf = wall_with_films(t_fluid_hot_c=100, t_fluid_cold_c=-5, area_m2=1.0, layers=layers, h_hot=10, h_cold=25)
print(f"Q = {wf['Q']:.4g} W   U = {wf['U']:.4g} W/m²·K   R_total = {wf['R_total']:.4g} K/W")

labels = ["Hot fluid", "Hot face", "Interface", "Cold face", "Cold fluid"][:len(wf["temps"])]
if len(wf["temps"]) != 5: labels = [f"Node {i}" for i in range(len(wf["temps"]))]
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(range(len(wf["temps"])), wf["temps"], "o-"); ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
ax.set_ylabel("Temperature (°C)"); ax.set_title("Temperature at each node of the thermal circuit")
plt.show()

# ### Insulated pipe and the critical radius
# A bare 5 mm radius tube with a 0.17 W/m·K insulation and h = 10 W/m²·K outside. The critical radius k/h = 17 mm, so thin insulation *increases* heat loss.

r0, k_ins, h_out = 0.005, 0.17, 10.0
print(f"Critical radius = {critical_radius(k_ins, h_out)*1e3:.1f} mm")
t = np.linspace(0.0005, 0.04, 120)
q = [insulated_pipe(80, 20, 1.0, r0, [(ti, k_ins)], 1000, h_out)["Q"] for ti in t]
bare = insulated_pipe(80, 20, 1.0, r0, [], 1000, h_out)["Q"]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot((r0 + t)*1e3, q, label="Insulated"); ax.axhline(bare, color="gray", ls="--", label="Bare tube")
ax.axvline(critical_radius(k_ins, h_out)*1e3, color="r", ls=":", label="Critical radius")
ax.set_xlabel("Outer radius (mm)"); ax.set_ylabel("Heat loss per metre (W/m)"); ax.legend(); plt.show()

# ### Pipe conduction, convection, radiation

q_pipe = cylinder(t_in_c=150, t_out_c=30, k=45, length_m=10, r1_m=0.025, r2_m=0.030)
q_conv = convection(h=25, area_m2=2, t_surface_c=80, t_fluid_c=20)
q_rad  = radiation(emissivity=0.9, area_m2=1, t_surface_c=200, t_surround_c=25)
print(f"Pipe conduction : Q = {q_pipe:,.1f} W  ({q_pipe/10:,.1f} W/m)")
print(f"Convection      : Q = {q_conv:,.1f} W  (q'' = {q_conv/2:,.1f} W/m²)")
print(f"Radiation       : Q = {q_rad:,.1f} W  (q'' = {q_rad/1:,.1f} W/m²)")

T = np.linspace(26, 300, 100)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(T, [convection(10, 1, t, 25) for t in T], label="Convection (h = 10)")
ax.plot(T, [radiation(0.9, 1, t, 25) for t in T], label="Radiation (ε = 0.9)")
ax.set_xlabel("Surface temperature (°C)"); ax.set_ylabel("Q (W per m²)"); ax.legend(); plt.show()

# ### Straight fin
# Aluminium fin, 100 mm wide, 5 mm thick, base at 100 °C in 25 °C air.

Ls = np.linspace(0.005, 0.15, 60)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for tip in ("convective", "adiabatic", "infinite"):
    out = [rect_fin(25, 200, 0.1, 0.005, L_, 100, 25, tip) for L_ in Ls]
    ax[0].plot(Ls*1e3, [o["Q"] for o in out], label=tip)
    if tip != "infinite": ax[1].plot(Ls*1e3, [o["efficiency"] for o in out], label=tip)
ax[0].set_xlabel("Fin length (mm)"); ax[0].set_ylabel("Heat rate Q (W)"); ax[0].legend()
ax[1].set_xlabel("Fin length (mm)"); ax[1].set_ylabel("Fin efficiency"); ax[1].legend()
fig.tight_layout(); plt.show()
f = rect_fin(25, 200, 0.1, 0.005, 0.05, 100, 25)
print(f"50 mm fin, convective tip: Q = {f['Q']:.1f} W, efficiency = {f['efficiency']:.1%}")

# ### Lumped-capacitance cooling
# Steel ball (d = 20 mm) at 200 °C quenched in 20 °C fluid, h = 50 W/m²·K. Valid only while the Biot number is below about 0.1.

d = 0.02
V, A = pi*d**3/6, pi*d**2
times = np.linspace(0, 600, 200)
lc = lumped_cooling(rho=7800, c=480, volume_m3=V, area_m2=A, h=50, k_solid=45, t_init_c=200, t_fluid_c=20, times_s=times)
print(f"Time constant τ = {lc['tau']:.0f} s,  Biot = {lc['biot']:.4f}  ->  lumped model {'valid' if lc['valid'] else 'NOT valid'}")
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(times, lc["T"]); ax.axvline(lc["tau"], color="gray", ls="--"); ax.text(lc["tau"], 190, " τ", va="top")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Temperature (°C)"); plt.show()

# ### Transient conduction in a slab (finite differences)
# Lumped capacitance fails once the Biot number is large. This solves the full 1-D transient problem with an implicit (unconditionally stable) scheme. The slab has thickness 2L, convection on both faces, symmetric about the centre.

def transient_slab(half_thickness_m, k, rho, c, h, t_init_c, t_fluid_c, t_end_s, n_nodes=60, n_steps=600):
    if min(half_thickness_m, k, rho, c, h, t_end_s) <= 0 or n_nodes < 3 or n_steps < 1:
        raise ValueError("All inputs must be greater than 0")
    N, dx, dt = n_nodes - 1, half_thickness_m/(n_nodes - 1), t_end_s/n_steps
    alpha = k/(rho*c)
    A = np.zeros((n_nodes, n_nodes)); b = np.zeros(n_nodes)
    for i in range(1, N):
        A[i, i-1], A[i, i], A[i, i+1] = alpha/dx**2, -2*alpha/dx**2, alpha/dx**2
    A[0, 0], A[0, 1] = -2*alpha/dx**2, 2*alpha/dx**2                       # centre: adiabatic (symmetry)
    A[N, N-1], A[N, N] = 2*alpha/dx**2, -2*alpha/dx**2 - 2*h/(rho*c*dx)    # surface: half-cell energy balance
    b[N] = 2*h*t_fluid_c/(rho*c*dx)
    M = np.eye(n_nodes) - dt*A                        # implicit system matrix, solved each step
    T = np.empty((n_steps + 1, n_nodes)); T[0] = t_init_c
    for n in range(n_steps): T[n+1] = np.linalg.solve(M, T[n] + dt*b)
    return dict(t=np.linspace(0, t_end_s, n_steps + 1), x=np.linspace(0, half_thickness_m, n_nodes), T=T,
                biot=h*half_thickness_m/k, fourier_end=alpha*t_end_s/half_thickness_m**2)

def radiation_parallel_plates(e1, e2, area_m2, t1_c, t2_c):
    if not (0 < e1 <= 1 and 0 < e2 <= 1): raise ValueError("Emissivities must be in (0, 1]")
    if area_m2 <= 0: raise ValueError("Area must be greater than 0")
    a, b = t1_c + 273.15, t2_c + 273.15
    if a <= 0 or b <= 0: raise ValueError("Temperature is below absolute zero")
    return SIGMA*area_m2*(a**4 - b**4)/(1/e1 + 1/e2 - 1)

def hx_effectiveness(ntu, cr, flow="counter"):
    if ntu < 0 or not 0 <= cr <= 1: raise ValueError("NTU must be >= 0 and Cr in [0, 1]")
    if flow == "parallel": return (1 - exp(-ntu*(1 + cr)))/(1 + cr)
    if flow != "counter": raise ValueError("flow must be 'counter' or 'parallel'")
    return ntu/(1 + ntu) if math.isclose(cr, 1) else (1 - exp(-ntu*(1 - cr)))/(1 - cr*exp(-ntu*(1 - cr)))

def heat_exchanger(c_hot, c_cold, ua, t_hot_in_c, t_cold_in_c, flow="counter"):
    # c_hot, c_cold: heat capacity rates m_dot*cp in W/K; ua in W/K. Effectiveness-NTU method.
    if min(c_hot, c_cold, ua) <= 0 or t_hot_in_c <= t_cold_in_c: raise ValueError("Inputs must be positive and the hot inlet hotter than the cold inlet")
    cmin, cmax = min(c_hot, c_cold), max(c_hot, c_cold)
    ntu, cr = ua/cmin, cmin/cmax
    eps = hx_effectiveness(ntu, cr, flow)
    q = eps*cmin*(t_hot_in_c - t_cold_in_c)
    return dict(Q=q, effectiveness=eps, ntu=ntu, cr=cr, t_hot_out_c=t_hot_in_c - q/c_hot, t_cold_out_c=t_cold_in_c + q/c_cold)

# Checks
# Small Biot number: full solution must match the lumped model (tau = rho c L / h for a slab cooled on both faces)
rho_, c_, k_, h_, L_ = 7800, 480, 200, 20, 0.01
tau_ = rho_*c_*L_/h_
sl = transient_slab(L_, k_, rho_, c_, h_, 200, 20, tau_, n_steps=2000)
close(sl["T"][-1, 0], 20 + 180/math.e, rel=2e-3); close(sl["T"][-1, -1], 20 + 180/math.e, rel=2e-3)
# Long time: everything reaches the fluid temperature
close(transient_slab(0.05, 45, 7800, 480, 500, 300, 25, 1e5, n_steps=200)["T"][-1, 0], 25, abs_=1e-3)
# Large Biot: surface cools faster than the centre
big = transient_slab(0.05, 45, 7800, 480, 500, 300, 25, 300)
assert big["T"][-1, -1] < big["T"][-1, 0]

close(radiation_parallel_plates(1, 1, 1, 100, 0), SIGMA*(373.15**4 - 273.15**4))
close(radiation_parallel_plates(0.5, 0.5, 1, 100, 0), SIGMA*(373.15**4 - 273.15**4)/3)

close(hx_effectiveness(2, 0, "counter"), 1 - exp(-2)); close(hx_effectiveness(2, 0, "parallel"), 1 - exp(-2))
close(hx_effectiveness(3, 1, "counter"), 3/4)
assert hx_effectiveness(2, 0.5, "counter") > hx_effectiveness(2, 0.5, "parallel")
hx = heat_exchanger(2000, 1500, 3000, 150, 30, "counter")
close(hx["Q"], 2000*(150 - hx["t_hot_out_c"])); close(hx["Q"], 1500*(hx["t_cold_out_c"] - 30))
d1, d2 = 150 - hx["t_cold_out_c"], hx["t_hot_out_c"] - 30
close(hx["Q"], 3000*(d1 - d2)/log(d1/d2), rel=1e-9)                      # UA * LMTD
for bad in [lambda: transient_slab(0, 45, 7800, 480, 500, 300, 25, 300), lambda: radiation_parallel_plates(0, 1, 1, 100, 0),
            lambda: hx_effectiveness(1, 1.5), lambda: heat_exchanger(1, 1, 1, 10, 20)]:
    with raises_value_error(): bad()
TESTS_PASSED.append("Heat transfer")
print("Heat extras checks passed.")

sl = transient_slab(half_thickness_m=0.05, k=45, rho=7800, c=480, h=500, t_init_c=300, t_fluid_c=25, t_end_s=900)
print(f"Biot = {sl['biot']:.2f} (lumped model invalid above ~0.1),  Fourier number at end = {sl['fourier_end']:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for frac in (0.02, 0.1, 0.25, 0.5, 1.0):
    n = int(frac*(len(sl["t"]) - 1)); ax[0].plot(sl["x"]*1e3, sl["T"][n], label=f"{sl['t'][n]:.0f} s")
ax[0].set_xlabel("Distance from centre (mm)"); ax[0].set_ylabel("Temperature (°C)"); ax[0].legend(title="Time")
lump = 25 + 275*np.exp(-sl["t"]/(7800*480*0.05/500))
ax[1].plot(sl["t"], sl["T"][:, 0], label="Centre"); ax[1].plot(sl["t"], sl["T"][:, -1], label="Surface")
ax[1].plot(sl["t"], lump, "k--", label="Lumped (invalid here)")
ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Temperature (°C)"); ax[1].legend()
fig.tight_layout(); plt.show()

# ### Radiation between parallel plates and heat exchanger sizing

for e in (1.0, 0.8, 0.5, 0.1):
    print(f"ε1 = ε2 = {e:<4}: net exchange = {radiation_parallel_plates(e, e, 1.0, 300, 50):8.1f} W/m²")

hx = heat_exchanger(c_hot=2000, c_cold=1500, ua=3000, t_hot_in_c=150, t_cold_in_c=30, flow="counter")
print(f"\nCounterflow: Q = {hx['Q']/1e3:.1f} kW, effectiveness = {hx['effectiveness']:.3f}, NTU = {hx['ntu']:.2f}, "
      f"Th,out = {hx['t_hot_out_c']:.1f} °C, Tc,out = {hx['t_cold_out_c']:.1f} °C")

ntu = np.linspace(0, 5, 100)
fig, ax = plt.subplots(figsize=(8, 3.4))
for cr in (0, 0.5, 1.0):
    ax.plot(ntu, [hx_effectiveness(n, cr, "counter") for n in ntu], label=f"Counter, Cr={cr}")
    ax.plot(ntu, [hx_effectiveness(n, cr, "parallel") for n in ntu], "--", label=f"Parallel, Cr={cr}")
ax.set_xlabel("NTU"); ax.set_ylabel("Effectiveness"); ax.legend(ncol=2, fontsize=8); plt.show()

# ## 6b. Extra engineering tools
# Vibration (natural frequencies and mode shapes), column buckling (Euler and Johnson), limit-state checks with load factors and self-weight, imperial units, and forced / natural convection correlations.

G = 9.80665

def section_area(s):
    if isinstance(s, Rectangle): return s.width_mm*s.height_mm/1e6
    if isinstance(s, Circle): return pi*s.diameter_mm**2/4/1e6
    if isinstance(s, HollowRect): return (s.width_mm*s.height_mm - (s.width_mm - 2*s.wall_mm)*(s.height_mm - 2*s.wall_mm))/1e6
    if isinstance(s, HollowCircle): return pi*(s.diameter_mm**2 - (s.diameter_mm - 2*s.wall_mm)**2)/4/1e6
    if isinstance(s, ISection): return (2*s.flange_width_mm*s.flange_thick_mm + s.web_height_mm*s.web_thick_mm)/1e6
    raise TypeError("unknown section type")

# ---------- self-weight, load factors, limit states ----------
def self_weight_kn_per_m(material, section):
    return material.density_kg_m3*section_area(section)*G/1e3

def with_self_weight(b: BeamInput) -> BeamInput:
    return replace(b, udl_kn_per_m=b.udl_kn_per_m + self_weight_kn_per_m(b.material, b.section))

def scaled_loads(b: BeamInput, factor: float) -> BeamInput:
    return replace(b, udl_kn_per_m=b.udl_kn_per_m*factor, point_loads=tuple((p*factor, a) for p, a in b.point_loads))

def limit_state_check(b: BeamInput, gamma_load=1.5, gamma_material=1.1, defl_limit=360, include_self_weight=True) -> pd.DataFrame:
    # ULS: factored-load stress against yield/gamma_m.  SLS: service-load deflection against L/limit.
    if min(gamma_load, gamma_material, defl_limit) <= 0: raise ValueError("Factors and limit must be greater than 0")
    bs = with_self_weight(b) if include_self_weight else b
    service, factored = compute_beam(bs), compute_beam(scaled_loads(bs, gamma_load))
    allow_stress = b.material.yield_mpa/gamma_material
    allow_defl = b.length_m*1e3/defl_limit
    rows = [
        {"Check": "ULS bending stress", "Demand": factored.max_stress_mpa, "Capacity": allow_stress, "Unit": "MPa"},
        {"Check": f"SLS deflection (L/{defl_limit:g})", "Demand": service.max_deflection_mm, "Capacity": allow_defl, "Unit": "mm"},
    ]
    df = pd.DataFrame(rows).set_index("Check")
    df["Utilisation"] = df["Demand"]/df["Capacity"]
    df["Result"] = np.where(df["Utilisation"] <= 1, "PASS", "FAIL")
    return df

# ---------- imperial summary ----------
def imperial_table(res: BeamResult) -> pd.DataFrame:
    return pd.DataFrame({
        "Metric": ["Reaction A", "Reaction B", "Max shear", "Max moment", "Max deflection", "Max stress"],
        "SI": [f"{res.reaction_a_kn:.2f} kN", f"{res.reaction_b_kn:.2f} kN", f"{res.max_shear_kn:.2f} kN",
               f"{res.max_moment_knm:.2f} kN·m", f"{res.max_deflection_mm:.2f} mm", f"{res.max_stress_mpa:.1f} MPa"],
        "Imperial": [f"{res.reaction_a_kn*0.224809:.2f} kip", f"{res.reaction_b_kn*0.224809:.2f} kip", f"{res.max_shear_kn*0.224809:.2f} kip",
                     f"{res.max_moment_knm*0.737562:.2f} kip·ft", f"{res.max_deflection_mm/25.4:.3f} in", f"{res.max_stress_mpa*0.145038:.2f} ksi"],
    }).set_index("Metric")

# ---------- vibration ----------
_CANT_BL = [1.875104, 4.694091, 7.854757, 10.995541, 14.137168]

def natural_frequency(support, length_m, material, section, n_modes=3):
    # Euler-Bernoulli, uniform beam, self-mass only. Frequencies in Hz.
    if support not in ("simply_supported", "cantilever"): raise ValueError("support must be 'simply_supported' or 'cantilever'")
    if length_m <= 0 or not 1 <= n_modes <= 5: raise ValueError("Span must be > 0 and n_modes between 1 and 5")
    _validate_section(section)
    mu = material.density_kg_m3*section_area(section)
    EI = material.youngs_gpa*1e9*section.inertia
    bl = [n*pi for n in range(1, n_modes + 1)] if support == "simply_supported" else _CANT_BL[:n_modes]
    return [(b_/length_m)**2*sqrt(EI/mu)/(2*pi) for b_ in bl]

def mode_shape(support, n, xi):
    # Normalised so the largest value over the full span (0..1) is 1, independent of the points requested.
    xi = np.asarray(xi, float)
    if support == "simply_supported": return np.sin(n*pi*xi)
    bl = _CANT_BL[n - 1]
    sig = (np.cosh(bl) + np.cos(bl))/(np.sinh(bl) + np.sin(bl))
    raw = lambda t: np.cosh(bl*t) - np.cos(bl*t) - sig*(np.sinh(bl*t) - np.sin(bl*t))
    grid = np.linspace(0, 1, 401)
    return raw(xi)/np.abs(raw(grid)).max()

# ---------- column buckling ----------
K_FACTORS = {"pinned-pinned": 1.0, "fixed-free": 2.0, "fixed-pinned": 0.7, "fixed-fixed": 0.5}

def column_buckling(material, section, length_m, end="pinned-pinned", inertia_m4=None):
    # Euler for slender columns, Johnson parabola below the critical slenderness. Pass inertia_m4 for the weak axis.
    if end not in K_FACTORS: raise ValueError(f"end must be one of {list(K_FACTORS)}")
    if length_m <= 0: raise ValueError("Length must be greater than 0")
    _validate_section(section)
    K, A = K_FACTORS[end], section_area(section)
    I = inertia_m4 if inertia_m4 else section.inertia
    E, sy = material.youngs_gpa*1e9, material.yield_mpa*1e6
    lam, lam_c = K*length_m/sqrt(I/A), pi*sqrt(2*E/sy)
    if lam >= lam_c: p, regime = pi**2*E*I/(K*length_m)**2, "Euler (elastic)"
    else: p, regime = A*sy*(1 - sy*lam**2/(4*pi**2*E)), "Johnson (inelastic)"
    return dict(Pcr_kN=p/1e3, slenderness=lam, lambda_crit=lam_c, regime=regime, K=K)

# ---------- convection correlations ----------
def reynolds(rho, velocity, diameter_m, mu):
    if min(rho, velocity, diameter_m, mu) <= 0: raise ValueError("All inputs must be greater than 0")
    return rho*velocity*diameter_m/mu

def dittus_boelter(re, pr, k_fluid, d_m, heating=True):
    # Turbulent flow in a smooth tube. Valid for Re > 10,000 and 0.6 < Pr < 160.
    if min(re, pr, k_fluid, d_m) <= 0: raise ValueError("All inputs must be greater than 0")
    nu = 0.023*re**0.8*pr**(0.4 if heating else 0.3)
    return dict(Nu=nu, h=nu*k_fluid/d_m, valid=re > 1e4 and 0.6 < pr < 160)

def churchill_chu_vertical_plate(ra, pr, k_fluid, height_m):
    # Natural convection on an isothermal vertical plate, all Rayleigh numbers.
    if ra < 0 or min(pr, k_fluid, height_m) <= 0: raise ValueError("Ra must be >= 0 and the other inputs > 0")
    nu = (0.825 + 0.387*ra**(1/6)/(1 + (0.492/pr)**(9/16))**(8/27))**2
    return dict(Nu=nu, h=nu*k_fluid/height_m)

# Shared section catalogue and random generator (used by sections 6b, 7 and 8)
SECS = {"Rect 100x200": Rectangle(100, 200), "Circle d160": Circle(160),
        "Hollow 100x200x6": HollowRect(100, 200, 6), "I 100/10/180/6": ISection(100, 10, 180, 6)}
rng = np.random.default_rng(42)


# Self-tests for the extra tools
rect_ = Rectangle(100, 200)
close(self_weight_kn_per_m(MATERIALS["Steel A36"], rect_), 7850*0.02*G/1e3)
f_ss = natural_frequency("simply_supported", 4, MATERIALS["Steel A36"], rect_, 3)
close(f_ss[0], pi/(2*4**2)*sqrt(200e9*rect_.inertia/(7850*0.02)))
close(f_ss[1]/f_ss[0], 4); close(f_ss[2]/f_ss[0], 9)
f_c = natural_frequency("cantilever", 2, MATERIALS["Steel A36"], rect_, 2)
close(f_c[1]/f_c[0], (4.694091/1.875104)**2)
assert abs(mode_shape("cantilever", 1, [0.0])[0]) < 1e-12 and abs(mode_shape("simply_supported", 2, [1.0])[0]) < 1e-12
cs_ = Circle(50); E_s = 210e9*cs_.inertia
bk = column_buckling(MATERIALS["Steel S355"], cs_, 2.0)
assert bk["regime"].startswith("Euler"); close(bk["Pcr_kN"], pi**2*E_s/2.0**2/1e3)
short = column_buckling(MATERIALS["Steel S355"], cs_, 0.3)
assert short["regime"].startswith("Johnson") and short["Pcr_kN"] <= section_area(cs_)*355e3
assert column_buckling(MATERIALS["Steel S355"], cs_, 2.0, "fixed-fixed")["Pcr_kN"] > bk["Pcr_kN"]  # stiffer end condition
# Both columns in the Euler range (4 m): fixed-fixed (K=0.5) carries exactly 4x the pinned load
e_pin = column_buckling(MATERIALS["Steel S355"], cs_, 4.0, "pinned-pinned")
e_fix = column_buckling(MATERIALS["Steel S355"], cs_, 4.0, "fixed-fixed")
assert e_pin["regime"].startswith("Euler") and e_fix["regime"].startswith("Euler")
close(e_fix["Pcr_kN"]/e_pin["Pcr_kN"], 4, rel=1e-9)
close(dittus_boelter(1e5, 1.0, 0.6, 0.02)["Nu"], 230, rel=1e-9); close(dittus_boelter(1e5, 1.0, 0.6, 0.02)["h"], 230*0.6/0.02)
assert not dittus_boelter(5000, 5, .6, .02)["valid"]
close(churchill_chu_vertical_plate(0, .71, .026, 1)["Nu"], 0.825**2)
assert churchill_chu_vertical_plate(1e9, .71, .026, 1)["Nu"] > churchill_chu_vertical_plate(1e6, .71, .026, 1)["Nu"]
lsc = limit_state_check(BeamInput("simply_supported", 5, TEST_MAT, sec, 10, ()), gamma_load=1.5, gamma_material=1.0, include_self_weight=False)
close(lsc.loc["ULS bending stress", "Demand"], 1.5*46.875, rel=1e-6)
for bad in [lambda: natural_frequency("fixed", 2, TEST_MAT, sec), lambda: column_buckling(TEST_MAT, sec, 2, "free-free"),
            lambda: reynolds(1000, 0, .02, 1e-3), lambda: limit_state_check(beam_in, gamma_load=0)]:
    with raises_value_error(): bad()
TESTS_PASSED.append("Extra engineering tools")
print("Extra-tool checks passed.")

# ### Limit-state check and imperial summary
# ULS uses factored loads against yield/γm; SLS uses service loads against the deflection limit. Self-weight is included.

print(f"Self-weight of the section: {self_weight_kn_per_m(beam_in.material, beam_in.section):.3f} kN/m")
show(limit_state_check(beam_in, gamma_load=1.5, gamma_material=1.1, defl_limit=DEFL_LIMIT).round(3))
show(imperial_table(res))

# ### Vibration and buckling

rows = [{"Section": n, "Support": sup, **{f"f{i+1} (Hz)": f for i, f in enumerate(natural_frequency(sup, beam_in.length_m, beam_in.material, s_, 3))}}
        for n, s_ in SECS.items() for sup in ("simply_supported", "cantilever")]
show(pd.DataFrame(rows).set_index(["Section", "Support"]).round(2))

xi_ = np.linspace(0, 1, 200)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for k, sup in enumerate(("simply_supported", "cantilever")):
    for n in (1, 2, 3): ax[k].plot(xi_, mode_shape(sup, n, xi_), label=f"Mode {n}")
    ax[k].axhline(0, color="k", lw=.8); ax[k].set(xlabel="x / L", ylabel="Normalised shape", title=f"Mode shapes: {sup.replace('_', ' ')}"); ax[k].legend()
fig.tight_layout(); plt.show()

Ls = np.logspace(-1, 0.7, 80); col = Circle(50)
fig, ax = plt.subplots(figsize=(8, 4))
for end in K_FACTORS:
    pc = [column_buckling(beam_in.material, col, L_, end)["Pcr_kN"] for L_ in Ls]
    ax.loglog(Ls, pc, label=f"{end} (K={K_FACTORS[end]})")
ax.axhline(section_area(col)*beam_in.material.yield_mpa*1e3, color="k", ls=":", label="Squash load A·σy")
ax.set(xlabel="Column length (m)", ylabel="Critical load (kN)", title=f"Buckling: d = 50 mm {beam_in.material.name} (Johnson below, Euler above)"); ax.legend(fontsize=8)
plt.show()
b_ = column_buckling(beam_in.material, col, 2.0, "pinned-pinned")
print(f"2 m pinned-pinned column: Pcr = {b_['Pcr_kN']:.1f} kN, slenderness {b_['slenderness']:.0f} (critical {b_['lambda_crit']:.0f}), {b_['regime']}")

# ### Convection correlations
# Forced convection of water in a 25 mm tube, then natural convection of air on a 1 m vertical plate.

re_ = reynolds(rho=992, velocity=1.0, diameter_m=0.025, mu=6.53e-4)
fc = dittus_boelter(re_, pr=4.3, k_fluid=0.63, d_m=0.025, heating=False)
print(f"Water in tube: Re = {re_:,.0f}, Nu = {fc['Nu']:.0f}, h = {fc['h']:,.0f} W/m²·K, valid = {fc['valid']}")
ip2 = insulated_pipe(80, 20, 1.0, 0.0125, [(0.0035, 45), (0.025, 0.04)], h_in=fc["h"], h_out=10)
print(f"Insulated pipe using this h: {ip2['per_m']:.1f} W/m")

ra = np.logspace(3, 12, 60)
nu_ = [churchill_chu_vertical_plate(r_, 0.71, 0.026, 1.0)["Nu"] for r_ in ra]
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.loglog(ra, nu_)
ax.set(xlabel="Rayleigh number", ylabel="Nusselt number", title="Natural convection, vertical plate (Churchill-Chu, Pr = 0.71)"); plt.show()

# ## 7. Visualization gallery: 3D views, charts and comparison tables
# Everything below reuses the calculators above, so changing `beam_in`, `model` or the heat inputs updates the plots.
#
# | Group | Charts |
# | :-- | :-- |
# | **3D structural** | Beam rendered in 3D (any section, coloured by bending stress, deflection exaggerated), stress surface, strength and deflection design-space surfaces, 3D bar chart of material × section |
# | **3D thermal** | Insulated pipe cutaway, fin temperature field, transient slab surface |
# | **2D charts** | Grouped, horizontal and stacked bars, donut, waterfall, stacked area, histogram, box plot, violin, scatter, bubble, Pareto front, tornado, heat maps, contours, radar, dual-axis line |
# | **Tables** | Section, material, insulation and heat-exchanger comparisons with colour-scaled cells |
#
# *Tip: for rotatable 3D plots in Jupyter, run `%matplotlib widget` (needs `ipympl`) before these cells.*

from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import colors as mcolors

try:
    from IPython.display import display as show
except ImportError:
    show = print

def styled(df, high_good=(), low_good=(), fmt="{:,.2f}"):
    # Colour-scaled table (green = better). Falls back to the plain DataFrame if jinja2 is missing.
    try:
        st = df.style.format(fmt)
        if high_good: st = st.background_gradient(cmap="RdYlGn", subset=list(high_good))
        if low_good: st = st.background_gradient(cmap="RdYlGn_r", subset=list(low_good))
        return st
    except Exception:
        return df.round(2)

def _densify(pts, max_seg):
    out = []
    for i in range(len(pts)):
        p, q = np.array(pts[i], float), np.array(pts[(i + 1) % len(pts)], float)
        k = max(1, int(np.ceil(np.linalg.norm(q - p)/max_seg)))
        out.extend(p + (q - p)*t/k for t in range(k))
    return np.array(out)

def section_rings(s):
    # Closed outlines (y, z) in metres about the centroid. Hollow sections return the outer ring then the inner ring.
    rect = lambda w, h: [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]
    circ = lambda d, n=40: np.array([(d/2*np.cos(t), d/2*np.sin(t)) for t in np.linspace(0, 2*np.pi, n, endpoint=False)])
    mm = 1e-3
    if isinstance(s, Rectangle):
        w, h = s.width_mm*mm, s.height_mm*mm
        return [_densify(rect(w, h), h/10)]
    if isinstance(s, Circle): return [circ(s.diameter_mm*mm)]
    if isinstance(s, HollowRect):
        w, h, t = s.width_mm*mm, s.height_mm*mm, s.wall_mm*mm
        return [_densify(rect(w, h), h/10), _densify(rect(w - 2*t, h - 2*t), h/10)]
    if isinstance(s, HollowCircle): return [circ(s.diameter_mm*mm), circ((s.diameter_mm - 2*s.wall_mm)*mm)]
    if isinstance(s, ISection):
        bf, tf, hw, tw = (s.flange_width_mm*mm, s.flange_thick_mm*mm, s.web_height_mm*mm, s.web_thick_mm*mm)
        H = hw + 2*tf
        pts = [(-bf/2, H/2), (bf/2, H/2), (bf/2, H/2 - tf), (tw/2, H/2 - tf), (tw/2, -H/2 + tf), (bf/2, -H/2 + tf),
               (bf/2, -H/2), (-bf/2, -H/2), (-bf/2, -H/2 + tf), (-tw/2, -H/2 + tf), (-tw/2, H/2 - tf), (-bf/2, H/2 - tf)]
        return [_densify(pts, H/10)]
    raise TypeError("unknown section type")


def beam_3d(x, moment_knm, defl_mm, section, supports=(), title="", elev=22, azim=-62):
    # 3D beam: stress colouring from sigma = -M z / I at each fibre, deflection exaggerated, section drawn at a visible scale.
    x = np.asarray(x); L = x[-1]
    xi = np.linspace(0, L, 72)
    M = np.interp(xi, x, moment_knm)*1e3                       # N·m
    d = np.interp(xi, x, defl_mm)/1e3                          # m, downwards positive
    I = section.inertia
    rings = section_rings(section)
    ext = np.vstack(rings)
    H, B = np.ptp(ext[:, 1]), np.ptp(ext[:, 0])
    sc = (L/9)/max(H, B)
    dmax = np.abs(d).max()
    exag = min((L/14)/dmax, 5000) if dmax > 0 else 1.0
    smax = max(np.abs(M).max()*np.abs(ext[:, 1]).max()/I/1e6, 1e-9)
    cmap, norm = plt.get_cmap("coolwarm"), mcolors.Normalize(-smax, smax)
    polys, cols = [], []
    for ring in rings:
        n = len(ring)
        for i in range(len(xi) - 1):
            z0, z1 = -d[i]*exag, -d[i+1]*exag
            for j in range(n):
                (ya, za), (yb, zb) = ring[j], ring[(j + 1) % n]
                polys.append([(xi[i], ya*sc, za*sc + z0), (xi[i+1], ya*sc, za*sc + z1),
                              (xi[i+1], yb*sc, zb*sc + z1), (xi[i], yb*sc, zb*sc + z0)])
                cols.append(cmap(norm(-0.5*(M[i] + M[i+1])*0.5*(za + zb)/I/1e6)))
    caps, cap_cols = [], []                                    # end caps (30-gon) kept apart from the 4-sided faces
    if len(rings) == 1:                                        # end caps for solid sections
        for idx in (0, -1):
            caps.append([(xi[idx], p[0]*sc, p[1]*sc - d[idx]*exag) for p in rings[0]]); cap_cols.append((.75, .75, .75, 1))
    fig = plt.figure(figsize=(10, 5.5)); ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, .08), linewidths=.2))
    if caps:
        ax.add_collection3d(Poly3DCollection(caps, facecolors=cap_cols, edgecolors="none"))
    ax.plot([0, L], [0, 0], [0, 0], "k--", lw=.8)
    for xs_ in supports: ax.scatter([xs_], [0], [-H*sc/2 - L/40], marker="^", s=130, c="k")
    ax.set_xlim(0, L); ax.set_ylim(-L/6, L/6); ax.set_zlim(-L/6, L/6); ax.set_box_aspect((L, L/3, L/3))
    ax.set_yticks([]); ax.set_zticks([]); ax.set_xlabel("x (m)"); ax.view_init(elev=elev, azim=azim)
    ax.set_title(f"{title}\nmax deflection {np.abs(d).max()*1e3:.2f} mm (drawn x{exag:,.0f}); section not to scale")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.55, pad=.02, label="bending stress (MPa, + tension)")
    plt.show()

# ### 3D structural views

sup_cf = [0, beam_in.length_m] if beam_in.support == "simply_supported" else [0]
beam_3d(res.x_m, res.moment_knm, res.deflection_mm, beam_in.section, supports=sup_cf,
        title=f"{beam_in.support.replace('_', ' ').title()} beam: bending stress and deflection")
beam_3d(gres.x_m, gres.moment_right, gres.deflection_mm, model.section, supports=[s[0] for s in model.supports],
        title="Two-span continuous I-beam (general solver)")

# Bending-stress surface sigma(x, z) and the strength / serviceability design space for a rectangular section
x_ = res.x_m[::max(1, len(res.x_m)//150)]
c_, I_ = beam_in.section.c, beam_in.section.inertia
Xs, Zs = np.meshgrid(x_, np.linspace(-c_, c_, 25))
Ss = -np.interp(x_, res.x_m, res.moment_knm)[None, :]*1e3*Zs/I_/1e6
fig = plt.figure(figsize=(9, 5.5)); ax = fig.add_subplot(projection="3d")
surf = ax.plot_surface(Xs, Zs*1e3, Ss, cmap="coolwarm", linewidth=0, antialiased=True)
ax.set(xlabel="x (m)", ylabel="Height z (mm)", zlabel="Bending stress (MPa)", title="Bending stress surface σ(x, z)")
fig.colorbar(surf, ax=ax, shrink=.6, pad=.08); plt.show()

widths, depths = np.arange(80, 321, 20), np.arange(120, 601, 20)
FOS, DEF, LD = (np.zeros((len(depths), len(widths))) for _ in range(3))
for i, h_ in enumerate(depths):
    for j, b_ in enumerate(widths):
        r_ = compute_beam(replace(beam_in, section=Rectangle(float(b_), float(h_))), samples=201)
        FOS[i, j], DEF[i, j], LD[i, j] = r_.factor_of_safety, r_.max_deflection_mm, r_.span_over_deflection
Bg, Hg = np.meshgrid(widths, depths)

fig = plt.figure(figsize=(14, 5.8))
a1 = fig.add_subplot(1, 2, 1, projection="3d")
FOSc = np.minimum(FOS, 15)                                      # capped so the 1.5 plane stays visible
s1 = a1.plot_surface(Bg, Hg, FOSc, cmap="viridis", alpha=.9, linewidth=0)
a1.plot_surface(Bg, Hg, np.full_like(FOS, 1.5), color="red", alpha=.3)
a1.set_zlim(0, 15); a1.contourf(Bg, Hg, FOSc, zdir="z", offset=0, cmap="viridis", alpha=.6)
a1.set(xlabel="Width (mm)", ylabel="Depth (mm)", zlabel="Factor of safety", title="Strength: FoS surface (capped at 15; red plane = 1.5)")
fig.colorbar(s1, ax=a1, shrink=.6, pad=.08)
a2 = fig.add_subplot(1, 2, 2, projection="3d")
DEFc = np.minimum(DEF, 40)
a2.plot_wireframe(Bg, Hg, DEFc, rstride=2, cstride=2, color="tab:green", lw=.7)
a2.set_zlim(0, 40); a2.contourf(Bg, Hg, DEFc, zdir="z", offset=0, cmap="Greens", alpha=.7)
a2.set(xlabel="Width (mm)", ylabel="Depth (mm)", zlabel="Max deflection (mm)", title="Serviceability: deflection surface (capped at 40 mm)")
fig.tight_layout(); plt.show()

# 3D bar chart: factor of safety for every material x section combination under the current loading
mats = list(MATERIALS.values())
Zb = np.array([[compute_beam(replace(beam_in, material=m_, section=s_), samples=201).factor_of_safety for s_ in SECS.values()] for m_ in mats])
fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
for yi, m_ in enumerate(mats):
    ax.bar3d(np.arange(len(SECS)) - .3, np.full(len(SECS), yi) - .3, 0, .6, .6, Zb[yi], color=plt.get_cmap("tab10")(yi), alpha=.9)
ax.set_xticks(range(len(SECS))); ax.set_xticklabels(list(SECS), rotation=20, ha="right", fontsize=8)
ax.set_yticks(range(len(mats))); ax.set_yticklabels([m_.name for m_ in mats], fontsize=8)
ax.set_zlabel("Factor of safety"); ax.set_title("Material × section comparison (3D bars)")
ax.legend(handles=[Patch(color=plt.get_cmap("tab10")(i), label=m_.name) for i, m_ in enumerate(mats)], loc="upper left", fontsize=7)
plt.show()

# ### 3D thermal views

def pipe_3d(ip, title=""):
    radii, temps = ip["radii"], ip["temps"]
    surf = temps[1:1 + len(radii)]                                  # temperature at each radius boundary
    def T_at(r):
        for i in range(len(radii) - 1):
            if radii[i] - 1e-12 <= r <= radii[i+1] + 1e-12:
                return surf[i] - (surf[i] - surf[i+1])*log(r/radii[i])/log(radii[i+1]/radii[i])
        return surf[-1]
    r0, rN = radii[0], radii[-1]; zl = 4*rN
    rs = np.unique(np.concatenate([np.linspace(radii[i], radii[i+1], 25) for i in range(len(radii) - 1)]))
    Tr = np.array([T_at(r) for r in rs])
    cmap, norm = plt.get_cmap("coolwarm"), mcolors.Normalize(min(surf), max(surf))
    th = np.linspace(0, 1.5*pi, 70)
    fig = plt.figure(figsize=(8, 6.5)); ax = fig.add_subplot(projection="3d")
    R, TH = np.meshgrid(rs, th)
    ax.plot_surface(R*np.cos(TH), R*np.sin(TH), np.full_like(R, zl), facecolors=cmap(norm(Tr))[None].repeat(len(th), 0), shade=False, rcount=200, ccount=200)
    for rr, T_ in ((rN, surf[-1]), (r0, surf[0])):
        TH2, Z2 = np.meshgrid(th, np.linspace(0, zl, 2))
        ax.plot_surface(rr*np.cos(TH2), rr*np.sin(TH2), Z2, color=cmap(norm(T_)), shade=False)
    for ang in (0, 1.5*pi):
        R2, Z2 = np.meshgrid(rs, np.linspace(0, zl, 2))
        ax.plot_surface(R2*np.cos(ang), R2*np.sin(ang), Z2, facecolors=cmap(norm(Tr))[None].repeat(2, 0), shade=False, rcount=200, ccount=200)
    ax.set_box_aspect((1, 1, zl/(2*rN))); ax.view_init(elev=24, azim=-55)
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="Length (m, shortened)", title=title)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.6, pad=.08, label="Temperature (°C)"); plt.show()

ip = insulated_pipe(t_fluid_c=150, t_ambient_c=20, length_m=1.0, r_inner_m=0.025,
                    layers=[(0.005, 45), (0.040, 0.05)], h_in=500, h_out=15)      # steel wall + insulation
print(f"Heat loss {ip['per_m']:.1f} W/m;  outer surface {ip['temps'][len(ip['radii'])]:.1f} °C")
pipe_3d(ip, "Insulated steel pipe: temperature through the wall (cutaway)")

def fin_3d(h, k, w, t, L, t_base, t_inf):
    P, Ac = 2*(w + t), w*t
    m = sqrt(h*P/(k*Ac)); hk = h/(m*k)
    x = np.linspace(0, L, 40)
    th = (np.cosh(m*(L - x)) + hk*np.sinh(m*(L - x)))/(np.cosh(m*L) + hk*np.sinh(m*L))
    T = t_inf + (t_base - t_inf)*th
    td = max(t, 0.12*L)                                             # thickness exaggerated for visibility
    cmap, norm = plt.get_cmap("inferno"), mcolors.Normalize(t_inf, t_base)
    def box(x0, x1, hh):
        return [[(x0, -w/2, -hh/2), (x1, -w/2, -hh/2), (x1, w/2, -hh/2), (x0, w/2, -hh/2)],
                [(x0, -w/2, hh/2), (x1, -w/2, hh/2), (x1, w/2, hh/2), (x0, w/2, hh/2)],
                [(x0, -w/2, -hh/2), (x1, -w/2, -hh/2), (x1, -w/2, hh/2), (x0, -w/2, hh/2)],
                [(x0, w/2, -hh/2), (x1, w/2, -hh/2), (x1, w/2, hh/2), (x0, w/2, hh/2)]]
    polys, cols = [], []
    for i in range(len(x) - 1):
        for f in box(x[i], x[i+1], td): polys.append(f); cols.append(cmap(norm(0.5*(T[i] + T[i+1]))))
    for f in box(-0.15*L, 0, 2.2*td): polys.append(f); cols.append(cmap(norm(t_base)))
    fig = plt.figure(figsize=(9, 5)); ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, .15), linewidths=.3))
    ax.set_xlim(-0.15*L, L); ax.set_ylim(-w, w); ax.set_zlim(-2*td, 2*td); ax.set_box_aspect((L*1.15, w*1.6, td*4))
    ax.set(xlabel="Distance from base (m)", title=f"Fin temperature field (thickness exaggerated); tip {T[-1]:.1f} °C"); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=28, azim=-58)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.6, pad=.05, label="Temperature (°C)"); plt.show()

fin_3d(h=25, k=200, w=0.1, t=0.005, L=0.15, t_base=100, t_inf=25)

sl2 = transient_slab(0.05, 45, 7800, 480, 500, 300, 25, 900, n_nodes=50, n_steps=300)
Xg, Tg = np.meshgrid(sl2["x"]*1e3, sl2["t"][::6])
fig = plt.figure(figsize=(9, 5.5)); ax = fig.add_subplot(projection="3d")
sf = ax.plot_surface(Xg, Tg, sl2["T"][::6], cmap="inferno", linewidth=0)
ax.set(xlabel="Distance from centre (mm)", ylabel="Time (s)", zlabel="Temperature (°C)", title="Transient slab cooling: T(x, t) surface")
ax.view_init(elev=24, azim=-125); fig.colorbar(sf, ax=ax, shrink=.6, pad=.08); plt.show()

# ### 2D chart gallery: bars, stacks, donut, waterfall, stacked area

variants = {"Brick only": ([(0.20, 0.72)], ["Brick"]),
            "Brick + 50 mm insulation": ([(0.20, 0.72), (0.05, 0.04)], ["Brick", "Insulation"]),
            "Brick + 100 mm insulation": ([(0.20, 0.72), (0.10, 0.04)], ["Brick", "Insulation"])}
walls = {n: wall_with_films(100, -5, 1.0, lay, 10, 25) for n, (lay, _) in variants.items()}
mats3 = [MATERIALS[n] for n in ("Steel S355", "Aluminium 6061-T6", "Titanium Ti-6Al-4V")]

fig, ax = plt.subplots(2, 3, figsize=(16, 9))
# 1 grouped bar
vals = np.array([[compute_beam(replace(beam_in, material=m_, section=s_), samples=201).max_deflection_mm for s_ in SECS.values()] for m_ in mats3])
wd = 0.26
for k, m_ in enumerate(mats3): ax[0, 0].bar(np.arange(len(SECS)) + (k - 1)*wd, vals[k], wd, label=m_.name)
ax[0, 0].set_xticks(range(len(SECS))); ax[0, 0].set_xticklabels(list(SECS), rotation=15, fontsize=8)
ax[0, 0].set_ylabel("Max deflection (mm)"); ax[0, 0].set_title("Grouped bar: deflection by section and material"); ax[0, 0].legend(fontsize=7)
# 2 horizontal bar ranking
sw = {n: beam_in.material.youngs_gpa*1e9*s_.inertia/(section_area(s_)*beam_in.material.density_kg_m3)/1e3 for n, s_ in SECS.items()}
order = sorted(sw, key=sw.get)
ax[0, 1].barh(order, [sw[n] for n in order], color=plt.get_cmap("viridis")(np.linspace(.2, .9, len(order))))
ax[0, 1].set_xlabel("EI per kg/m (kN·m² per kg/m)"); ax[0, 1].set_title("Horizontal bar: bending efficiency ranking")
# 3 stacked bar of thermal resistances
parts = ["Hot film", "Brick", "Insulation", "Cold film"]
stack = {p: [] for p in parts}
for n, (lay, names) in variants.items():
    lab = ["Hot film", *names, "Cold film"]; d_ = dict(zip(lab, walls[n]["resistances"]))
    for p in parts: stack[p].append(d_.get(p, 0.0))
bottom = np.zeros(len(variants))
for p in parts:
    ax[0, 2].bar(list(variants), stack[p], bottom=bottom, label=p); bottom += np.array(stack[p])
ax[0, 2].set_xticks(range(len(variants))); ax[0, 2].set_xticklabels(list(variants), rotation=12, fontsize=8); ax[0, 2].set_ylabel("Thermal resistance (K/W)")
ax[0, 2].set_title("Stacked bar: wall resistance build-up"); ax[0, 2].legend(fontsize=7)
# 4 donut
v2 = "Brick + 50 mm insulation"; lab2 = ["Hot film", *variants[v2][1], "Cold film"]
ax[1, 0].pie(walls[v2]["resistances"], labels=lab2, autopct="%1.0f%%", startangle=90, wedgeprops=dict(width=.45))
ax[1, 0].set_title(f"Donut: resistance share ({v2})")
# 5 waterfall of temperature drops
tmp = walls[v2]["temps"]; drops = -np.diff(tmp)
for i, dv in enumerate(drops):
    ax[1, 1].bar(i, dv, bottom=tmp[i + 1], color="tab:red"); ax[1, 1].text(i, tmp[i] + 2, f"-{dv:.1f}", ha="center", fontsize=8)
ax[1, 1].set_xticks(range(len(drops))); ax[1, 1].set_xticklabels(lab2, fontsize=8)
ax[1, 1].set_ylabel("Temperature (°C)"); ax[1, 1].set_title("Waterfall: temperature drop across each resistance")
# 6 stacked area
Ts = np.linspace(30, 300, 80)
ax[1, 2].stackplot(Ts, [convection(10, 1, t, 25) for t in Ts], [radiation(0.9, 1, t, 25) for t in Ts], labels=["Convection (h=10)", "Radiation (ε=0.9)"])
ax[1, 2].set_xlabel("Surface temperature (°C)"); ax[1, 2].set_ylabel("Heat loss (W/m²)"); ax[1, 2].set_title("Stacked area: convection + radiation"); ax[1, 2].legend(fontsize=8)
fig.tight_layout(); plt.show()

# ### Statistical charts: Monte Carlo uncertainty
# Loads ±10 %, E ±5 %, yield ±8 %, section dimensions ±2 % (1 standard deviation, normal), 200 samples per material.

def mc_beam(base, n=200):
    out = []
    for _ in range(n):
        s = base.section
        if isinstance(s, Rectangle): s = Rectangle(s.width_mm*rng.normal(1, .02), s.height_mm*rng.normal(1, .02))
        m_ = Material(base.material.name, base.material.youngs_gpa*rng.normal(1, .05), base.material.yield_mpa*rng.normal(1, .08), base.material.density_kg_m3)
        b = replace(base, section=s, material=m_, udl_kn_per_m=base.udl_kn_per_m*rng.normal(1, .1),
                    point_loads=tuple((p*rng.normal(1, .1), a) for p, a in base.point_loads))
        r_ = compute_beam(b, samples=201)
        out.append((r_.max_stress_mpa, r_.max_deflection_mm, r_.factor_of_safety))
    return np.array(out)

mc = {m_.name: mc_beam(replace(beam_in, material=m_)) for m_ in MATERIALS.values()}
base_mc = mc[beam_in.material.name]
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax[0, 0].hist(base_mc[:, 2], bins=24, color="tab:blue", alpha=.8); ax[0, 0].axvline(1.5, color="r", ls="--")
ax[0, 0].set(xlabel="Factor of safety", ylabel="Count", title=f"Histogram: FoS, {beam_in.material.name} (P[FoS<1.5] = {np.mean(base_mc[:, 2] < 1.5):.1%})")
names = list(mc)
ax[0, 1].boxplot([mc[n][:, 2] for n in names]); ax[0, 1].set_xticks(range(1, len(names) + 1)); ax[0, 1].set_xticklabels(names, rotation=15, fontsize=8)
ax[0, 1].axhline(1.5, color="r", ls="--"); ax[0, 1].set(ylabel="Factor of safety", title="Box plot: FoS by material")
ax[1, 0].violinplot([mc[n][:, 1] for n in names], showmedians=True); ax[1, 0].set_xticks(range(1, len(names) + 1)); ax[1, 0].set_xticklabels(names, rotation=15, fontsize=8)
ax[1, 0].set(ylabel="Max deflection (mm)", title="Violin: deflection by material")
sc_ = ax[1, 1].scatter(base_mc[:, 0], base_mc[:, 1], c=base_mc[:, 2], cmap="RdYlGn", s=18)
ax[1, 1].set(xlabel="Max stress (MPa)", ylabel="Max deflection (mm)", title="Scatter: stress vs deflection (colour = FoS)"); fig.colorbar(sc_, ax=ax[1, 1])
fig.tight_layout(); plt.show()

# ### Sensitivity (tornado) and Pareto front
# Tornado: effect of ±10 % on each input. Pareto: random sections, keeping those that pass both checks and finding the lightest-for-stiffness designs.

base = beam_in
def vary(b, key, f):
    s = b.section
    if key == "Span L": return replace(b, length_m=b.length_m*f, point_loads=tuple((p, a*f) for p, a in b.point_loads))
    if key == "Young's modulus E": return replace(b, material=Material(b.material.name, b.material.youngs_gpa*f, b.material.yield_mpa, b.material.density_kg_m3))
    if key == "UDL": return replace(b, udl_kn_per_m=b.udl_kn_per_m*f)
    if key == "Point loads": return replace(b, point_loads=tuple((p*f, a) for p, a in b.point_loads))
    if key == "Width b": return replace(b, section=Rectangle(s.width_mm*f, s.height_mm))
    if key == "Depth h": return replace(b, section=Rectangle(s.width_mm, s.height_mm*f))
keys = ["Span L", "Young's modulus E", "UDL", "Point loads", "Width b", "Depth h"]
r0_ = compute_beam(base, samples=201)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a_, attr, ttl in ((ax[0], "max_deflection_mm", "deflection"), (ax[1], "max_stress_mpa", "bending stress")):
    lo = [100*(getattr(compute_beam(vary(base, k, .9), samples=201), attr)/getattr(r0_, attr) - 1) for k in keys]
    hi = [100*(getattr(compute_beam(vary(base, k, 1.1), samples=201), attr)/getattr(r0_, attr) - 1) for k in keys]
    o = np.argsort([max(abs(l), abs(h)) for l, h in zip(lo, hi)])
    a_.barh([keys[i] for i in o], [lo[i] for i in o], color="tab:blue", label="-10 %")
    a_.barh([keys[i] for i in o], [hi[i] for i in o], color="tab:orange", label="+10 %")
    a_.axvline(0, color="k", lw=.8); a_.set_xlabel(f"Change in max {ttl} (%)"); a_.set_title(f"Tornado: sensitivity of {ttl}"); a_.legend()
fig.tight_layout(); plt.show()

cands = []
for _ in range(260):
    kind = rng.choice(["Rectangle", "Hollow rect", "I-section", "Circle", "Hollow circle"])
    if kind == "Rectangle": s_ = Rectangle(rng.uniform(60, 250), rng.uniform(100, 500))
    elif kind == "Hollow rect": s_ = HollowRect(rng.uniform(80, 250), rng.uniform(120, 450), rng.uniform(4, 12))
    elif kind == "I-section": s_ = ISection(rng.uniform(80, 250), rng.uniform(6, 25), rng.uniform(100, 450), rng.uniform(4, 14))
    elif kind == "Circle": s_ = Circle(rng.uniform(80, 350))
    else: s_ = HollowCircle(rng.uniform(100, 350), rng.uniform(4, 14))
    r_ = compute_beam(replace(beam_in, section=s_), samples=201)
    cands.append(dict(kind=str(kind), mass=section_area(s_)*beam_in.material.density_kg_m3, defl=r_.max_deflection_mm,
                      stress=r_.max_stress_mpa, fos=r_.factor_of_safety,
                      ok=r_.factor_of_safety >= 1.5 and r_.span_over_deflection >= DEFL_LIMIT))
feas = sorted([c for c in cands if c["ok"]], key=lambda c: c["mass"])
front, best = [], math.inf
for c in feas:
    if c["defl"] < best: front.append(c); best = c["defl"]
kinds = ["Rectangle", "Hollow rect", "I-section", "Circle", "Hollow circle"]; kc = {k: plt.get_cmap("tab10")(i) for i, k in enumerate(kinds)}
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].scatter([c["mass"] for c in cands if not c["ok"]], [c["defl"] for c in cands if not c["ok"]], c="lightgray", s=14, label="Fails a check")
for k in kinds: ax[0].scatter([c["mass"] for c in feas if c["kind"] == k], [c["defl"] for c in feas if c["kind"] == k], c=[kc[k]], s=26, label=k)
if front: ax[0].step([c["mass"] for c in front], [c["defl"] for c in front], where="post", color="k", lw=1.5, label="Pareto front")
ax[0].set(xlabel="Mass (kg/m)", ylabel="Max deflection (mm)", yscale="log", title=f"Pareto front: lightest vs stiffest ({len(feas)} of {len(cands)} pass)"); ax[0].legend(fontsize=7)
ax3 = fig.add_subplot(1, 2, 2, projection="3d"); ax[1].remove()
for k in kinds:
    sel = [c for c in feas if c["kind"] == k]
    ax3.scatter([c["mass"] for c in sel], [c["defl"] for c in sel], [c["stress"] for c in sel], c=[kc[k]], s=22, label=k)
ax3.set(xlabel="Mass (kg/m)", ylabel="Deflection (mm)", zlabel="Stress (MPa)", title="3D scatter of feasible designs"); ax3.legend(fontsize=7)
fig.tight_layout(); plt.show()

# ### Heat maps, contours, radar and dual-axis

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
im = ax[0].imshow(FOS, origin="lower", aspect="auto", extent=[widths[0], widths[-1], depths[0], depths[-1]], cmap="viridis")
cs = ax[0].contour(Bg, Hg, FOS, levels=[1.5, 3, 6], colors="w"); ax[0].clabel(cs, fmt="FoS %g", fontsize=8)
ax[0].set(xlabel="Width (mm)", ylabel="Depth (mm)", title="Heat map: factor of safety"); fig.colorbar(im, ax=ax[0])
feasible = ((FOS >= 1.5) & (LD >= DEFL_LIMIT)).astype(float)
ax[1].contourf(Bg, Hg, feasible, levels=[-.5, .5, 1.5], colors=["#f4c7c3", "#c7e9c0"])
ax[1].contour(Bg, Hg, FOS, levels=[1.5], colors="tab:blue"); ax[1].contour(Bg, Hg, LD, levels=[DEFL_LIMIT], colors="tab:red")
ax[1].set(xlabel="Width (mm)", ylabel="Depth (mm)", title="Contour: feasible region (green)")
ax[1].legend(handles=[Patch(color="#c7e9c0", label="Passes both"), plt.Line2D([], [], color="tab:blue", label="FoS = 1.5"), plt.Line2D([], [], color="tab:red", label=f"L/{DEFL_LIMIT}")], fontsize=8)
im2 = ax[2].imshow(sl2["T"], origin="lower", aspect="auto", extent=[0, sl2["x"][-1]*1e3, 0, sl2["t"][-1]], cmap="inferno")
ax[2].set(xlabel="Distance from centre (mm)", ylabel="Time (s)", title="Heat map: transient slab T(x, t)"); fig.colorbar(im2, ax=ax[2], label="°C")
fig.tight_layout(); plt.show()

# Radar chart of sections and dual-axis fin plot
metrics = {}
for n, s_ in SECS.items():
    r_ = compute_beam(replace(beam_in, section=s_), samples=201); mass = section_area(s_)*beam_in.material.density_kg_m3
    metrics[n] = [s_.inertia, 1/r_.max_stress_mpa, 1/mass, r_.span_over_deflection, beam_in.material.youngs_gpa*1e9*s_.inertia/mass]
M_ = np.array(list(metrics.values())); M_ = M_/M_.max(axis=0)
labels = ["Stiffness I", "Strength 1/σ", "Lightness 1/mass", "L/deflection", "EI per mass"]
ang = np.linspace(0, 2*pi, len(labels), endpoint=False); ang = np.append(ang, ang[0])
fig = plt.figure(figsize=(13, 5))
ra = fig.add_subplot(1, 2, 1, polar=True)
for (n, _), row in zip(metrics.items(), M_):
    v = np.append(row, row[0]); ra.plot(ang, v, label=n); ra.fill(ang, v, alpha=.12)
ra.set_xticks(ang[:-1]); ra.set_xticklabels(labels, fontsize=8); ra.set_title("Radar: sections (1 = best of the four)"); ra.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
a2 = fig.add_subplot(1, 2, 2)
Lf = np.linspace(0.01, 0.15, 60); fo = [rect_fin(25, 200, 0.1, 0.005, L_, 100, 25) for L_ in Lf]
a2.plot(Lf*1e3, [o["Q"] for o in fo], color="tab:red"); a2.set_xlabel("Fin length (mm)"); a2.set_ylabel("Heat rate Q (W)", color="tab:red")
a3 = a2.twinx(); a3.plot(Lf*1e3, [o["efficiency"] for o in fo], color="tab:blue"); a3.set_ylabel("Efficiency", color="tab:blue"); a3.grid(False)
a2.set_title("Dual-axis line: fin heat rate and efficiency"); fig.tight_layout(); plt.show()

# ## 8. Comparison tables
# Cells are colour-scaled (green = better) when `jinja2` is installed; otherwise plain tables are shown.

rows = []
for n, s_ in SECS.items():
    r_ = compute_beam(replace(beam_in, section=s_)); mass = section_area(s_)*beam_in.material.density_kg_m3
    rows.append({"Section": n, "Area (cm²)": section_area(s_)*1e4, "Mass (kg/m)": mass, "I (cm⁴)": s_.inertia*1e8,
                 "Max stress (MPa)": r_.max_stress_mpa, "Deflection (mm)": r_.max_deflection_mm, "FoS": r_.factor_of_safety,
                 "L/deflection": r_.span_over_deflection, "EI/mass (kN·m² per kg/m)": beam_in.material.youngs_gpa*1e9*s_.inertia/mass/1e3})
sec_df = pd.DataFrame(rows).set_index("Section")
print(f"Table 1: sections ({beam_in.material.name}, current loading)")
show(styled(sec_df, high_good=["FoS", "L/deflection", "EI/mass (kN·m² per kg/m)", "I (cm⁴)"], low_good=["Mass (kg/m)", "Max stress (MPa)", "Deflection (mm)"]))

rows = []
for m_ in MATERIALS.values():
    r_ = compute_beam(replace(beam_in, material=m_)); mass = section_area(beam_in.section)*m_.density_kg_m3
    rows.append({"Material": m_.name, "E (GPa)": m_.youngs_gpa, "Yield (MPa)": m_.yield_mpa, "Density (kg/m³)": m_.density_kg_m3,
                 "E/ρ (MN·m/kg)": m_.youngs_gpa*1e9/m_.density_kg_m3/1e6, "Mass (kg/m)": mass,
                 "Deflection (mm)": r_.max_deflection_mm, "FoS": r_.factor_of_safety})
mat_df = pd.DataFrame(rows).set_index("Material")
mat_df["Overall rank"] = (mat_df["FoS"].rank(ascending=False) + mat_df["Deflection (mm)"].rank() + mat_df["Mass (kg/m)"].rank()).rank(method="min").astype(int)
print("\nTable 2: materials (same section and loading)")
show(styled(mat_df.sort_values("Overall rank"), high_good=["FoS", "E/ρ (MN·m/kg)", "Yield (MPa)"], low_good=["Mass (kg/m)", "Deflection (mm)"]))

bare_q = walls["Brick only"]["Q"]
rows = [{"Wall": n, "R total (K/W)": w_["R_total"], "U (W/m²·K)": w_["U"], "Heat loss Q (W)": w_["Q"],
         "Saving vs bare (%)": 100*(1 - w_["Q"]/bare_q), "Hot face (°C)": w_["temps"][1], "Cold face (°C)": w_["temps"][-2]}
        for n, w_ in walls.items()]
wall_df = pd.DataFrame(rows).set_index("Wall")
print("Table 3: wall insulation options (1 m², fluids at 100 °C and -5 °C)")
show(styled(wall_df, high_good=["Saving vs bare (%)"], low_good=["U (W/m²·K)", "Heat loss Q (W)"]))

rows = [{"NTU": n, "Counterflow ε": hx_effectiveness(n, .5, "counter"), "Parallel ε": hx_effectiveness(n, .5, "parallel")} for n in (0.5, 1, 2, 3, 5)]
hx_df = pd.DataFrame(rows).set_index("NTU"); hx_df["Counterflow advantage (%)"] = 100*(hx_df["Counterflow ε"]/hx_df["Parallel ε"] - 1)
print("\nTable 4: heat exchanger arrangements (Cr = 0.5)")
show(styled(hx_df, high_good=["Counterflow ε", "Parallel ε"], fmt="{:,.3f}"))

modes = pd.DataFrame([
    {"Mode": "Pipe conduction (45 W/m·K, ΔT 120 K)", "Q (W)": cylinder(150, 30, 45, 10, .025, .03)},
    {"Mode": "Convection (h 25, A 2 m², ΔT 60 K)", "Q (W)": convection(25, 2, 80, 20)},
    {"Mode": "Radiation (ε 0.9, 200 °C to 25 °C)", "Q (W)": radiation(.9, 1, 200, 25)},
    {"Mode": "Fin (Al, 100 mm wide, 50 mm long)", "Q (W)": rect_fin(25, 200, .1, .005, .05, 100, 25)["Q"]},
]).set_index("Mode")
print("\nTable 5: example heat-transfer modes")
show(styled(modes, fmt="{:,.1f}"))

# ## 9. Design report
# One table that combines the beam solver, self-weight and the limit-state checks for the current `beam_in`. Change `beam_in` in section 5 and re-run this section.

def design_report(b: BeamInput, gamma_load=1.5, gamma_material=1.1, defl_limit=360) -> pd.DataFrame:
    # Service-load results (with self-weight), factored-load strength check and PASS/FAIL summary.
    lsc = limit_state_check(b, gamma_load=gamma_load, gamma_material=gamma_material, defl_limit=defl_limit)
    svc = compute_beam(with_self_weight(b))
    rows = {
        "Section mass (kg/m)": section_area(b.section)*b.material.density_kg_m3,
        "Self-weight (kN/m)": self_weight_kn_per_m(b.material, b.section),
        "Max moment, service (kN·m)": svc.max_moment_knm,
        "Max deflection, service (mm)": svc.max_deflection_mm,
        "Factor of safety, service": svc.factor_of_safety,
        "Strength (ULS) result": lsc.loc["ULS bending stress", "Result"],
        f"Deflection (SLS) result, L/{defl_limit:g}": lsc.loc[f"SLS deflection (L/{defl_limit:g})", "Result"],
    }
    rows = {k: (round(v, 3) if isinstance(v, (float, np.floating)) else v) for k, v in rows.items()}
    return pd.DataFrame({"Value": rows})

# Self-test: the report must agree with the underlying functions
rep = design_report(beam_in)
close(float(rep.loc["Self-weight (kN/m)", "Value"]), round(self_weight_kn_per_m(beam_in.material, beam_in.section), 3), rel=1e-6, abs_=1e-3)
assert rep.loc["Strength (ULS) result", "Value"] in ("PASS", "FAIL")
TESTS_PASSED.append("Design report")

report = design_report(beam_in, defl_limit=DEFL_LIMIT)
if EXPORT:
    report.to_csv("design_report.csv"); print("Wrote design_report.csv")
show(report)

# ### Material screening
# Same section, span and loading, checked against every material in the library.

screen_rows = []
for m_ in MATERIALS.values():
    rep_m = design_report(replace(beam_in, material=m_), defl_limit=DEFL_LIMIT)
    screen_rows.append({"Material": m_.name,
                        "Mass (kg/m)": rep_m.loc["Section mass (kg/m)", "Value"],
                        "FoS (service)": rep_m.loc["Factor of safety, service", "Value"],
                        "Strength (ULS)": rep_m.loc["Strength (ULS) result", "Value"],
                        "Deflection (SLS)": rep_m.loc[f"Deflection (SLS) result, L/{DEFL_LIMIT:g}", "Value"]})
screen = pd.DataFrame(screen_rows).set_index("Material")
screen["Governing check"] = np.where(screen["Strength (ULS)"] == "FAIL", "Strength",
                             np.where(screen["Deflection (SLS)"] == "FAIL", "Deflection", "None (passes)"))
assert len(screen) == len(MATERIALS)
show(screen)

# ## 9b. Load combinations
# Dead (G) and live (Q) UDLs with user-set factors. The factors are placeholders: take the real values from the design code you are working to.

G_KN_M, Q_KN_M = 8.0, 12.0                     # unfactored dead and live UDL (kN/m)
combos = {"Dead only (SLS)": (1.0, 0.0), "Dead + live (SLS)": (1.0, 1.0), "Dead + live (ULS, placeholder 1.35/1.5)": (1.35, 1.5)}

def with_udl(b, w):
    return replace(b, udl_kn_per_m=w)

rows = []
for name, (fg, fq) in combos.items():
    r_c = compute_beam(with_udl(replace(beam_in, point_loads=()), fg*G_KN_M + fq*Q_KN_M))
    rows.append({"Combination": name, "Load (kN/m)": fg*G_KN_M + fq*Q_KN_M,
                 "Max moment (kN·m)": r_c.max_moment_knm, "Max deflection (mm)": r_c.max_deflection_mm,
                 "Max stress (MPa)": r_c.max_stress_mpa})
combo_df = pd.DataFrame(rows).set_index("Combination").round(3)

# Self-test: the solver is linear, so moments and deflections superpose (dead + live = combined)
rg = compute_beam(with_udl(replace(beam_in, point_loads=()), G_KN_M))
rq = compute_beam(with_udl(replace(beam_in, point_loads=()), Q_KN_M))
rb = compute_beam(with_udl(replace(beam_in, point_loads=()), G_KN_M + Q_KN_M))
close(rb.max_moment_knm, rg.max_moment_knm + rq.max_moment_knm, rel=1e-6)
close(rb.max_deflection_mm, rg.max_deflection_mm + rq.max_deflection_mm, rel=1e-6)
TESTS_PASSED.append("Load combinations")
show(combo_df)

# ## 9c. Beam from a file, and HTML report
# Describe a beam in JSON (sections: Rectangle, Circle, HollowRect, HollowCircle, ISection). The notebook writes a sample file, reads it back, and produces an HTML report.

import json as _json, html as _html

SECTION_TYPES = {"Rectangle": Rectangle, "Circle": Circle, "HollowRect": HollowRect,
                 "HollowCircle": HollowCircle, "ISection": ISection}

def beam_from_dict(d):
    s = d["section"]
    cls = SECTION_TYPES[s["type"]]
    sec = cls(**{k: v for k, v in s.items() if k != "type"})
    mat = MATERIALS[d["material"]]
    loads = tuple((float(p), float(a)) for p, a in d.get("point_loads", []))
    return BeamInput(d["support"], float(d["length_m"]), mat, sec, float(d.get("udl_kn_per_m", 0.0)), loads)

sample = {"support": "simply_supported", "length_m": 6.0, "material": "Steel S355",
          "section": {"type": "Rectangle", "width_mm": 150, "height_mm": 300},
          "udl_kn_per_m": 10, "point_loads": [[25, 2.5], [15, 4.5]]}
with open("beam_input.json", "w") as f: _json.dump(sample, f, indent=2)

with open("beam_input.json") as f: loaded = beam_from_dict(_json.load(f))
r_file, r_nb = compute_beam(loaded), compute_beam(beam_in)
close(r_file.max_moment_knm, r_nb.max_moment_knm, rel=1e-12)
close(r_file.max_deflection_mm, r_nb.max_deflection_mm, rel=1e-12)
print("Loaded beam_input.json: Mmax =", round(r_file.max_moment_knm, 2), "kN·m (matches in-notebook beam)")

def write_html_report(b, path="beam_report.html"):
    rep = design_report(b, defl_limit=DEFL_LIMIT)
    combo = combo_df.to_html(border=0)
    rows = "".join(f"<tr><td>{_html.escape(str(k))}</td><td>{_html.escape(str(v))}</td></tr>" for k, v in rep["Value"].items())
    page = ("<!doctype html><meta charset='utf-8'><title>BeamHeat report</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:820px;margin:2em auto;color:#222}"
            "table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #bbb;padding:4px 10px;text-align:left}"
            "small{color:#666}</style>"
            f"<h1>Beam design report</h1><p>{_html.escape(b.support.replace('_',' '))}, span {b.length_m:g} m, "
            f"{_html.escape(b.material.name)}, section {_html.escape(str(b.section))}</p>"
            f"<h2>Design summary</h2><table>{rows}</table>"
            f"<h2>Load combinations</h2>{combo}"
            "<p><small>Educational tool. Verify with the applicable code and a qualified engineer.</small></p>")
    with open(path, "w", encoding="utf-8") as f: f.write(page)
    return path

rp = write_html_report(beam_in)
txt = open(rp, encoding="utf-8").read()
assert "Design summary" in txt and ("PASS" in txt or "FAIL" in txt)
TESTS_PASSED.append("File input and HTML report")
print("Wrote", rp)

# ## 10. 2-D conduction, fatigue check and PDF report
# Assumptions are stated in the code. Ultimate strength and endurance limit are estimates for steel, not material test values; the S-N slope of 3 is a common default. Replace them with data for your material.

### 10a. 2-D steady conduction, finite differences
def conduction_2d(nx, ny, Lx, Ly, T_left, T_right, T_bottom, T_top):
    # Interior nodes solve Laplace's equation; edges are fixed temperatures. Nodes are 0..nx-1 by 0..ny-1.
    if nx < 3 or ny < 3 or min(Lx, Ly) <= 0: raise ValueError("Grid needs at least 3x3 nodes and positive sizes")
    dx, dy = Lx/(nx - 1), Ly/(ny - 1)
    # Edge temperatures: a number (uniform) or a function of position along the edge
    xs_, ys_ = np.linspace(0, Lx, nx), np.linspace(0, Ly, ny)
    edge = lambda v, pts: np.array([v(p) for p in pts]) if callable(v) else np.full(len(pts), float(v))
    T = np.zeros((ny, nx))
    T[:, 0], T[:, -1] = edge(T_left, ys_), edge(T_right, ys_)
    T[0, :], T[-1, :] = edge(T_bottom, xs_), edge(T_top, xs_)
    idx = lambda i, j: j*nx + i
    N = nx*ny
    A = np.zeros((N, N)); b = np.zeros(N)
    cx, cy = 1/dx**2, 1/dy**2
    for j in range(ny):
        for i in range(nx):
            p = idx(i, j)
            if i in (0, nx-1) or j in (0, ny-1):
                A[p, p] = 1; b[p] = T[j, i]
            else:
                A[p, p] = -2*(cx + cy)
                A[p, idx(i-1, j)] = cx; A[p, idx(i+1, j)] = cx
                A[p, idx(i, j-1)] = cy; A[p, idx(i, j+1)] = cy
    sol = np.linalg.solve(A, b)
    return np.linspace(0, Lx, nx), np.linspace(0, Ly, ny), sol.reshape(ny, nx)

# Test: linear profile in x with matching top and bottom gives the exact solution T = 100(1 - x/Lx)
xs_t, ys_t, Tt = conduction_2d(21, 11, 2.0, 1.0, 100, 0, lambda x: 100*(1 - x/2.0), lambda x: 100*(1 - x/2.0))
exact = 100*(1 - xs_t[None, :]/2.0)*np.ones((len(ys_t), 1))
assert np.allclose(Tt, exact, atol=1e-8), "2-D solver does not reproduce the linear test case"
TESTS_PASSED.append("2-D conduction")
print("2-D conduction test: max error", float(np.abs(Tt - exact).max()))

# Example: hot left wall (80 C), other walls at 20 C
xg, yg, Tg = conduction_2d(61, 31, 0.6, 0.3, 80, 20, 20, 20)
fig, ax = plt.subplots(figsize=(8, 3.8))
cs = ax.contourf(xg, yg, Tg, levels=20, cmap="inferno"); fig.colorbar(cs, label="Temperature (°C)")
ax.set(xlabel="x (m)", ylabel="y (m)", title="Steady 2-D temperature field: hot left wall")
plt.show()

### 10b. Fatigue check
SU_FACTOR, SE_FACTOR, SN_SLOPE = 1.25, 0.5, 3.0      # assumptions: Su ~ 1.25 Sy, Se = 0.5 Su, S-N slope 3

def fatigue_limits(material):
    # Estimated ultimate strength and endurance limit (MPa). Replace with measured values where available.
    su = SU_FACTOR*material.yield_mpa
    se = min(SE_FACTOR*su, 700.0)
    return su, se

def goodman_factor(sigma_a, sigma_m, se, su):
    # Modified Goodman: n = 1 / (sigma_a/Se + sigma_m/Su). n >= 1 means no fatigue failure predicted.
    if se <= 0 or su <= 0: raise ValueError("Se and Su must be greater than 0")
    d = sigma_a/se + sigma_m/su
    return math.inf if d <= 0 else 1/d

def miner_damage(blocks, se, cycles_at_se=1e6, slope=SN_SLOPE):
    # blocks: [(stress_range_MPa, applied_cycles), ...]. Damage D = sum n/N with N = 1e6 (Se/S)^m for S > Se.
    D = 0.0
    for s, n_app in blocks:
        if s <= se: continue                     # below the endurance limit: no damage (infinite life)
        D += n_app/(cycles_at_se*(se/s)**slope)
    return D

su_b, se_b = fatigue_limits(beam_in.material)
r_dead = compute_beam(with_udl(replace(beam_in, point_loads=()), G_KN_M))
r_full = compute_beam(with_udl(replace(beam_in, point_loads=()), G_KN_M + Q_KN_M))
s_min, s_max = r_dead.max_stress_mpa, r_full.max_stress_mpa
s_a, s_m = (s_max - s_min)/2, (s_max + s_min)/2
n_good = goodman_factor(s_a, s_m, se_b, su_b)
stress_range = 2*s_a
D = miner_damage([(stress_range, 2e5)], se_b)          # e.g. 200,000 live-load cycles over the design life

# Self-tests
close(goodman_factor(se_b, 0, se_b, su_b), 1.0, rel=1e-12)
close(miner_damage([(se_b*1.0000001, 1e6)], se_b), 1.0, rel=1e-3)
assert miner_damage([(0.5*se_b, 1e12)], se_b) == 0.0
TESTS_PASSED.append("Fatigue check")
fat = pd.Series({"Su assumed (MPa)": round(su_b, 1), "Se assumed (MPa)": round(se_b, 1),
                 "Stress range (MPa)": round(stress_range, 2), "Mean stress (MPa)": round(s_m, 2),
                 "Goodman factor n": round(n_good, 3), "Miner damage (200k cycles)": round(D, 6),
                 "Fatigue result": "PASS" if (n_good >= 1 and D <= 1) else "FAIL"}, name="Value").to_frame()
show(fat)

### 10c. PDF report
from matplotlib.backends.backend_pdf import PdfPages

def write_pdf_report(b, path="beam_report.pdf"):
    rep = design_report(b, defl_limit=DEFL_LIMIT)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.95, "Beam and heat transfer design report", fontsize=16, weight="bold")
        fig.text(0.08, 0.92, f"{b.support.replace('_', ' ')}, span {b.length_m:g} m, {b.material.name}", fontsize=10)
        y = 0.88
        fig.text(0.08, y, "Design summary", fontsize=12, weight="bold"); y -= 0.03
        for k, v in rep["Value"].items():
            fig.text(0.1, y, f"{k}: {v}", fontsize=9); y -= 0.022
        y -= 0.02
        fig.text(0.08, y, "Load combinations", fontsize=12, weight="bold"); y -= 0.03
        for name, row in combo_df.iterrows():
            fig.text(0.1, y, f"{name}: M {row['Max moment (kN·m)']:.2f} kN·m, defl {row['Max deflection (mm)']:.2f} mm", fontsize=9); y -= 0.022
        y -= 0.02
        fig.text(0.08, y, "Fatigue (assumed Su, Se and S-N slope; see section 10b)", fontsize=12, weight="bold"); y -= 0.03
        for k, v in fat["Value"].items():
            fig.text(0.1, y, f"{k}: {v}", fontsize=9); y -= 0.022
        fig.text(0.08, 0.04, "Educational tool. Verify with the applicable code and a qualified engineer.", fontsize=8, style="italic")
        pdf.savefig(fig); plt.close(fig)
        fig2, ax2 = plt.subplots(figsize=(8.27, 5))
        cs2 = ax2.contourf(xg, yg, Tg, levels=20, cmap="inferno"); fig2.colorbar(cs2, label="Temperature (°C)")
        ax2.set(xlabel="x (m)", ylabel="y (m)", title="Appendix: 2-D temperature field")
        pdf.savefig(fig2); plt.close(fig2)
    return path

pdf_path = write_pdf_report(beam_in)
with open(pdf_path, "rb") as f: head = f.read(5)
assert head == b"%PDF-"
TESTS_PASSED.append("PDF report")
print("Wrote", pdf_path)

# ### Self-test summary

AREAS = ["Beam closed form", "General beam solver", "Heat transfer", "Extra engineering tools", "Design report", "Load combinations", "File input and HTML report", "2-D conduction", "Fatigue check", "PDF report"]
summary = pd.DataFrame({"Status": ["PASS" if a in TESTS_PASSED else "NOT RUN" for a in AREAS]}, index=AREAS)
summary.index.name = "Self-test block"
show(summary)

# ---
# MIT License. Original app by Harpreet Singh. Educational use only.
