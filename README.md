# BeamHeat Calc

A Python toolkit for beam design and heat transfer, ported from the BeamHeat Android app (Harpreet Singh, MIT licence) and extended for notebook use.

Educational tool: elastic, small-deflection, prismatic beams with downward loads; steady-state heat transfer (plus lumped and transient cooling). Verify real designs with the applicable code and a qualified engineer.

## Diagrams

### How the pieces fit together
```mermaid
flowchart LR
    A[beam_input.json] -->|section 9c loader| B[BeamInput]
    B --> C[Closed-form beam solver]
    B --> D[General FE beam solver]
    C --> E[Design report]
    E --> F[beam_report.html]
    E --> G[beam_report.pdf]
    C --> H[Fatigue check: Goodman and Miner]
    H --> G
    I[Heat transfer: walls, pipes, fins, 2-D grid] --> G
```

### Notebook structure
```mermaid
flowchart TB
    S1[1 Setup] --> S2[2 Beam core] --> S3[3 Heat core] --> S4[4 Self-tests]
    S4 --> S5[5 Beam calculator] --> S5b[5b General solver]
    S5b --> S6[6 Heat transfer] --> S6b[6b Vibration, buckling, convection]
    S6b --> S7[7 Visualisation gallery] --> S8[8 Comparison tables]
    S8 --> S9[9 Design report, load combinations, file input]
    S9 --> S10[10 2-D conduction, fatigue, PDF report]
```

### Beam state under the closed-form solver
```mermaid
flowchart LR
    W[UDL w and point loads P] --> R[Reactions RA, RB]
    R --> V[Shear V(x)]
    V --> M[Moment M(x)]
    M --> S[Bending stress sigma = M c / I]
    M --> Y[Deflection y(x) = EI-based formulas]
    S --> FOS[Factor of safety = yield / sigma]
    Y --> LD[L / deflection ratio]
```

### Sample figures
![Figure 1](fig_01.png)
![Figure 2](fig_02.png)
![Figure 12](fig_12.png)
![Figure 29](fig_29.png)
![Figure 30](fig_30.png)

## Quick start
1. Install Python 3.9+ with `numpy`, `pandas`, `matplotlib`. Optional: `jinja2`, `ipywidgets`, `ipympl`.
2. Open `beam_heat_calc.ipynb` in Jupyter or VS Code and run all cells, or run `python beam_heat_calc.py`.
3. Edit `beam_input.json` and re-run section 9c to analyse your own beam.

## Files
- `beam_heat_calc.ipynb`: the notebook, with outputs rendered.
- `beam_heat_calc.py`: the same code as a script.
- `beam_input.json`: sample beam description.
- `beam_report.html`, `beam_report.pdf`: sample design reports.
- `fig_NN.png`: rendered figures.

## Notes
- Load factors in section 9b are placeholders. Use the values from your design code.
- Fatigue inputs (Su = 1.25 Sy, Se = 0.5 Su, S-N slope 3) are estimates. Replace them with material data.
- Units: beam in m, kN, kN-m, GPa, mm; output kN, kN-m, MPa, mm. Heat in SI.

## Licence
MIT. Original app by Harpreet Singh.
