# Why Does My Phone Flip? (Dzhanibekov effect)

Code for my IF2123 Linear Algebra and Geometry paper (ITB, 2026):
*Why Does My Phone Flip? The Dzhanibekov Effect: Eigenvalue Stability Analysis and Quaternion Simulation of the Intermediate Axis Theorem*.

## Files

| File | What it does |
|---|---|
| `sim.py` | Inertia of a box, Jacobian of Euler's equations, quaternion RK4 simulator, conserved quantities |
| `analysis.py` | Reads a phyphox CSV, eigen coordinates `z_u` and `z_s`, growth slope, SVD estimate of inertia ratios |
| `analyze_toss.py` | Command line tool that turns one recorded toss into figures and table numbers |
| `make_figures.py` | Makes the simulation figures of the paper |
| `compute_numbers.py` | Prints the numbers used in the theory and simulation sections |
| `test_paper.py` | Tests (`pytest`) |
| `data/` | My gyroscope recordings from phyphox |

## Usage

```bash
pip install -r requirements.txt
pytest test_paper.py
python make_figures.py figures

# one recorded toss
python analyze_toss.py preview data/x_01.csv
python analyze_toss.py flight data/x_01.csv T0 T1 --phone MASS WIDTH HEIGHT THICKNESS
```

Phone axes follow phyphox: x to the right of the screen, y toward the top, z out of the screen.
Angular velocity is in rad/s.
