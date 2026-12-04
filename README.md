# kagomePairs-xxz0

Hard-core electron pairs on kagome tuned to the XXZ0 point (Changlani et al.), checked against exact diag of the full attractive Hubbard model on a 12-site torus.

## results

- The 2nd order pair model (H2) sits exactly at XXZ0: 2 pairs on 12 sites give an exact 8-fold degenerate ground state.
- The full Hubbard model lifts that degeneracy. The splitting goes like t³/U² (gap·|U| ≈ 5.0, 4.5, 4.4 for U = -40, -160, -640).
- The derived 3rd order triangle terms (ring + correlated pair hop) reproduce the splitting, and agree better as |U| grows.
- The flux pattern decides how it splits: **uniform** flux gives a unique ground state, **staggered** flux leaves 3 states degenerate.

Lowest levels relative to E0, units of J = 4t²/|U|, U = -160:

| | full | H2 | H2+H3 |
|---|---|---|---|
| uniform | 0, 0.0281, 0.0505 ×3 | 0 ×8 | 0, 0.0268, 0.0503 ×3 |
| staggered | 0 ×3, 0.0144 ×2 | 0 ×8 | 0 ×3, 0.0147 ×2 |

Full output in `runs/`.

```
pip install -r requirements.txt
python scripts/splitting.py
```
