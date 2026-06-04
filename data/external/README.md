Borsanyi thermodynamics input
============================

`geff_heff_Borsanyi.dat` is the local table used for the universal relic scan.

- Column 1: temperature `T` in GeV
- Column 2: `sqrt(gstar)(T)` for the Boltzmann prefactor
- Column 3: `heff(T)` when available

The current universal scan uses column 2 directly in the Boltzmann prefactor.
By default it keeps the equilibrium-yield treatment at constant `gstar_s`,
matching the requested approximation when only `sqrt(gstar)` is guaranteed.
The optional `--use-table-heff-for-yeq` flag in
[`scripts/scans/universal_relic_scan.py`](/Users/veronicasanz/Documents/GitHub/TwoScalarsMSbar/scripts/scans/universal_relic_scan.py)
switches `Yeq` to the third-column `heff(T)` when desired.
