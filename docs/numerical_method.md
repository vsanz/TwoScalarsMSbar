# Numerical Method

This note records the numerical conventions used by the code.

## Kinematics

The non-relativistic velocity convention is

```text
v = p / M,
v_rel = 2 v,
E = M v^2,
x = M / T.
```

The annihilation rate entering thermal averaging and the Boltzmann equation is always

```text
sigma_v_rel(v).
```

## Dimensionless Variables

For phenomenology scans the code uses

```text
r = mphi / M,
gk = kappa / M,
alpha = gk^2 / (4 pi),
eta = alpha M / mphi = gk^2 / (4 pi r).
```

Approximate Sommerfeld resonance locations are overlaid using

```text
eta_n = pi^2 n^2 / 6.
```

In the `(r, gk)` plane these curves correspond to

```text
gk = sqrt(4 pi r eta_n).
```

## Sommerfeld and Contact-Resummed Enhancement

The standard Sommerfeld factor is computed by solving the Yukawa Schrodinger problem. The full contact-resummed enhancement is

```text
S_full(v) = S_standard(v) / |1 + u(mu) G_MSbar(0; E)|^2.
```

The imaginary part of the contact coupling is matched to the tree-level annihilation rate with

```text
(sigma v_rel)_tree = 2 (-Im u).
```

The real part of `u(mu)` is controlled mainly by the heavy quartic `lambda_h` in the scans used for the relic-rescue phenomenology.

## Thermal Average

The thermal average is evaluated as

```text
<sigma v_rel>(x)
  = (4 x^(3/2) / sqrt(pi))
    integral_0^infty dv v^2 exp(-x v^2) sigma_v_rel(v).
```

For numerical stability the code changes variables to

```text
y = sqrt(x) v,
```

so that

```text
<sigma v_rel>(x)
  = (4 / sqrt(pi))
    integral_0^ymax dy y^2 exp(-y^2) sigma_v_rel(y / sqrt(x)).
```

The default integration uses `scipy.integrate.quad` with `ymax = 8`. Some scan scripts use fixed quadrature nodes for speed while preserving the same convention.

## Boltzmann Equation

The relic abundance is computed by solving

```text
dY/dx = - s(T) <sigma v_rel>(x) / (H(T) x) (Y^2 - Yeq^2),
T = M / x.
```

The default implementation assumes radiation domination with constant

```text
gstar = 90,
gstar_s = 90,
Mpl = 1.2209e19 GeV.
```

For a real scalar, `g_chi = 1` and

```text
Yeq(x) = 45 / (4 pi^4) (g_chi / gstar_s) x^2 K_2(x).
```

The solver precomputes `<sigma v_rel>(x)` on a logarithmic grid, interpolates `log <sigma v>` as a function of `log x`, and solves the stiff Boltzmann equation using `scipy.integrate.solve_ivp` with an implicit method.

The present constant-`gstar` treatment can be replaced later by temperature-dependent tables.

## Relic Density

After solving for `Y_infinity`, the code reports

```text
Omega h^2 = M s0 Y_infinity / rho_crit_over_h2,
```

with

```text
s0 = 2891.2 cm^-3,
rho_crit_over_h2 = 1.05375e-5 GeV cm^-3.
```

## Resonance Caveats

Near Sommerfeld resonances the late-time enhancement can keep changing the relic abundance at large `x`. Scan scripts include convergence checks in `x_final`; for precision results, compare at least `x_final = 1e4, 1e5, 1e6`.

