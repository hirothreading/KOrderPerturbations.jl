# First-order solution of Dynare's k-order solver (Dynare++ `FirstOrder::solve`).
# Ported from Dynare 7.2's mex/sources/libkorder/kord/first_order.cc (C++ source of the
# k_order_perturbation MEX, not installed with Dynare 7.2: read in the 7.2 tag of the Dynare
# repository), Copyright (C) Dynare Team, GPL-3. Moved here from Dynare.jl's
# src/korder_first_order.jl (2026-12-23): same algorithm and operations; added here the checks of
# the index vectors and the eigenvalues in the result.

using FastLapackInterface
using LinearAlgebra

export korder_first_order

"""
    korder_first_order(jacobian, static, pred, both, fwrd; qz_criterium = 1 + 1e-6)

First-order decision rule computed as Dynare's k-order solver computes it (Dynare++
`FirstOrder::solve`, ported from Dynare 7.2's `mex/sources/libkorder/kord/first_order.cc`, the
C++ source of the `k_order_perturbation` MEX; Dynare Team, GPL-3). MATLAB Dynare uses it at
order 3 and with `k_order_solver`. Unlike `matlab/stochastic_solver/dyn_first_order_solver.m`,
which removes the static variables by a QR decomposition before the QZ, the static variables stay
in the pencil, of size `n + nboth`.

Inputs (plain arrays):
- `jacobian`: the dynamic Jacobian at the steady state, `n x (3n + nx)`, columns
  `[y_{t-1}, y_t, y_{t+1}, u_t]`, each block of `n` endogenous variables in declaration order;
- `static`, `pred`, `both`, `fwrd`: declaration indices of the static, purely predetermined,
  both predetermined and forward-looking, and purely forward-looking variables. Their
  concatenation `[static; pred; both; fwrd]` (the decision-rule order, `order_var` in Dynare) is
  a permutation of `1:n`;
- `qz_criterium`: an eigenvalue `alpha/beta` is stable when `|alpha|^2 < (beta qz_criterium)^2`
  (`FirstOrder::order_eigs`).

Algorithm, in the decision-rule order (`nys = npred + nboth` states):
- `D = [f0_pred f0_both 0 f+]`, `E = -[f- f0_static 0 f0_fwrd]`, plus one row per variable that
  is both predetermined and forward-looking linking its current and lead values;
- QZ of `(E, D)` (LAPACK `dgges`) with the stable eigenvalues ordered first; `nys` must be stable
  (Blanchard-Kahn), otherwise an error is thrown;
- `g*_y* = Z11 T11^-1 S11 Z11^-1` (general LU solves, as the MEX); the static and purely forward
  rows are `-Z22^-T Z12^T`;
- `gu` from `(f0 + f+ g**_y* in the state columns) gu = -fu`.

Returns a named tuple:
- `gy` (`n x nys`): rows in the decision-rule order `[static; pred; both; fwrd]`, columns the
  states `[pred; both]` at `t-1`;
- `gu` (`n x nx`): rows in the decision-rule order;
- `sdim`: the number of stable eigenvalues;
- `alphar`, `alphai`, `beta`: the generalized eigenvalues of the pencil in the order of the
  ordered QZ, as `dgges` returns them (the MEX keeps them only for its journal).
"""
function korder_first_order(jacobian::AbstractMatrix{<:Real}, static::AbstractVector{<:Integer},
                            pred::AbstractVector{<:Integer}, both::AbstractVector{<:Integer},
                            fwrd::AbstractVector{<:Integer}; qz_criterium::Real = 1 + 1e-6)
    nstat = length(static)
    npred = length(pred)
    nboth = length(both)
    nforw = length(fwrd)
    n = size(jacobian, 1)
    ov = vcat(static, pred, both, fwrd)
    sort(ov) == 1:n ||
        throw(ArgumentError("static, pred, both and fwrd must form a permutation of 1:$n"))
    nx = size(jacobian, 2) - 3n
    nx >= 0 || throw(DimensionMismatch("the Jacobian must have 3n + nx columns (n = $n)"))
    nys = npred + nboth
    nyss = nboth + nforw
    st = static
    pr = pred
    bo = both
    fw = fwrd
    J = Matrix{Float64}(jacobian)
    fyplus = J[:, 2n .+ vcat(bo, fw)]
    N = n + nboth
    D = zeros(N, N)
    E = zeros(N, N)
    D[1:n, 1:npred] .= J[:, n .+ pr]
    D[1:n, npred .+ (1:nboth)] .= J[:, n .+ bo]
    D[1:n, nys + nstat .+ (1:nyss)] .= fyplus
    E[1:n, 1:nys] .= J[:, vcat(pr, bo)]
    E[1:n, nys .+ (1:nstat)] .= J[:, n .+ st]
    E[1:n, nys + nstat + nboth .+ (1:nforw)] .= J[:, n .+ fw]
    for i in 1:nboth
        D[n + i, npred + i] = 1.0
        E[n + i, nys + nstat + i] = -1.0
    end
    E .*= -1.0
    schurws = FastLapackInterface.GeneralizedSchurWs(E)
    # FastLapackInterface's `id`: alphar^2 + alphai^2 < criterium beta^2
    FastLapackInterface.gges!(schurws, 'N', 'V', E, D; select = FastLapackInterface.id,
                              criterium = Float64(qz_criterium)^2)
    sdim = schurws.sdim[]
    sdim == nys || error("The model is not Blanchard-Kahn stable (k-order solver's first order: " *
                         "$sdim stable eigenvalues for $nys predetermined variables)")
    Z = schurws.vsr
    z11 = Z[1:nys, 1:nys]
    z12 = Z[1:nys, nys+1:N]
    z22 = Z[nys+1:N, nys+1:N]
    sfder = lu(transpose(z22)) \ Matrix(transpose(z12))
    sfder .*= -1.0
    # E and D hold S and T: preder = Z11 T11^-1 S11 Z11^-1
    preder = Matrix(transpose(lu(transpose(z11)) \ Matrix(transpose(E[1:nys, 1:nys]))))
    preder = z11 * (lu(D[1:nys, 1:nys]) \ preder)
    gy = zeros(n, nys)
    gy[nstat .+ (1:nys), :] .= preder
    gy[1:nstat, :] .= sfder[1:nstat, :]
    gy[nstat + nys .+ (1:nforw), :] .= sfder[nstat + nboth .+ (1:nforw), :]
    matA = J[:, n .+ ov]
    matA[:, nstat .+ (1:nys)] .+= fyplus * gy[nstat + npred .+ (1:nyss), :]
    gu = lu(matA) \ (-J[:, 3n .+ (1:nx)])
    return (gy = gy, gu = gu, sdim = sdim, alphar = copy(schurws.αr), alphai = copy(schurws.αi),
            beta = copy(schurws.β))
end
