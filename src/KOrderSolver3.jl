#=
Third-order perturbation solution.

The algorithm is Kamenik's (Dynare++, "Solving SDGE models: a new algorithm for the Sylvester
equation", and the Dynare++ k-order tutorial), as used by MATLAB Dynare's k_order_perturbation MEX
(Dynare 7.2, mex/sources/libkorder/kord/korder.hh: recover_y, recover_yu, recover_ys, recover_yus,
recover_s), written here with the conventions of the second-order code of this package.

Notation
- y* : state variables at t-1 (`state_index`, ns of them), u : shocks at t (nu), σ : perturbation
  parameter, x = [y*; u; σ] (N = ns + nu + 1 columns of g[k]).
- z = [y*; u; σ; ũ] (N2 = N + nu), with ũ = σ u' the shocks at t+1; z[1:N] = x.
- gg(z) = [g*(x); ũ; σ] are the arguments of g** (forward-looking variables at t+1).
- h(z) = [y*; g_cur(x); g**(gg(z)); u] are the arguments of the model f, in the order of the columns
  of the compact derivatives f[k] (states, current, forward, shocks).
- The equilibrium conditions are E_t f(h(z)) = 0 for all (y*, u, σ); a derivative with respect to σ
  of a function of ũ = σu' expands into derivatives with respect to ũ times u', and E u' = 0,
  E u'u' = Σ (moments[2]), E u'u'u' = moments[3] (optional, zero if absent).

The third derivatives of f∘h with g[3] set to zero (`D`) contain every term but the ones linear in
g[3]. The unknown blocks of g[3] are then recovered in Dynare++'s order:
  1. g_yyy           A X + B X (g*_y ⊗ g*_y ⊗ g*_y) = -D_yyy            (generalized Sylvester, order 3)
  2. g_yyu, g_yuu, g_uuu   A X = -D - f_+ g**_yyy ([g*_y g*_u] ⊗ ...)   (linear solve)
  3. g_yyσ           A X + B X (g*_y ⊗ g*_y) = -D_yyσ ; g_yuσ, g_uuσ as in 2.
                     (zero right-hand sides when E u' = 0: solved only if not zero)
  4. g_yσσ           A X + B X g*_y = -(D_yσσ + D_yũũ Σ + f_+ g**_yuu Σ g*_y)  (Sylvester, order 1)
     g_uσσ           A X = -(D_uσσ + D_uũũ Σ + f_+ (g**_yuu Σ + g**_yσσ) g*_u)
  5. g_σσσ           (A + B) X = -(D_σσσ + 3 D_σũũ Σ + D_ũũũ M3 + f_+ (3 g**_σuu Σ + g**_uuu M3))
with A = f_0 + f_+ g**_y* (all variables in columns, `make_a!`) and B = f_+ in the columns of the
forward-looking variables (`make_b!`).
=#

using KroneckerTools
using FastLapackInterface
using LinearAlgebra
using GeneralizedSylvesterSolver: GeneralizedSylvesterWs, generalized_sylvester_solver!
using SparseArrays

"""
    KOrder3Ws

Preallocated workspace of the third-order solution (field `ws3` of [`KOrderWs`](@ref), with empty
arrays when the workspace is built for an order below 3).
"""
struct KOrder3Ws
    gg1::Matrix{Float64}      # N × N2, derivatives of gg
    gg2::Matrix{Float64}      # N × N2^2
    h1::Matrix{Float64}       # nf × N2, derivatives of h
    h2::Matrix{Float64}       # nf × N2^2
    h3f::Matrix{Float64}      # nfwrd × N2^3, third derivatives of g**∘gg without g[3]
    r3f::Matrix{Float64}      # nfwrd × N2^3, g**_2 (gg1 ⊗ gg2)
    g1f::Matrix{Float64}      # nfwrd × N, g[1] of the forward-looking variables
    g2f::Matrix{Float64}      # nfwrd × N^2, g[2] of the forward-looking variables
    tf2::Matrix{Float64}      # nfwrd × N2^2
    d::Matrix{Float64}        # nvar × N2^3, third derivatives of f∘h without g[3]
    p::Matrix{Float64}        # nvar × N2^3, f_2 (h1 ⊗ h2)
    fp::Matrix{Float64}       # nvar × nfwrd, f_+
    gy::Matrix{Float64}       # ns × ns, g*_y
    gsu::Matrix{Float64}      # ns × (ns + nu), [g*_y g*_u]
    x1::Matrix{Float64}       # nvar × ns^3
    x2::Matrix{Float64}       # nvar × (ns + nu)^3
    e2::Matrix{Float64}       # nfwrd × (ns + nu)^3
    gf::Matrix{Float64}       # nfwrd × ns^3 (forward-looking rows of g_yyy)
    gf2::Matrix{Float64}      # nfwrd × ns^2 (forward-looking rows of g_yyσ)
    x3::Matrix{Float64}       # nvar × ns^2
    x4::Matrix{Float64}       # nvar × (ns + nu)^2
    e4::Matrix{Float64}       # nfwrd × (ns + nu)^2
    x5::Matrix{Float64}       # nvar × (ns + nu)
    w5::Matrix{Float64}       # nfwrd × (ns + nu)
    v5::Matrix{Float64}       # nfwrd × ns
    x5y::Matrix{Float64}      # nvar × ns
    x5u::Matrix{Float64}      # nvar × nu
    t5::Matrix{Float64}       # nfwrd × nu
    x6::Vector{Float64}       # nvar
    w6::Vector{Float64}       # nfwrd
    acopy::Matrix{Float64}    # nvar × nvar
    a1::Matrix{Float64}       # nvar × nvar
    work1::Vector{Float64}    # Kronecker products (grown on demand for a dense f[3])
    work2::Vector{Float64}
    dt::Matrix{Float64}       # N2^3 × nvar, f_3 (h1 ⊗ h1 ⊗ h1) transposed, for a sparse f[3]
    kv::Vector{Float64}       # N2^3
    luws::LUWs
    luws1::LUWs
    gs_ws1::GeneralizedSylvesterWs
    gs_ws2::GeneralizedSylvesterWs
    gs_ws3::GeneralizedSylvesterWs
end

function KOrder3Ws(nvar::Int, nfwrd::Int, nstate::Int, ncur::Int, nshock::Int, order::Int)
    if order < 3
        # placeholders: the third-order solution isn't used
        nvar = nfwrd = nstate = ncur = nshock = 0
    end
    ns, nu = nstate, nshock
    N = ns + nu + 1
    N2 = N + nu
    nf = ns + ncur + nfwrd + nu
    nsu = ns + nu
    # largest intermediate result of the a_mul_kron3! / a_mul_kron2! calls, but the product of a dense
    # f[3] (nvar*nf^2*N2, which can be very large: f3_mul_kron3! grows the work vectors when needed)
    nwork = max(nvar*nf*N2, nfwrd*N^2*N2, nfwrd*N*N2^2, nfwrd*ns^2*nsu, nfwrd*ns*nsu^2, nfwrd*ns*nsu, 1)
    KOrder3Ws(zeros(N, N2), zeros(N, N2^2), zeros(nf, N2), zeros(nf, N2^2), zeros(nfwrd, N2^3), zeros(nfwrd, N2^3),
              zeros(nfwrd, N), zeros(nfwrd, N^2), zeros(nfwrd, N2^2),
              zeros(nvar, N2^3), zeros(nvar, N2^3), zeros(nvar, nfwrd),
              zeros(ns, ns), zeros(ns, nsu),
              zeros(nvar, ns^3), zeros(nvar, nsu^3), zeros(nfwrd, nsu^3), zeros(nfwrd, ns^3), zeros(nfwrd, ns^2),
              zeros(nvar, ns^2), zeros(nvar, nsu^2), zeros(nfwrd, nsu^2),
              zeros(nvar, nsu), zeros(nfwrd, nsu), zeros(nfwrd, ns),
              zeros(nvar, ns), zeros(nvar, nu), zeros(nfwrd, nu),
              zeros(nvar), zeros(nfwrd),
              zeros(nvar, nvar), zeros(nvar, nvar),
              zeros(nwork), zeros(nwork), zeros(N2^3, nvar), zeros(N2^3),
              LUWs(max(nvar, 1)), LUWs(max(nvar, 1)),
              GeneralizedSylvesterWs(nvar, nvar, ns, 1),
              GeneralizedSylvesterWs(nvar, nvar, ns, 2),
              GeneralizedSylvesterWs(nvar, nvar, ns, 3))
end

# unfolded column of a derivative of order 2 and 3 with respect to M variables
@inline col2(a, b, M) = (a - 1)*M + b
@inline col3(a, b, c, M) = ((a - 1)*M + b - 1)*M + c

# the contiguous block k of length len of vector v, as an m × n matrix
@inline vblock(v::Vector{Float64}, k::Int, m::Int, n::Int) = reshape(view(v, (k - 1)*m*n .+ (1:m*n)), m, n)

"""
    a_mul_kron2!(c, a, b1, b2, work)

c = a*(b1 ⊗ b2), for an a with r1*r2 columns, b1 r1 × c1, b2 r2 × c2 (any shapes); `a` and `c`
must be contiguous. Successive matrix products: no Kronecker product is formed.
"""
function a_mul_kron2!(c::AbstractMatrix{Float64}, a::AbstractMatrix{Float64},
                      b1::AbstractMatrix{Float64}, b2::AbstractMatrix{Float64}, work::Vector{Float64})
    m = size(a, 1)
    r1, c1 = size(b1)
    r2, c2 = size(b2)
    size(a, 2) == r1*r2 || throw(DimensionMismatch("a has $(size(a, 2)) columns, b1 ⊗ b2 $(r1*r2) rows"))
    size(c) == (m, c1*c2) || throw(DimensionMismatch("c is $(size(c)), expected ($m, $(c1*c2))"))
    # a's columns (i1, i2), i1 the slowest: a as (m*r2) × r1
    w = vblock(work, 1, m*r2, c1)
    mul!(w, reshape(a, m*r2, r1), b1)
    for j1 in 1:c1
        mul!(view(c, :, (j1 - 1)*c2 .+ (1:c2)), vblock(work, j1, m, r2), b2)
    end
    return c
end

"""
    a_mul_kron3!(c, a, b1, b2, b3, work1, work2)

c = a*(b1 ⊗ b2 ⊗ b3), for any shapes; `a` and `c` must be contiguous.
"""
function a_mul_kron3!(c::AbstractMatrix{Float64}, a::AbstractMatrix{Float64},
                      b1::AbstractMatrix{Float64}, b2::AbstractMatrix{Float64}, b3::AbstractMatrix{Float64},
                      work1::Vector{Float64}, work2::Vector{Float64})
    m = size(a, 1)
    r1, c1 = size(b1)
    r2, c2 = size(b2)
    r3, c3 = size(b3)
    size(a, 2) == r1*r2*r3 || throw(DimensionMismatch("a has $(size(a, 2)) columns, b1 ⊗ b2 ⊗ b3 $(r1*r2*r3) rows"))
    size(c) == (m, c1*c2*c3) || throw(DimensionMismatch("c is $(size(c)), expected ($m, $(c1*c2*c3))"))
    # step 1: [m, i3, i2, j1]
    mul!(vblock(work1, 1, m*r3*r2, c1), reshape(a, m*r3*r2, r1), b1)
    # step 2: [m, i3, j2, j1]
    for j1 in 1:c1
        mul!(vblock(work2, j1, m*r3, c2), vblock(work1, j1, m*r3, r2), b2)
    end
    # step 3: [m, j3, j2, j1]
    for q in 1:c1*c2
        mul!(view(c, :, (q - 1)*c3 .+ (1:c3)), vblock(work2, q, m, r3), b3)
    end
    return c
end

# x[:, col(a, b, c)] .+= y[:, col(a, b, c)] + y[:, col(b, a, c)] + y[:, col(c, a, b)] for every (a, b, c):
# with y = f_2 (h1 ⊗ h2) (f_2 symmetric), the terms of Faà di Bruno's formula at order 3 that contain h2
function add_permuted_23!(x::AbstractMatrix{Float64}, y::AbstractMatrix{Float64}, M::Int)
    m = size(x, 1)
    @inbounds for a in 1:M, b in 1:M, c in 1:M
        k = col3(a, b, c, M)
        k1 = col3(a, b, c, M)
        k2 = col3(b, a, c, M)
        k3 = col3(c, a, b, M)
        @simd for i in 1:m
            x[i, k] += y[i, k1] + y[i, k2] + y[i, k3]
        end
    end
    return x
end

"""
    f3_mul_kron3!(d, f3, h1, w)

d = f3 (h1 ⊗ h1 ⊗ h1), f3 the third derivatives of the model (nvar × nf^3, unfolded, column
((i1 - 1) nf + i2 - 1) nf + i3), dense or sparse. Dense: successive matrix products (the work vectors
grow to nvar*nf^2*N2 if needed). Sparse (`SparseMatrixCSC`): for each nonzero column, the Kronecker
product of the three rows of h1, added to the rows of its nonzeros; memory and time proportional to
the number of nonzeros times N2^3 instead of nvar*nf^3.
"""
function f3_mul_kron3!(d::AbstractMatrix{Float64}, f3::AbstractMatrix{Float64}, h1::Matrix{Float64}, w)
    nvar = size(d, 1)
    nf, N2 = size(h1)
    need = max(nvar*nf^2*N2, nvar*nf*N2^2)
    length(w.work1) < need && resize!(w.work1, need)
    length(w.work2) < need && resize!(w.work2, need)
    return a_mul_kron3!(d, f3, h1, h1, h1, w.work1, w.work2)
end

function f3_mul_kron3!(d::AbstractMatrix{Float64}, f3::SparseMatrixCSC{Float64}, h1::Matrix{Float64}, w)
    nf, N2 = size(h1)
    M = N2^3
    dt = w.dt
    kv = w.kv
    size(dt) == (M, size(d, 1)) || throw(DimensionMismatch("workspace dt is $(size(dt)), expected ($M, $(size(d, 1)))"))
    size(f3) == (size(d, 1), nf^3) || throw(DimensionMismatch("f[3] is $(size(f3)), expected ($(size(d, 1)), $(nf^3))"))
    fill!(dt, 0.0)
    nzrow = [any(!iszero, view(h1, i, :)) for i in 1:nf]
    rows = rowvals(f3)
    vals = nonzeros(f3)
    @inbounds for j in 1:size(f3, 2)
        r = nzrange(f3, j)
        isempty(r) && continue
        jj = j - 1
        i3 = jj % nf + 1
        jj ÷= nf
        i2 = jj % nf + 1
        i1 = jj ÷ nf + 1
        (nzrow[i1] && nzrow[i2] && nzrow[i3]) || continue
        k = 0
        for a in 1:N2
            x1 = h1[i1, a]
            for b in 1:N2
                x12 = x1*h1[i2, b]
                for c in 1:N2
                    k += 1
                    kv[k] = x12*h1[i3, c]
                end
            end
        end
        for q in r
            eq = rows[q]
            v = vals[q]
            @simd for k in 1:M
                dt[k, eq] += v*kv[k]
            end
        end
    end
    transpose!(d, dt)
    return d
end

"""
    make_d3!(ws, g, f)

Third derivatives of f(h(z)) with respect to z = [y*; u; σ; ũ], all terms but the ones that contain
g[3] (`ws.ws3.d`).
"""
function make_d3!(ws, g, f)
    w = ws.ws3
    # concrete types (some fields of KOrderWs are abstractly typed)
    ns::Int = ws.nstate
    nu::Int = ws.nshock
    nvar::Int = ws.nvar
    ncur::Int = ws.ncur
    nfwrd::Int = ws.nfwrd
    N = ns + nu + 1
    N2 = N + nu
    gg1, gg2, h1, h2 = w.gg1, w.gg2, w.h1, w.h2
    state_index::Vector{Int} = ws.state_index
    cur_index::Vector{Int} = ws.cur_index
    fwrd_index::Vector{Int} = ws.fwrd_index
    # gg(z) = [g*(x); ũ; σ]
    fill!(gg1, 0.0)
    fill!(gg2, 0.0)
    @inbounds for j in 1:N, i in 1:ns
        gg1[i, j] = g[1][state_index[i], j]
    end
    @inbounds for i in 1:nu
        gg1[ns + i, N + i] = 1.0
    end
    gg1[N, N] = 1.0
    @inbounds for a in 1:N, b in 1:N, i in 1:ns
        gg2[i, col2(a, b, N2)] = g[2][state_index[i], col2(a, b, N)]
    end
    # derivatives of g**
    @inbounds for j in 1:N, i in 1:nfwrd
        w.g1f[i, j] = g[1][fwrd_index[i], j]
    end
    @inbounds for j in 1:N^2, i in 1:nfwrd
        w.g2f[i, j] = g[2][fwrd_index[i], j]
    end
    # h(z) = [y*; g_cur(x); g**(gg(z)); u]
    fill!(h1, 0.0)
    fill!(h2, 0.0)
    rcur = ns
    rfwrd = ns + ncur
    rshock = ns + ncur + nfwrd
    @inbounds for i in 1:ns
        h1[i, i] = 1.0
    end
    @inbounds for j in 1:N, i in 1:ncur
        h1[rcur + i, j] = g[1][cur_index[i], j]
    end
    mul!(view(h1, rfwrd .+ (1:nfwrd), :), w.g1f, gg1)
    @inbounds for i in 1:nu
        h1[rshock + i, ns + i] = 1.0
    end
    @inbounds for a in 1:N, b in 1:N, i in 1:ncur
        h2[rcur + i, col2(a, b, N2)] = g[2][cur_index[i], col2(a, b, N)]
    end
    # g**_1 gg2 + g**_2 (gg1 ⊗ gg1)
    a_mul_kron2!(w.tf2, w.g2f, gg1, gg1, w.work1)
    mul!(w.tf2, w.g1f, gg2, 1.0, 1.0)
    @inbounds for j in 1:N2^2, i in 1:nfwrd
        h2[rfwrd + i, j] = w.tf2[i, j]
    end
    # third derivatives of g**(gg(z)) without g[3]: g**_2 (gg1 ⊗ gg2) and its permutations
    a_mul_kron2!(w.r3f, w.g2f, gg1, gg2, w.work1)
    fill!(w.h3f, 0.0)
    add_permuted_23!(w.h3f, w.r3f, N2)
    # D = f_1 h3 + f_2 (h1 ⊗ h2 + permutations) + f_3 (h1 ⊗ h1 ⊗ h1)
    d = w.d
    @inbounds for j in 1:nfwrd, i in 1:nvar
        w.fp[i, j] = f[1][i, rfwrd + j]
    end
    f3_mul_kron3!(d, f[3], h1, w)
    mul!(d, w.fp, w.h3f, 1.0, 1.0)
    a_mul_kron2!(w.p, f[2], h1, h2, w.work1)
    add_permuted_23!(d, w.p, N2)
    return d
end

# g3[:, col(t)] = x[:, k] for every permutation t of (a, b, σ) (σ = N; b may be σ)
@inline function store_with_sigma!(g3, x, k, a, b, N)
    nvar = size(g3, 1)
    @inbounds for (c1, c2, c3) in ((a, b, N), (a, N, b), (N, a, b), (b, a, N), (b, N, a), (N, b, a))
        kg = col3(c1, c2, c3, N)
        @simd for i in 1:nvar
            g3[i, kg] = x[i, k]
        end
    end
end

"""
    k_order_solution_3!(g, f, moments, ws)

Computes `g[3]`, the third derivatives of the decision rule with respect to `[y*; u; σ]` (unfolded,
`nvar × N^3`), given `g[1]`, `g[2]` (with its σσ column), the derivatives `f[1:3]` of the model
(compact columns, unfolded) and the moments of the shocks: `moments[2] = vec(Σ)`, and optionally
`moments[3]`, the unfolded third moments (`nshock^3`; absent or empty for symmetric shocks).
Shocks are assumed to have zero mean. See the comment at the top of this file for the equations.
"""
function k_order_solution_3!(g, f, moments, ws)
    w = ws.ws3
    # concrete types (some fields of KOrderWs are abstractly typed)
    ns::Int = ws.nstate
    nu::Int = ws.nshock
    nvar::Int = ws.nvar
    nfwrd::Int = ws.nfwrd
    N = ns + nu + 1
    N2 = N + nu
    nsu = ns + nu
    state_index::Vector{Int} = ws.state_index
    fwrd_index::Vector{Int} = ws.fwrd_index
    size(w.d) == (nvar, N2^3) ||
        throw(ArgumentError("k_order_solution!: order = 3 needs a KOrderWs built with order >= 3"))
    g3 = g[3]
    size(g3) == (nvar, N^3) || throw(DimensionMismatch("g[3] is $(size(g3)), expected ($nvar, $(N^3))"))
    fill!(g3, 0.0)
    Σ = moments[2]
    length(Σ) == nu^2 || throw(DimensionMismatch("moments[2] has $(length(Σ)) elements, expected $(nu^2)"))
    M3 = (length(moments) >= 3 && !isempty(moments[3])) ? moments[3] : nothing
    M3 === nothing || length(M3) == nu^3 ||
        throw(DimensionMismatch("moments[3] has $(length(M3)) elements, expected $(nu^3)"))
    a, b = ws.a, ws.b
    fill!(a, 0.0)
    # make_a! and make_b! take a Vector{Matrix{Float64}} and read f[1] only (f[3] may be sparse)
    f1 = Matrix{Float64}[f[1]]
    make_a!(a, f1, g, ws.ncur, ws.cur_index, nvar, ns, nfwrd, fwrd_index, state_index)
    fill!(b, 0.0)
    make_b!(b, f1, ws)
    copyto!(w.acopy, a)
    lua = LU(factorize!(w.luws, w.acopy)...)
    gy, gsu = w.gy, w.gsu
    @inbounds for j in 1:nsu, i in 1:ns
        gsu[i, j] = g[1][state_index[i], j]
    end
    @inbounds for j in 1:ns, i in 1:ns
        gy[i, j] = gsu[i, j]
    end
    d = make_d3!(ws, g, f)
    fp = w.fp

    # 1. g_yyy: A X + B X (g*_y ⊗ g*_y ⊗ g*_y) = -D_yyy
    x1 = w.x1
    @inbounds for s1 in 1:ns, s2 in 1:ns, s3 in 1:ns
        kd = col3(s1, s2, s3, N2)
        kx = col3(s1, s2, s3, ns)
        @simd for i in 1:nvar
            x1[i, kx] = -d[i, kd]
        end
    end
    generalized_sylvester_solver!(a, b, gy, x1, 3, w.gs_ws3)
    @inbounds for s1 in 1:ns, s2 in 1:ns, s3 in 1:ns
        kg = col3(s1, s2, s3, N)
        kx = col3(s1, s2, s3, ns)
        @simd for i in 1:nvar
            g3[i, kg] = x1[i, kx]
        end
    end

    # 2. g_yyu, g_yuu, g_uuu: A X = -D - f_+ g**_yyy ([g*_y g*_u] ⊗ [g*_y g*_u] ⊗ [g*_y g*_u])
    @inbounds for j in 1:ns^3, i in 1:nfwrd
        w.gf[i, j] = x1[fwrd_index[i], j]
    end
    a_mul_kron3!(w.e2, w.gf, gsu, gsu, gsu, w.work1, w.work2)
    x2 = w.x2
    @inbounds for c1 in 1:nsu, c2 in 1:nsu, c3 in 1:nsu
        kd = col3(c1, c2, c3, N2)
        kx = col3(c1, c2, c3, nsu)
        @simd for i in 1:nvar
            x2[i, kx] = -d[i, kd]
        end
    end
    mul!(x2, fp, w.e2, -1.0, 1.0)
    ldiv!(lua, x2)
    @inbounds for c1 in 1:nsu, c2 in 1:nsu, c3 in 1:nsu
        max(c1, c2, c3) > ns || continue
        kg = col3(c1, c2, c3, N)
        kx = col3(c1, c2, c3, nsu)
        @simd for i in 1:nvar
            g3[i, kg] = x2[i, kx]
        end
    end

    # 3. g_yyσ: A X + B X (g*_y ⊗ g*_y) = -D_yyσ, then g_yuσ, g_uuσ: A X = -D - f_+ g**_yyσ ([g*_y g*_u] ⊗ [g*_y g*_u])
    #    (the right-hand sides are zero for shocks with mean zero)
    x3 = w.x3
    @inbounds for s1 in 1:ns, s2 in 1:ns
        kd = col3(s1, s2, N, N2)
        kx = col2(s1, s2, ns)
        @simd for i in 1:nvar
            x3[i, kx] = -d[i, kd]
        end
    end
    if !iszero(x3)
        generalized_sylvester_solver!(a, b, gy, x3, 2, w.gs_ws2)
        for s1 in 1:ns, s2 in 1:ns
            store_with_sigma!(g3, x3, col2(s1, s2, ns), s1, s2, N)
        end
    end
    @inbounds for j in 1:ns^2, i in 1:nfwrd
        w.gf2[i, j] = x3[fwrd_index[i], j]
    end
    x4 = w.x4
    @inbounds for c1 in 1:nsu, c2 in 1:nsu
        kd = col3(c1, c2, N, N2)
        kx = col2(c1, c2, nsu)
        @simd for i in 1:nvar
            x4[i, kx] = -d[i, kd]
        end
    end
    if !iszero(w.gf2)
        a_mul_kron2!(w.e4, w.gf2, gsu, gsu, w.work1)
        mul!(x4, fp, w.e4, -1.0, 1.0)
    end
    if !iszero(x4)
        ldiv!(lua, x4)
        for c1 in 1:nsu, c2 in 1:nsu
            max(c1, c2) > ns || continue
            store_with_sigma!(g3, x4, col2(c1, c2, nsu), c1, c2, N)
        end
    end

    # 4. g_yσσ: A X + B X g*_y = -(D_yσσ + D_yũũ Σ + f_+ g**_yuu Σ g*_y)
    #    g_uσσ: A X = -(D_uσσ + D_uũũ Σ + f_+ (g**_yuu Σ + g**_yσσ) g*_u)
    x5, v5, w5 = w.x5, w.v5, w.w5
    fill!(v5, 0.0)
    @inbounds for k in 1:ns, j in 1:nu, i in 1:nu
        s = Σ[(j - 1)*nu + i]
        iszero(s) && continue
        kg = col3(k, ns + i, ns + j, N)
        @simd for r in 1:nfwrd
            v5[r, k] += s*g3[fwrd_index[r], kg]
        end
    end
    mul!(w5, v5, gsu)
    @inbounds for c in 1:nsu
        kd = col3(c, N, N, N2)
        @simd for r in 1:nvar
            x5[r, c] = d[r, kd]
        end
        for j in 1:nu, i in 1:nu
            s = Σ[(j - 1)*nu + i]
            iszero(s) && continue
            kd = col3(c, N + i, N + j, N2)
            @simd for r in 1:nvar
                x5[r, c] += s*d[r, kd]
            end
        end
    end
    mul!(x5, fp, w5, -1.0, -1.0)
    x5y = w.x5y
    copyto!(x5y, view(x5, :, 1:ns))
    generalized_sylvester_solver!(a, b, gy, x5y, 1, w.gs_ws1)
    for s in 1:ns
        store_with_sigma!(g3, x5y, s, s, N, N)
    end
    # g**_yσσ g*_u
    @inbounds for k in 1:ns, r in 1:nfwrd
        v5[r, k] = x5y[fwrd_index[r], k]
    end
    mul!(w.t5, v5, view(gsu, :, ns .+ (1:nu)))
    x5u = w.x5u
    copyto!(x5u, view(x5, :, ns .+ (1:nu)))
    mul!(x5u, fp, w.t5, -1.0, 1.0)
    ldiv!(lua, x5u)
    for j in 1:nu
        store_with_sigma!(g3, x5u, j, ns + j, N, N)
    end

    # 5. g_σσσ: (A + B) X = -(D_σσσ + 3 D_σũũ Σ + D_ũũũ M3 + f_+ (3 g**_σuu Σ + g**_uuu M3))
    #    (zero for symmetric shocks)
    x6, w6 = w.x6, w.w6
    kd = col3(N, N, N, N2)
    @inbounds for r in 1:nvar
        x6[r] = d[r, kd]
    end
    fill!(w6, 0.0)
    @inbounds for j in 1:nu, i in 1:nu
        s = Σ[(j - 1)*nu + i]
        iszero(s) && continue
        kd = col3(N, N + i, N + j, N2)
        kg = col3(N, ns + i, ns + j, N)
        for r in 1:nvar
            x6[r] += 3*s*d[r, kd]
        end
        for r in 1:nfwrd
            w6[r] += 3*s*g3[fwrd_index[r], kg]
        end
    end
    if M3 !== nothing
        @inbounds for k in 1:nu, j in 1:nu, i in 1:nu
            s = M3[col3(i, j, k, nu)]
            iszero(s) && continue
            kd = col3(N + i, N + j, N + k, N2)
            kg = col3(ns + i, ns + j, ns + k, N)
            for r in 1:nvar
                x6[r] += s*d[r, kd]
            end
            for r in 1:nfwrd
                w6[r] += s*g3[fwrd_index[r], kg]
            end
        end
    end
    mul!(x6, fp, w6, -1.0, -1.0)
    if !iszero(x6)
        a1 = w.a1
        a1 .= a .+ b
        lua1 = LU(factorize!(w.luws1, a1)...)
        ldiv!(lua1, x6)
        kg = col3(N, N, N, N)
        @inbounds for r in 1:nvar
            g3[r, kg] = x6[r]
        end
    end
    return g
end
