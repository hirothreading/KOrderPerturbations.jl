# Tests of the second- and third-order solutions (k_order_solution!), independent of the code that
# assembles the derivatives in the solver:
# 1. Burnside (1998), "Solving asset pricing models with Gaussian shocks", JEDC 22, p. 329-340: the
#    exact solution is known in closed form; its derivatives with respect to (x_{t-1}, u_t, σ) are
#    the derivatives that a perturbation solution must find.
# 2. A real business cycle model with 3 states and 2 correlated shocks: with g the third-order
#    Taylor polynomial of the computed solution, the derivatives up to order 3 of the expected
#    equilibrium conditions E_t f(y*_{t-1}, g(x), g**(g*(x), σε', σ), u) at x = 0 must be zero
#    (nested ForwardDiff; ε' with a symmetric discrete distribution of covariance Σ, so that the
#    expectation is exact up to the third moments).

using ForwardDiff
using KOrderPerturbations
using LinearAlgebra
using SparseArrays
using Test

# compact derivatives of f at w0 up to order 3, unfolded (column (i1 - 1)*nf + i2, ...)
function compact_derivatives(fc, w0, n)
    nf = length(w0)
    J(x) = ForwardDiff.jacobian(fc, x)
    H(x) = ForwardDiff.jacobian(z -> vec(J(z)), x)
    F1 = J(w0)
    F2 = reshape(H(w0), n, nf^2)
    F3 = reshape(ForwardDiff.jacobian(z -> vec(H(z)), w0), n, nf^3)
    return [F1, F2, F3]
end

@testset "Burnside (1998): exact solution" begin
    xbar, β, θ, ρ, s = 0.0179, 0.95, -1.5, -0.139, 0.0348
    ss = [β*exp(θ*xbar)/(1 - β*exp(θ*xbar)), xbar]
    # variables [y, x]; full arguments [y_{t-1}, x_{t-1}, y_t, x_t, y_{t+1}, x_{t+1}, u]
    ffull(v) = [v[3] - β*exp(θ*v[6])*(1 + v[5]), v[4] - (1 - ρ)*xbar - ρ*v[2] - v[7]]
    compact = [2, 3, 4, 5, 6, 7]
    v0 = [ss; ss; ss; 0.0]
    fc(w) = (v = convert(Vector{eltype(w)}, v0); v[compact] = w; ffull(v))
    F = compact_derivatives(fc, v0[compact], 2)
    # y_t = Σ_i β^i exp(θ i xbar + θ b_i (ρ x̂_{t-1} + u_t) + θ² s² σ² V_i/2),
    # b_i = ρ(1 - ρ^i)/(1 - ρ), V_i = Σ_{m ≤ i} ((1 - ρ^m)/(1 - ρ))²; x_t = xbar + ρ x̂_{t-1} + u_t
    function exact(order)
        I = 5000
        V = cumsum([((1 - ρ^m)/(1 - ρ))^2 for m in 1:I])
        G = zeros(2, 3^order)
        for t in Iterators.product(fill(1:3, order)...)
            a, b, c = (count(==(j), t) for j in 1:3)
            val = 0.0
            for i in 1:I
                bi = ρ*(1 - ρ^i)/(1 - ρ)
                m = c == 0 ? 1.0 : c == 2 ? θ^2*s^2*V[i] : 0.0
                val += (β*exp(θ*xbar))^i*(θ*bi*ρ)^a*(θ*bi)^b*m
            end
            col = foldl((acc, j) -> acc*3 + (j - 1), t; init = 0) + 1
            G[1, col] = val
            if order == 1
                G[2, col] = t == (1,) ? ρ : t == (2,) ? 1.0 : 0.0
            end
        end
        return G
    end
    Gx = [exact(k) for k in 1:3]
    moments = [zeros(1), [s^2]]
    # workspace built for order 2 and for order 3: same second-order solution
    ws2 = KOrderWs(2, 2, 1, 2, 1, [1, 2], [2], [1, 2], 1:1, 2)
    G2 = [copy(Gx[1]), zeros(2, 9)]
    k_order_solution!(G2, F[1:2], moments, 2, ws2)
    ws = KOrderWs(2, 2, 1, 2, 1, [1, 2], [2], [1, 2], 1:1, 3)
    G = [copy(Gx[1]), zeros(2, 9), zeros(2, 27)]
    k_order_solution!(G, F, moments, 2, ws)
    @test G[2] == G2[2]
    @test maximum(abs, G[2] - Gx[2]) < 1e-12
    k_order_solution!(G, F, moments, 3, ws)
    @test maximum(abs, G[3] - Gx[3]) < 1e-12
    @test maximum(abs, Gx[3]) > 1e-2
    # a second call gives the same result (the workspace is reusable)
    G3 = copy(G[3])
    G[3] .= 1.0
    k_order_solution!(G, F, moments, 3, ws)
    @test G[3] == G3
    @test_throws ArgumentError k_order_solution!(G, F, moments, 3, ws2)
end

@testset "RBC with 3 states, 2 shocks: third-order conditions" begin
    α, β, δ, γ, ρa, ρb = 0.36, 0.99, 0.025, 2.0, 0.9, 0.8
    Σ = [0.01^2 0.3*0.01*0.02; 0.3*0.01*0.02 0.02^2]
    # variables [c, k, a, b, y] (y static); f(y_{t-1}, y_t, y_{t+1}, u)
    fmodel(ym, y0, yp, u) = [y0[1]^(-γ) - β*exp(y0[4])*yp[1]^(-γ)*(α*exp(yp[3])*y0[2]^(α - 1) + 1 - δ),
                             y0[1] + y0[2] - exp(y0[3])*ym[2]^α - (1 - δ)*ym[2],
                             y0[3] - ρa*ym[3] - u[1],
                             y0[4] - ρb*ym[4] - u[2],
                             y0[5] - exp(y0[3])*ym[2]^α]
    kss = ((1/β - 1 + δ)/α)^(1/(α - 1))
    ys = [kss^α - δ*kss, kss, 0.0, 0.0, kss^α]
    n, nu = 5, 2
    state_index, cur_index, fwrd_index = [2, 3, 4], collect(1:5), [1, 3]
    ns, ncur, nfwrd = length(state_index), length(cur_index), length(fwrd_index)
    function fc(w)
        T = eltype(w)
        ym = convert(Vector{T}, ys); ym[state_index] = w[1:ns]
        y0 = convert(Vector{T}, ys); y0[cur_index] = w[ns .+ (1:ncur)]
        yp = convert(Vector{T}, ys); yp[fwrd_index] = w[ns + ncur .+ (1:nfwrd)]
        return fmodel(ym, y0, yp, w[ns + ncur + nfwrd .+ (1:nu)])
    end
    w0 = [ys[state_index]; ys[cur_index]; ys[fwrd_index]; zeros(nu)]
    @test maximum(abs, fc(w0)) < 1e-12
    F = compact_derivatives(fc, w0, n)
    # first order: time iteration on g_y
    fm = F[1][:, 1:ns]
    f0 = F[1][:, ns .+ (1:ncur)]
    fp = F[1][:, ns + ncur .+ (1:nfwrd)]
    fu = F[1][:, ns + ncur + nfwrd .+ (1:nu)]
    function amat(gy)
        A = zeros(n, n)
        A[:, cur_index] .= f0
        A[:, state_index] .+= fp*gy[fwrd_index, :]
        return A
    end
    gy = zeros(n, ns)
    for _ in 1:10000
        gnew = -(amat(gy) \ fm)
        d = maximum(abs, gnew - gy)
        gy = gnew
        d < 1e-15 && break
    end
    gu = -(amat(gy) \ fu)
    N = ns + nu + 1
    G = [[gy gu zeros(n)], zeros(n, N^2), zeros(n, N^3)]
    ws = KOrderWs(n, nfwrd, ns, ncur, nu, fwrd_index, state_index, cur_index, 1:ns, 3)
    moments = [zeros(1), vec(Σ)]
    k_order_solution!(G, F, moments, 2, ws)
    k_order_solution!(G, F, moments, 3, ws)
    # the same with the third derivatives of the model in a sparse matrix
    Gs = [G[1], G[2], zeros(n, N^3)]
    k_order_solution!(Gs, Any[F[1], F[2], sparse(F[3])], moments, 3, ws)
    # (different summation order: equal up to rounding, relative to the size of g[3], max 15 here)
    @test maximum(abs, Gs[3] - G[3]) < 1e-13*maximum(abs, G[3])
    # G[3] is symmetric
    G3 = reshape(G[3], n, N, N, N)
    @test maximum(abs, G3 - permutedims(G3, (1, 3, 2, 4))) < 1e-12
    @test maximum(abs, G3 - permutedims(G3, (1, 4, 3, 2))) < 1e-12
    L = cholesky(Σ).L
    # symmetric distribution: ±sqrt(nu) L[:, k], each with probability 1/(2nu)
    pts = [sg*sqrt(nu)*L[:, k] for k in 1:nu for sg in (1.0, -1.0)]
    wts = fill(1/length(pts), length(pts))
    function residual(x, G, pts, wts)
        g(x) = ys + G[1]*x + G[2]*kron(x, x)/2 + G[3]*kron(x, kron(x, x))/6
        y0 = g(x)
        st = y0[state_index] - ys[state_index]
        r = zero(y0)
        for (p, wt) in zip(pts, wts)
            yp = g([st; x[N]*p; x[N]])
            r += wt*fc([ys[state_index] + x[1:ns]; y0[cur_index]; yp[fwrd_index]; x[ns .+ (1:nu)]])
        end
        return r
    end
    function residual_derivatives(G, p = pts, w = wts)
        R(x) = residual(x, G, p, w)
        R1(x) = ForwardDiff.jacobian(R, x)
        R2(x) = ForwardDiff.jacobian(z -> vec(R1(z)), x)
        R3(x) = ForwardDiff.jacobian(z -> vec(R2(z)), x)
        x0 = zeros(N)
        return maximum(abs, R1(x0)), maximum(abs, R2(x0)), maximum(abs, R3(x0))
    end
    r1, r2, r3 = residual_derivatives(G)
    @test r1 < 1e-12
    @test r2 < 1e-12
    @test r3 < 1e-11
    # the check has power: without g[3], the third-order conditions fail
    @test residual_derivatives([G[1], G[2], zero(G[3])])[3] > 1e-2
    # σ-terms: g_yσσ and g_uσσ nonzero, g_yyσ, g_yuσ, g_uuσ, g_σσσ zero (Gaussian-like shocks)
    c3(a, b, c) = ((a - 1)*N + b - 1)*N + c
    @test maximum(abs, G[3][:, [c3(s, N, N) for s in 1:ns]]) > 1e-3
    @test maximum(abs, G[3][:, [c3(ns + j, N, N) for j in 1:nu]]) > 1e-3
    @test iszero(G[3][:, [c3(a, b, N) for a in 1:ns + nu for b in 1:ns + nu]])
    @test iszero(G[3][:, c3(N, N, N)])
    # skewed shocks: ε = L η, η_1 and η_2 independent with two values, mean 0, variance 1, third
    # moment (1 - 2q)/sqrt(q(1 - q)); E ε = 0, E εε' = Σ, E ε⊗ε⊗ε = M3
    qs = (0.2, 0.35)
    ptsk = Vector{Vector{Float64}}()
    wtsk = Float64[]
    for i1 in 1:2, i2 in 1:2
        η = [i == 1 ? sqrt((1 - q)/q) : -sqrt(q/(1 - q)) for (q, i) in zip(qs, (i1, i2))]
        push!(ptsk, L*η)
        push!(wtsk, prod(i == 1 ? q : 1 - q for (q, i) in zip(qs, (i1, i2))))
    end
    @test sum(wtsk) ≈ 1
    @test maximum(abs, sum(w*p for (p, w) in zip(ptsk, wtsk))) < 1e-15
    @test maximum(abs, sum(w*p*p' for (p, w) in zip(ptsk, wtsk)) - Σ) < 1e-15
    M3 = zeros(nu^3)
    for (p, w) in zip(ptsk, wtsk), i in 1:nu, j in 1:nu, k in 1:nu
        M3[((i - 1)*nu + j - 1)*nu + k] += w*p[i]*p[j]*p[k]
    end
    Gm = [G[1], G[2], zeros(n, N^3)]
    k_order_solution!(Gm, F, [zeros(1), vec(Σ), M3], 3, ws)
    rk1, rk2, rk3 = residual_derivatives(Gm, ptsk, wtsk)
    @test max(rk1, rk2) < 1e-12
    @test rk3 < 1e-11
    # the third moments matter: the solution for symmetric shocks fails the conditions
    @test residual_derivatives(G, ptsk, wtsk)[3] > 1e-8
    # and they enter g_σσσ only
    @test abs(Gm[3][1, c3(N, N, N)]) > 0
    Gm[3][:, c3(N, N, N)] .= 0.0
    @test Gm[3] ≈ G[3] atol = 1e-14
end

@testset "generalized Sylvester equations with complex eigenvalues (orders 1 to 3)" begin
    # a X + b X (c ⊗ ... ⊗ c) = d, c with a complex pair of eigenvalues (as g*_y can have)
    n, m = 4, 3
    a = [sin(3i + 7j) for i in 1:n, j in 1:n] + 3I
    b = [cos(2i + 5j) for i in 1:n, j in 1:n]/2
    r, θ = 0.8, 0.7
    P = [1.0 0.2 0.1; 0.3 1.0 -0.2; 0.1 0.4 1.0]
    c = P*[r*cos(θ) -r*sin(θ) 0.0; r*sin(θ) r*cos(θ) 0.0; 0.0 0.0 0.5]/P
    @test count(λ -> abs(imag(λ)) > 0.1, eigvals(c)) == 2
    for order in 1:3
        d = [sin(i*j/7 + order) for i in 1:n, j in 1:m^order]
        x = copy(d)
        gsws = KOrderPerturbations.GeneralizedSylvesterWs(n, n, m, order)
        KOrderPerturbations.generalized_sylvester_solver!(a, b, c, x, order, gsws)
        kc = order == 1 ? c : order == 2 ? kron(c, c) : kron(c, kron(c, c))
        @test maximum(abs, a*x + b*x*kc - d) < 1e-12
    end
end
