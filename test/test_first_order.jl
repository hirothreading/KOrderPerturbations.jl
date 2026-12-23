# Tests of korder_first_order (first order of Dynare's k-order solver, Dynare++ FirstOrder::solve) on
# the two models of test_order3.jl:
# 1. Burnside (1998): the exact first-order solution is known in closed form;
# 2. the RBC with 3 states, 2 shocks and a static variable (all four kinds of variables): the
#    solution is compared with the one found by time iteration on g_y, and must satisfy the model's
#    linearised equations to rounding.

using ForwardDiff
using KOrderPerturbations
using LinearAlgebra
using Test

# the linearised equations of the model at the solution, in declaration order:
# f- (y*_{t-1}) + f0 gy + f+ gy gy* = 0 and f0 gu + f+ gy gu* + fu = 0
function first_order_residuals(J, gyd, gud, states)
    n = size(J, 1)
    fm = J[:, 1:n]
    f0 = J[:, n .+ (1:n)]
    fp = J[:, 2n .+ (1:n)]
    fu = J[:, 3n + 1:end]
    Ry = fm[:, states] + f0*gyd + fp*gyd*gyd[states, :]
    Ru = f0*gud + fp*gyd*gud[states, :] + fu
    return maximum(abs, Ry), maximum(abs, Ru)
end

@testset "Burnside (1998): exact first order" begin
    xbar, β, θ, ρ = 0.0179, 0.95, -1.5, -0.139
    ss = [β*exp(θ*xbar)/(1 - β*exp(θ*xbar)), xbar]
    # variables [y, x]; full arguments [y_{t-1}, x_{t-1}, y_t, x_t, y_{t+1}, x_{t+1}, u]
    ffull(v) = [v[3] - β*exp(θ*v[6])*(1 + v[5]), v[4] - (1 - ρ)*xbar - ρ*v[2] - v[7]]
    J = ForwardDiff.jacobian(ffull, [ss; ss; ss; 0.0])
    # y: current and forward (purely forward); x: lagged, current, forward (both)
    sol = korder_first_order(J, Int[], Int[], [2], [1])
    @test sol.sdim == 1
    @test size(sol.gy) == (2, 1)
    @test size(sol.gu) == (2, 1)
    # decision-rule order [x, y]; exact: y_t = Σ_i β^i exp(θ i xbar) θ b_i (ρ x̂_{t-1} + u_t),
    # b_i = ρ(1 - ρ^i)/(1 - ρ); x̂_t = ρ x̂_{t-1} + u_t
    a = sum((β*exp(θ*xbar))^i*θ*ρ*(1 - ρ^i)/(1 - ρ) for i in 1:5000)
    @test maximum(abs, sol.gy - reshape([ρ, a*ρ], 2, 1)) < 1e-12
    @test maximum(abs, sol.gu - reshape([1.0, a], 2, 1)) < 1e-12
    # the eigenvalues (pencil of size n + nboth = 3): the stable one, ρ, first; the others unstable,
    # among them 1/(β exp(θ xbar))
    @test length(sol.alphar) == 3
    ev = complex.(sol.alphar, sol.alphai) ./ sol.beta
    @test abs(ev[1] - ρ) < 1e-12
    @test all(abs.(ev[2:3]) .> 1)
    @test minimum(abs.(ev[2:3] .- 1/(β*exp(θ*xbar)))) < 1e-10
    # in declaration order, the linearised equations hold
    ov = [2, 1]
    gyd = zeros(2, 1); gyd[ov, :] = sol.gy
    gud = zeros(2, 1); gud[ov, :] = sol.gu
    ry, ru = first_order_residuals(J, gyd, gud, [2])
    @test ry < 1e-13 && ru < 1e-13
end

@testset "RBC with 3 states, 2 shocks and a static variable" begin
    α, β, δ, γ, ρa, ρb = 0.36, 0.99, 0.025, 2.0, 0.9, 0.8
    # variables [c, k, a, b, y]: c forward, k and b predetermined, a both, y static
    fmodel(ym, y0, yp, u) = [y0[1]^(-γ) - β*exp(y0[4])*yp[1]^(-γ)*(α*exp(yp[3])*y0[2]^(α - 1) + 1 - δ),
                             y0[1] + y0[2] - exp(y0[3])*ym[2]^α - (1 - δ)*ym[2],
                             y0[3] - ρa*ym[3] - u[1],
                             y0[4] - ρb*ym[4] - u[2],
                             y0[5] - exp(y0[3])*ym[2]^α]
    kss = ((1/β - 1 + δ)/α)^(1/(α - 1))
    ys = [kss^α - δ*kss, kss, 0.0, 0.0, kss^α]
    n, nu = 5, 2
    ffull(v) = fmodel(v[1:n], v[n .+ (1:n)], v[2n .+ (1:n)], v[3n .+ (1:nu)])
    J = ForwardDiff.jacobian(ffull, [ys; ys; ys; zeros(nu)])
    @test maximum(abs, ffull([ys; ys; ys; zeros(nu)])) < 1e-12
    # reference: time iteration on g_y (states [k, a, b] in declaration order)
    state_index, fwrd_index = [2, 3, 4], [1, 3]
    fm = J[:, state_index]
    f0 = J[:, n .+ (1:n)]
    fp = J[:, 2n .+ fwrd_index]
    fu = J[:, 3n .+ (1:nu)]
    amat(gy) = (A = copy(f0); A[:, state_index] .+= fp*gy[fwrd_index, :]; A)
    gy = zeros(n, length(state_index))
    for _ in 1:10000
        gnew = -(amat(gy) \ fm)
        d = maximum(abs, gnew - gy)
        gy = gnew
        d < 1e-15 && break
    end
    gu = -(amat(gy) \ fu)
    static, pred, both, fwrd = [5], [2, 4], [3], [1]
    sol = korder_first_order(J, static, pred, both, fwrd)
    @test sol.sdim == 3
    @test length(sol.alphar) == n + length(both)
    ov = vcat(static, pred, both, fwrd)
    states = vcat(pred, both)
    gyd = zeros(n, length(states)); gyd[ov, :] = sol.gy
    gud = zeros(n, nu); gud[ov, :] = sol.gu
    # the same solution as time iteration (state columns [k, b, a] here)
    p = [findfirst(==(s), state_index) for s in states]
    @test maximum(abs, gyd - gy[:, p]) < 1e-12*max(1, maximum(abs, gy))
    @test maximum(abs, gud - gu) < 1e-12*max(1, maximum(abs, gu))
    # the linearised equations hold to rounding
    ry, ru = first_order_residuals(J, gyd, gud, states)
    @test ry < 1e-13*maximum(abs, J)
    @test ru < 1e-13*maximum(abs, J)
    # a qz_criterium below the stable root ρa = 0.9: 2 stable eigenvalues for 3 states
    @test_throws ErrorException korder_first_order(J, static, pred, both, fwrd; qz_criterium = 0.85)
    # the index vectors must cover the variables
    @test_throws ArgumentError korder_first_order(J, static, pred, both, [1, 2])
    @test_throws ArgumentError korder_first_order(J, Int[], pred, both, fwrd)
end
