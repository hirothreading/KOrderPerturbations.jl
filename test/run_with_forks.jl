# Runs the tests of this package with the fork of QuasiTriangular that Dynare.jl pins in the
# [sources] table of its Project.toml.
#
# `Pkg.test()` installs the registered QuasiTriangular 0.2.1, with which GeneralizedSylvesterSolver
# fails at order 3 ("`ldiv!` not defined in `GeneralizedSylvesterSolver`"): three errors in
# test_order3.jl. A [sources] entry for QuasiTriangular in this package's Project.toml or in
# test/Project.toml doesn't help: `Pkg.test` (Julia 1.12) records the fork's address and still
# installs the registered code.
#
# Usage, from the package folder:  julia test/run_with_forks.jl
using Pkg
Pkg.activate(mktempdir())
Pkg.add(PackageSpec(url = "https://github.com/hirothreading/QuasiTriangular.jl",
                    rev = "51a57ad5174429341677768f227dde2508339bac"))
Pkg.develop(path = dirname(@__DIR__))
Pkg.add("ForwardDiff")
Pkg.status()
include(joinpath(@__DIR__, "runtests.jl"))
