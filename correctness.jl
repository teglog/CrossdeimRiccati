using LLR
include("./diag_riccati_cur.jl")
include("./utils.jl")


function test_correctness(problem, X_init, num_steps :: Int, tol :: Float64 = 1e-6) :: Float64
    X_init_cdfp = X_init
    cd_sols, _ = diag_lrdre_ie_solve(problem, X_init_cdfp, num_steps, tol)

    X_init_dense = to_dense(X_init)
    dense_sol, _ = diag_dre_ie_solve(problem, X_init_dense, num_steps)
    println("_______")

    return norm(to_dense(cd_sols[end]) .- dense_sol[end])
end
