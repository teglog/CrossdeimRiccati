using .LLR
include("./diag_riccati_cur.jl")
include("./utils.jl")

struct DreParams 
    n :: Unsigned

    r_b :: Unsigned
    r_c :: Unsigned

    r_0 :: Unsigned
    X_0_svs :: Vector{Float64}
    
    eigs :: Vector{Float64}

    t_end :: Float64
end


function generate_problem(opts::DreParams) :: Tuple{DiagLrDre, LLRSVD}
        n = opts.n

        b_tilde = randn(opts.r_b, n)
        c_tilde = randn(n, opts.r_c)

        problem = DiagLrDre(eigs, b_tilde, c_tilde, opts.t_end)

        U_init, _, _ = svd(randn(n, opts.r_0))

        X_init = LLRSVD(U_init, opts.X_0_svs, U_init)
        return (problem, X_init)
end


function test_correctness(problem, X_init, num_steps :: Int, tol :: Float64 = 1e-6) :: Float64
    X_init_cdfp = X_init #copy(X_init)
    cd_sols, _ = diag_lrdre_ie_solve(problem, X_init_cdfp, num_steps, tol)

    X_init_dense = to_dense(X_init)
    dense_sol, _ = diag_dre_ie_solve(problem, X_init_dense, num_steps)
    println("_______")

    return norm(to_dense(cd_sols[end]) .- dense_sol[end])
end
