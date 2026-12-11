using LLR

# Generally helpful small computational functions

function test_symmetry(x::LLRSVD{Float64}) :: Float64
    return compute_residual([x, LLRSVD(x.V, -x.S, x.U)])
end

function test_symmetry(x::Matrix{Float64}) :: Float64
    return norm(x - x')
end

function scale(X::LLRSVD{Float64}, l::Float64) :: LLRSVD{Float64}
    return LLRSVD(X.U, l * X.S, X.V)
end

function to_dense(x::LLRSVD) :: Matrix{Float64}
    return x.U * Diagonal(x.S) * x.V'
end

function dense_residual(A::Matrix{Float64}, Q::Matrix{Float64}, S::Matrix{Float64}, X_app::Matrix{Float64}) :: Matrix{Float64}
    return A' *  X_app + X_app * A + Q - X_app * S * X_app
end


# Dre parametrisation and problem generation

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

struct DreDiagSParams
    n :: Unsigned
    s_scale :: Float64
    r_c :: Unsigned
    r_0 :: Unsigned
    X0_svs :: Vector{Float64}
    eigs :: Vector{Float64}
    t_end :: Real
end

function generate_diag_problem(opts::DreDiagSParams) :: Tuple{DiagLrDre, DiagDiagLrDre, LLRSVD}
        n = opts.n

        b_tilde = Diagonal(sqrt(opts.s_scale)*I, n)
        c_tilde = randn(n, opts.r_c)

        problem = DiagLrDre(opts.eigs, b_tilde, c_tilde, opts.t_end)
        problem_diags = DiagDiagLrDre(opts.eigs, opts.s_scale, c_tilde, opts.t_end)

        U_init = svd(randn(n,r_0)).U

        S_init = opts.X0_svs
        X_init = LLRSVD(U_init, S_init, U_init)
        return problem, problem_diags, X_init
end

#
