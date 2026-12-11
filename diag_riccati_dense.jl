include("./diag_riccati_cur.jl")

function diag_dre_ie_step(problem::DiagLrDre,
                       x0::Matrix{Float64},
                       step::Float64) :: Matrix{Float64}
    A_direct =  step * Diagonal(problem.eigs) - I / 2
    S_direct = step * problem.b_tilde' * problem.b_tilde
    Q_direct = x0 + step * problem.c_tilde * problem.c_tilde'

    (X, EVALS, F, Z, scalinfo) = arec(A_direct, zeros(size(A_direct)),
                                      S_direct, 1.0, Q_direct,
                                      zeros(size(A_direct)))
    @info X
    return X
end

function diag_dre_ie_solve(problem::DiagLrDre, x0::Matrix{Float64},
                             num_steps::Int64) :: Vector{Matrix{Float64}}
    dt = problem.t_end / num_steps
    res = Vector{Matrix{Float64}}(undef, num_steps+1)
    @info res
    res[1] = x0
    x_curr = x0

    for k in 2:(num_steps +1)
        x_curr = diag_dre_ie_step(problem, x_curr, dt)
        res[k] = x_curr
    end
    return res
end

