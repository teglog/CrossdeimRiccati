using LLR
using LinearAlgebra
using MatrixEquations

struct DiagLrDre
    #\dot X = Diagonal(eigs) * X + X * Diagonal(eigs) + c_tilde * c_tilde' - X * b_tilde' * b_tilde * X
    #           R^N                               R^{N \times r_c}                    R^{r_b \times N}
    eigs::Vector{Float64}
    b_tilde::Matrix{Float64}
    c_tilde::Matrix{Float64}
    t_end::Float64
    #opts::DiagLrDreOpts
end

function g(x::LLRSVD, problem::DiagLrDre, xprev::LLRSVD, step::Float64, i::Int64, j::Int64) :: Float64

    scale = 1/(1 - step * (problem.eigs[i] + problem.eigs[j]))
    #@info  typeof(x0.U[i,:])
    #@info  size(x0.U[i,:])
    #@info  typeof(Diagonal(x0.S))
    #@info  size(Diagonal(x0.S))
    #@info  typeof(x0.V[j,:])
    #@info  size(x0.V[j,:])
    #@info (x0.U[i,:]' * Diagonal(x0.S) * x0.V[j,:])

    return scale * (xprev.U[i,:]' * Diagonal(xprev.S) * xprev.V[j,:]
        + step * ( dot(problem.c_tilde[i,:], problem.c_tilde[j,:])
            - x.U[i,:]' * Diagonal(x.S) * x.V' * problem.b_tilde' * problem.b_tilde
            * x.U * Diagonal(x.S) * x.V[j,:])
        )
end

function diag_lrdre_ie_solve(problem::DiagLrDre, x0::LLRSVD,
                            num_steps::Int64, tol = 1e-6::Float64
                             ) :: Vector{LLRSVD{Float64}}
    dt = problem.t_end / num_steps
    res = Vector{LLRSVD{Float64}}(undef, num_steps+1)
    res[1] = x0
    x_curr = x0

    for k in 2:(num_steps +1)
        x_curr = diag_lrdre_ie_step(problem, x_curr, dt, tol)
        res[k] = x_curr
    end
    return res
end

function diag_lrdre_ie_step(problem::DiagLrDre,
                       x0::LLRSVD{Float64},
                       step::Float64,
                       tol::Float64) :: LLRSVD{Float64}
    rho = Inf
    iter = 0
    x_curr = x0
    while rho > tol
        iter += 1
        g_eval = (i,j) -> g(x_curr, problem, x0, step, i,j)
        x_next, _ = crossDEIM(g_eval, x_curr)
        rho = compute_residual([x_next, scale(x_curr,-1.0)])
        x_curr = x_next
        if iter > 2048
            break
        end
        ##@info rho
        ##@info x1.U - x1.V
        #x1_dense = toDense(x1)

        #@info Diagonal(problem.eigs) * x1_dense + x1_dense * Diagonal(problem.eigs) 
        #@info problem.c_tilde * problem.c_tilde'
        #@info - x1_dense * problem.b_tilde' * problem.b_tilde * x1_dense

        #@info (Diagonal(problem.eigs) * x1_dense + x1_dense * Diagonal(problem.eigs) 
        #       + problem.c_tilde * problem.c_tilde'
        #       - x1_dense * problem.b_tilde' * problem.b_tilde * x1_dense
        #      )
        #Symmetry of the approximation is lost after 1 iteration.
        # Need to implement a unitary variant of crossDEIM :(
        #@info x1.U * Diagonal(x1.S) * x1.V' - x1.V * Diagonal(x1.S) * x1.U'
    end
    return x_curr
end

function diag_dre_ie_step(problem::DiagLrDre,
                       x0::Matrix{Float64},
                       step::Float64) :: Matrix{Float64}
    A_direct =  step * Diagonal(problem.eigs) - I / 2
    S_direct = step * problem.b_tilde' * problem.b_tilde
    Q_direct = x0 + step * problem.c_tilde * problem.c_tilde'

    (X, EVALS, F, Z, scalinfo) = arec(A_direct, zeros(size(A_direct)), S_direct, 1.0, Q_direct, zeros(size(A_direct)))
    return X
end

function diag_dre_ie_solve(problem::DiagLrDre, x0::Matrix{Float64},
                             num_steps::Int64) :: Vector{Matrix{Float64}}
    dt = problem.t_end / num_steps
    res = Vector{Matrix{Float64}}(undef, num_steps+1)
    res[1] = x0
    x_curr = x0

    for k in 2:(num_steps +1)
        x_curr = diag_dre_ie_step(problem, x_curr, dt)
        res[k] = x_curr
    end
    return res
end

function to_dense(x::LLRSVD) :: Matrix{Float64}
    return x.U * Diagonal(x.S) * x.V'
end

function dense_residual(A::Matrix{Float64}, Q::Matrix{Float64}, S::Matrix{Float64}, X_app::Matrix{Float64}) :: Matrix{Float64}
    return A' *  X_app + X_app * A + Q - X_app * S * X_app
end

function diag_lrdre_ie_itertive_step(problem::DiagLrDre,
                       x0::LLRSVD{Float64},
                       step::Float64,
                       tol::Float64) :: Matrix{Float64}
    A_direct = 1/2 * I - step * Diagonal(problem.eigs)
    S_direct = step * problem.b_tilde' * problem.b_tilde
    Q_direct = toDense(x0) - step * problem.c_tilde' * problem.c_tilde

    #Find some ARE solver (start with direct and find lr formulation if needed)
end

#Yuck :)
function scale(X::LLRSVD{Float64}, l::Float64) :: LLRSVD{Float64}
    return LLRSVD(X.U, l * X.S, X.V)
end
