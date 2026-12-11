using LLR
using LinearAlgebra
using SparseArrays
using MatrixEquations
include("./utils.jl")

struct DiagLrDre
    #\dot X = Diagonal(eigs) * X + X * Diagonal(eigs) + c_tilde * c_tilde' - X * b_tilde' * b_tilde * X
    #           R^N                               R^{N \times r_c}                    R^{r_b \times N}
    eigs::Vector{Float64}
    b_tilde::Matrix{Float64}
    c_tilde::Matrix{Float64}
    t_end::Float64
    #opts::DiagLrDreOpts
end


function g(x::LLRSVD, problem::DiagLrDre, xprev::LLRSVD,
           step::Float64, i::Int64, j::Int64) :: Float64
    @views begin
    scale = 1/(1 - step * (problem.eigs[i] + problem.eigs[j]))
    pij_prev = xprev.U[i,:]' * Diagonal(xprev.S) * xprev.V[j,:]
    qij = dot(problem.c_tilde[i,:], problem.c_tilde[j,:])
    pspij = (x.U[i,:]' * Diagonal(x.S) * x.V' * problem.b_tilde' * problem.b_tilde
        * x.U * Diagonal(x.S) * x.V[j,:])
    end


    return scale * (pij_prev + step * ( qij - pspij))
end

struct DiagDiagLrDre
    eigs::Vector{Float64}
    s_scale::Float64
    c_tilde::Matrix{Float64}
    t_end::Float64
end

function g(x::LLRSVD, problem::DiagDiagLrDre, xprev::LLRSVD,
           step::Float64, i::Int64, j::Int64) :: Float64

    scale = 1/(1 - step * (problem.eigs[i] + problem.eigs[j]))

    return scale * (xprev.U[i,:]' * Diagonal(xprev.S) * xprev.V[j,:]
        + step * ( dot(problem.c_tilde[i,:], problem.c_tilde[j,:])
            - problem.s_scale * x.U[i,:]' * Diagonal(x.S.^2) * x.V[j,:])
        )
end

struct LrDreInfo 
    cd_iters::Vector{Integer}
    ranks::Vector{Integer}
end

function diag_lrdre_ie_solve(problem, x0::LLRSVD{Float64},
                            num_steps::Int64, tol = 1e-6::Float64
                             ) :: Tuple{Vector{LLRSVD{Float64}}, LrDreInfo}
    dt = problem.t_end / num_steps
    res = Vector{LLRSVD{Float64}}(undef, num_steps+1)
    res[1] = x0
    x_curr = x0

    cd_iters = Vector{Integer}(undef, num_steps)
    ranks = Vector{Integer}(undef, num_steps)


    for k in 2:(num_steps +1)
        x_curr, itr = diag_lrdre_ie_step(problem, x_curr, dt, tol)
        cd_iters[k-1] = itr
        ranks[k-1] = length(x_curr.S)
        res[k] = x_curr
    end
    return res, LrDreInfo(cd_iters, ranks)
end

function diag_lrdre_ie_step(problem,
                       x0::LLRSVD{<: Float64},
                       step::Float64,
                        tol::Float64) :: Tuple{LLRSVD{Float64}, Integer}
    rho = Inf
    iter = 0
    x_curr = x0
    crossDeim_iters = 0
    while rho > tol
        iter += 1
        g_eval = (i,j) -> g(x_curr, problem, x0, step, i,j)
        x_next, (itr, _, _) = crossDEIM(g_eval, x_curr)
        crossDeim_iters+= itr
        rho = compute_residual([x_next, scale(x_curr,-1.0)])
        x_curr = x_next
        if iter > 2048
            break
        end
    end
    return x_curr, crossDeim_iters
end


# %%% 

# function (v :: DiagLrDre) ()

