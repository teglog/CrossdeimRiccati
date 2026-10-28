using LLR

struct DiagLrDre
    eigs::Vector{Float64}
    b_tilde::Matrix{Float64}
    c_tilde::Matrix{Float64}
    t_end::Float64
    #opts::DiagLrDreOpts
end

function DiagLrDreIeStep(problem::DiagLrDre,
                       x0::LLRSVD{Float64},
                       step::Float64,
                       tol::Float64) :: LLRSVD{Float64}

    function g(i::Int64, j::Int64, x::LLRSVD) :: Float64

        scale = 1/(1 - step * problem.eigs[i] * problem.eigs[j])

        quadratic_const = diagm(x.S) * (x.V' * problem.b_tilde')

        #@info x.U[i,:]' * diagm(x.S) * x.V[j,:]

        #@info problem.c_tilde[i,:]' * problem.c_tilde[j,:]
        @info quadratic_const.size
        @info typeof(quadratic_const' * x.V[j,:])
        @info typeof(quadratic_const' * x.U[i,:])
        @info (quadratic_const' * x.U[i,:])' * (quadratic_const' * x.V[j,:])
        #@info typeof(quadratic_const' * x.U[:,i])
        #@info typeof(quadratic_const * x.V[j,:])
        #@info (quadratic_const * x.V[j,:])' * (quadratic_const' * x.U[:,i])
        #@info (x.U[i,:] * quadratic_const) * ((x.V[j,:] * quadratic_const)')

        return scale * (x.U[i,:]' * diagm(x.S) * x.V[j,:]
            + step * 
                ( problem.c_tilde[i,:]' * problem.c_tilde[j,:]
                + (quadratic_const' * x.U[i,:])' * (quadratic_const' * x.V[j,:])
                )
            )
    end

    rho = Inf
    while rho > tol
        g_eval = (i,j) -> g(i,j, x0)
        x1, _ = crossDEIM(g_eval, x0)
        rho = compute_residual([x1, x0])
        x0 = x1
        @info display(rho)
    end
    return x0
end

