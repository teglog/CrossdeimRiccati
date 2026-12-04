using LinearAlgebra
using LLR
include("num_linalg.jl")

function diag_dre_ie_adi_step(problem, x_init::LLRSVD{AbstractFloat}, step::AbstractFloat, tol::AbstractFloat) :: Matrix{AbstractFloat}
    approx = x_init
    increment_residual = Inf
    while increment_residual > tol
            
            
    end
end

function penzl_shifts(n_shifts::Unsigned, A::Matrix{<: Complex}, arnoldi_n_plus::Unsigned, arnoldi_n_minus::Unsigned) :: Vector{Complex}
    b0 = randn(size(A)[1]);
    b0 = b0/norm(b0);
    _, _, H_plus = arnoldi(A, b0, arnoldi_n_plus);
    ritz_plus = Vector(eigvals(H_plus));
    #        @info typeof( ritz_plus), size(ritz_plus)
    _, _, H_minus = arnoldi(A, b0, arnoldi_n_minus, true);
    #        @info typeof(1 ./eigvals(H_minus)), size(ritz_plus)
    ritz = [ritz_plus; Vector(1 ./eigvals(H_minus))];
    #@info ritz
    lhp = map(z -> z.re < 0, ritz);
    if any(lhp)
        @warn "Some found Ritz-values have non-negative real part; they will be chosen as adi-shifts but this could lead to convergence issues";
        ritz = ritz[lhp];
    end
    s_vals = zeros(length(ritz));
    shifts :: Vector{Complex} = Vector();
    while length(shifts) < n_shifts
        s_vals = _ritz_s_eval(ritz, shifts);
        @info findmax(s_vals);
        next_shift = ritz[findmin(s_vals)[2]];
        push!(shifts, next_shift);
        if next_shift.im > 1e-12
            push!(shifts, conj(next_shift));
        end
    end
    return shifts
end

function _ritz_s_eval(ritz_vals::Vector{<:Complex}, curr_shifts :: Vector{<:Complex}) :: Vector{Float64}
    vals = zeros(length(ritz_vals))
    for (i, new_param) in enumerate(ritz_vals)
        vi_max = -Inf
        for z in ritz_vals
            v = abs(z - new_param)/abs(z+new_param)
            for p in curr_shifts
                v = v*abs(z - p)/abs(z+p)
            end
            vi_max = max(vi_max, v)
        end
       vals[i] = vi_max
    end
    return vals
    #return maximum(map(z -> abs(z-test_param)/abs(z+test_param)
    #   * prod(v-> abs(z - v)/abs(z + v),
    #       curr_params;
    #       init=1.0 
    #   ),
    #ritz_vals))
end

#function diag_adi(tol::AbstractFloat, problem::DiagAdi)
#                  :: (Matrix{AbstractFloat)}, Unsigned)
#    while True
#end
