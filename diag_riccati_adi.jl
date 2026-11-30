using LinearAlgebra
include("num_linalg.jl")

function diag_dre_ie_adi_step(problem::DiagLrDre,
            x_init::LLRSVD{AbstractFloat},
            step::AbstractFloat, tol::AbstractFloat) :: Matrix{AbstractFloat}
end

function penzl_shifts(n_shifts::Unsigned, A::Matrix{AbstractFloat}, arnoldi_n_plus::Unsigned, arnoldi_n_minus::Unsigned) :: Vector{Union{AbstractFloat, Complex}}
    b0 = randn(size(A)[0]);
    b0 = b0/norm(b0);
    _, _, H_plus = arnoldi(A, b0, arnoldi_n_plus);
    ritz_plus = eigs(H_plus);
    _, _, H_minus = arnoldi(A, b0, arnoldi_n_minus, true);
    ritz = [H_plus; 1./eigs(H_minus)];
    lhp = map(z -> z.re < 0, ritz);
    if any(lhp)
        @warn "Some found Ritz-values have non-negative real part; they will be chosen as adi-shifts but this could lead to convergence issues";
        ritz = ritz[lhp];
    end
    s_vals = zeros(len(ritz));
    adi_params = Set();
    while length(adi_params < n_shifts)
        s_vals = map(v -> _s_eval(v, 
    end

end

function _s_eval(ritz_vals::Vector{<:Complex}, test_param <: Complex, curr_params :: Set{<:Complex})
            return max(map(v -> abs(z-test_param)/abs(z+test_param)
                                * prod(v-> abs(z - v)/abs(z + v),
                                       curr_params;
                                       init=complex(1.0)),
                    ritz_vals))
end

function diag_adi(tol::AbstractFloat, problem::DiagAdi)
                  :: (Matrix{AbstractFloat)}, Unsigned)
    while True
end
