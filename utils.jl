using LLR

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

