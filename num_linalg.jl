using LinearAlgebra

function arnoldi(A :: Matrix{<:Complex}, q1 :: Vector{<:AbstractFloat},
                 max_cols :: Unsigned, inverse_iter = false,
                 ) :: Tuple{Unsigned, Matrix{Complex}, Matrix{Complex}}

    n = size(A)[1];
    H = zeros(max_cols, max_cols);
    Q = zeros(n, max_cols);

    rk = q1;
    hp = 1;
    k = 0;
    while hp > 1e-12 && k < max_cols
        Q[:,k+1] = rk/hp.
        k+=1;
        if inverse_iter
            rk = A\Q[:,k];
        else
            rk = A * Q[:,k];
        end
        for i = 1:k
            H[i,k] = (Q[:,i])' * rk;
            rk = rk - H[i,k] * Q[:,i];
        end
        hp = norm(rk);
        if k != max_cols
            H[k+1, k] = hp;
        end
    end
    Q = Q[:,1:k];
    H = H[1:k, 1:k];
    return (k, Q, H);
end
