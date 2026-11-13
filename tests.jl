using LLR
include("./diag_riccati_cur.jl")

function test_g_eval(size::Int64)
    problem = DiagLrDre([-k for k in range(1,size)], randn(1, size), randn(size, 1), 1.0)

    U_init = randn(size,1)
    U_init = U_init/sqrt((U_init' * U_init))
    S_init = [1]
    X_init = LLRSVD(U_init, S_init, U_init)

    step = 2.0^(-3)

    @info g(X_init, problem, X_init, step, 2,3)

    X_next = [g(X_init, problem, X_init, step, i,j) for j in range(size) for i in range(size)]

end

test_g_eval(10)
