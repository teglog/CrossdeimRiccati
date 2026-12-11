using LLR
include("./diag_riccati_cur.jl")
include("./utils.jl")

n = 40
r_b = 3
r_c = 3
eigs = [-((k+4)^2) for k in range(0, n-1)]

b_tilde = randn(r_b,n)
c_tilde = randn(n, r_c)
t_end = 10

prob = DiagLrDre(eigs, b_tilde, c_tilde, t_end)

k = 5
num_steps = 2^k

U_init = randn(n,1)
U_init = U_init/sqrt((U_init' * U_init))

S_init = [1]
X_init = LLRSVD(U_init, S_init, U_init)

@time Xs_cross, _ = diag_lrdre_ie_solve(prob, X_init, num_steps)
@time Xs_dense  = diag_dre_ie_solve(prob, to_dense(X_init), num_steps)



