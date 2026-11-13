using LLR
include("./diag_riccati_cur.jl")

n = 6
r_b = 1
r_c = 1
eigs = [-(2.0)^(k) for k in range(0, n-1)]

b_tilde = randn(r_b,n)
c_tilde = randn(n, r_b)
t_end = 1

prob = DiagLrDre(eigs, b_tilde, c_tilde, t_end)

k = 4
num_steps = 2^k

U_init = randn(n,1)
U_init = U_init/sqrt((U_init' * U_init))

S_init = [1]

X_init = LLRSVD(U_init, S_init, U_init)
#@info norm(to_dense(X_step_cur) - X_step_dir)
#@info norm(X_step_dir - X_step_dir')
#@info norm(to_dense(X_step_cur) - to_dense(X_step_cur)')
#

Xs_cross = diag_lrdre_ie_solve(prob, X_init, num_steps)
Xs_dense = diag_dre_ie_solve(prob, to_dense(X_init), num_steps)
