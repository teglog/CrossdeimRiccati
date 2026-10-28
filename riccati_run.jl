using LLR
include("./diag_riccati_cur.jl")

n = 1000
r_b = 2
r_c = 2
eigs = [-2.0^(-k) for k in range(0, n-1)]

b_tilde = randn(r_b,n)
c_tilde = randn(n, r_b)
t_end = 1

prob = DiagLrDre(eigs, b_tilde, c_tilde, t_end)

U_init = randn(n,1)
U_init = U_init/(U_init' * U_init)

S_init = [1]

X_init = LLRSVD(U_init, S_init, U_init)

X_step = DiagLrDreIeStep(prob, X_init, 0.2, 1e-2)
