using LLR
include("./diag_riccati_cur.jl")
include("./utils.jl")

struct CurTimeOpts 
    n :: Unsigned
    eigmin :: Float64
    eigmax :: Float64
    r_b :: Unsigned
    r_c :: Unsigned


    t_end :: Float64
    num_steps :: Unsigned
end

function generate_problem(opts::CurTimeOpts) :: Tuple{DiagLrDre, LLRSVD}
        n = opts.n

        eigs = collect(LinRange(opts.eigmin, opts.eigmax, n))
        b_tilde = randn(opts.r_b,opts.n)
        c_tilde = randn(n, opts.r_c)

        problem = DiagLrDre(eigs, b_tilde, c_tilde, opts.t_end)

        U_init = randn(n,1)
        U_init = U_init/sqrt((U_init' * U_init))

        S_init = [1.0]
        X_init = LLRSVD(U_init, S_init, U_init)
        return (problem, X_init)
end

struct CurDiagTimeOpts
    n :: Unsigned
    eigmin :: Float64
    eigmax :: Float64
    s_scale :: Float64
    r_c :: Unsigned


    t_end :: Real
    num_steps :: Unsigned
end


function generate_diag_problem(opts::CurDiagTimeOpts) :: Tuple{DiagLrDre, DiagDiagLrDre, LLRSVD}
        n = opts.n

        eigs = LinRange(opts.eigmin, opts.eigmax, n)#collect(range(opts.eigmin, opts.eigmax, n))
        b_tilde = Diagonal(sqrt(opts.s_scale)*I, n)
        c_tilde = randn(n, opts.r_c)

        problem = DiagLrDre(eigs, b_tilde, c_tilde, opts.t_end)
        problem_diags = DiagDiagLrDre(eigs, opts.s_scale, c_tilde, opts.t_end)

        U_init = randn(n,1)
        U_init = U_init/sqrt((U_init' * U_init))

        S_init = [1.0]
        X_init = LLRSVD(U_init, S_init, U_init)
        return problem, problem_diags, X_init
end

function cur_time(n, count)
    eigmin = -40.0;
    eigmax = -1.0;
    r_b = 1;
    r_c = 1;


    T = 1
    k = 4;
    num_steps = 2^k;
    
    opts = CurTimeOpts(n, eigmin, eigmax, r_b, r_c, T, num_steps)

    times = zeros(count)
    for i in 1:count
        prob, X_init = generate_problem(opts)

        t0 = time()
        Xs_cross = diag_lrdre_ie_solve(prob, X_init, num_steps)
        times[i] = time() - t0
    end
    return times
end

function cur_diag_time(n, count)
    eigmin = -40.0;
    eigmax = -1.0;
    s_scale = 1.0;
    r_c = 1;


    T = 1
    k = 3;
    num_steps = 2^k;
    opts = CurDiagTimeOpts(n, eigmin, eigmax, s_scale, r_c, T, num_steps)

    times = zeros(count,2)
    infos = Matrix{LrDreInfo}(undef, count, 2)
    for i in 1:count
        if i % 10 == 0 
            println("$i / $count runs completed")
        end
        prob, prob_diag, X_init = generate_diag_problem(opts)

        t0 = time()
        Xs_cross, info_full = diag_lrdre_ie_solve(prob, X_init, num_steps)
        times[i, 1] = time() - t0
        infos[i, 1] = info_full


        t0 = time()
        Xs_diag_cross, info_diag = diag_lrdre_ie_solve(prob_diag, X_init, num_steps)
        times[i, 2] = time() - t0
        infos[i, 2] = info_diag
    end
    return times, infos
end
    
