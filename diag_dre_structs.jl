struct DiagLrDre
    #\dot X = Diagonal(eigs) * X + X * Diagonal(eigs) + c_tilde * c_tilde' - X * b_tilde' * b_tilde * X
    #           R^N                               R^{N \times r_c}                    R^{r_b \times N}
    eigs::Vector{Float64}
    b_tilde::Matrix{Float64}
    c_tilde::Matrix{Float64}
    t_end::Float64
    #opts::DiagLrDreOpts
end


struct DiagDiagLrDre
    #\dot X = Diagonal(eigs) * X + X * Diagonal(eigs) + c_tilde * c_tilde' - X * s_scale I * X
    #           R^N                               R^{N \times r_c}
    eigs::Vector{Float64}
    s_scale::Float64
    c_tilde::Matrix{Float64}
    t_end::Float64
end
