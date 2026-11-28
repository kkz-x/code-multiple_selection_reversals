#!/usr/bin/env julia

"""Neutral-occupation estimator of the exact first-order fixation contrast.

For DB on a regular graph, h0(X)=#C/N is the neutral fixation harmonic
function.  The derivative of its one-step drift, conditional on a uniformly
chosen death site v, is

    g_v = (sum_{i~v,C} pi_i - mean_{i~v}(pi_i) * #C_neighbours)/(N*k).

The sum of g_v along a neutral trajectory, averaged over trajectories,
equals the first derivative of cooperator fixation probability.  For the
reciprocal D invasion, the derivative of D fixation is its negative, so the
first derivative of rho_C-rho_D is the SUM of the two accumulators.

The same neutral strategy trajectory evaluates both the evolving-label
payoffs and the stationary-label-sampler payoffs.  Their paired difference
estimates the first-order environmental correction.  Graphs, rather than
trials on a shared graph, are the bootstrap units.
"""

include(joinpath(@__DIR__, "supplement_precision_simulation.jl"))

using Dates
using Printf
using Random
using Statistics
using Base.Threads

const BASE_SEED = UInt64(20261112)

struct EdgeIndex
    incident::Vector{Vector{Int}}
end

function make_edge_index(graph::RegularGraph)
    incident = [Int[] for _ in graph.neighbors]
    for e in eachindex(graph.edge_u)
        push!(incident[graph.edge_u[e]], e)
        push!(incident[graph.edge_v[e]], e)
    end
    return EdgeIndex(incident)
end

@inline function edge_active(graph, strategies, states, e, n)
    s = strategies[graph.edge_u[e]] + strategies[graph.edge_v[e]]
    return s == 1 || (s == 2 && states[e] < n) || (s == 0 && states[e] > 1)
end

@inline function add_active!(active, pos, e)
    pos[e] != 0 && return
    push!(active, e)
    pos[e] = length(active)
end

@inline function remove_active!(active, pos, e)
    p = pos[e]
    p == 0 && return
    last_edge = pop!(active)
    if p <= length(active)
        active[p] = last_edge
        pos[last_edge] = p
    end
    pos[e] = 0
end

function refresh_incident!(active, pos, graph, index, strategies, states, vertex, n)
    for e in index.incident[vertex]
        if edge_active(graph, strategies, states, e, n)
            add_active!(active, pos, e)
        else
            remove_active!(active, pos, e)
        end
    end
end

function update_active_environment!(rng, active, pos, graph, strategies, states, rates)
    n = length(rates.up)
    j = 1
    while j <= length(active)
        e = active[j]
        s = strategies[graph.edge_u[e]] + strategies[graph.edge_v[e]]
        state = states[e]
        if s == 2
            states[e] = min(n, state + 1)
        elseif s == 0
            states[e] = max(1, state - 1)
        else
            u = rand(rng)
            if u < rates.up[state]
                states[e] = state + 1
            elseif u < rates.up[state] + rates.down[state]
                states[e] = state - 1
            end
        end
        if edge_active(graph, strategies, states, e, n)
            j += 1
        else
            remove_active!(active, pos, e)
        end
    end
end

@inline function payoff_pair(vertex, graph, index, states, strategies, T, S, Tbar, Sbar)
    strategy = strategies[vertex]
    full = 0.0
    averaged = 0.0
    for e in index.incident[vertex]
        other = graph.edge_u[e] == vertex ? graph.edge_v[e] : graph.edge_u[e]
        other_strategy = strategies[other]
        if strategy == 1 && other_strategy == 1
            full += 1.0
            averaged += 1.0
        elseif strategy == 1 && other_strategy == 0
            full += S[states[e]]
            averaged += Sbar
        elseif strategy == 0 && other_strategy == 1
            full += T[states[e]]
            averaged += Tbar
        end
    end
    return full, averaged
end

function local_drifts(dead, graph, index, states, strategies, T, S, Tbar, Sbar)
    candidates = graph.neighbors[dead]
    k = length(candidates)
    count_C = 0
    for v in candidates
        count_C += strategies[v]
    end
    (count_C == 0 || count_C == k) && return (0.0, 0.0)

    total_full = 0.0
    total_av = 0.0
    coop_full = 0.0
    coop_av = 0.0
    for v in candidates
        pf, pa = payoff_pair(v, graph, index, states, strategies, T, S, Tbar, Sbar)
        total_full += pf
        total_av += pa
        if strategies[v] == 1
            coop_full += pf
            coop_av += pa
        end
    end
    N = length(strategies)
    return ((coop_full - total_full * count_C / k) / (N*k),
            (coop_av - total_av * count_C / k) / (N*k))
end

function one_trial(rng, graph, index, rates, T, S, Tbar, Sbar, invasion, max_steps)
    N = length(graph.neighbors)
    n = length(T)
    mutant = rand(rng, 1:N)
    strategies = fill(invasion == :C ? 0 : 1, N)
    strategies[mutant] = invasion == :C ? 1 : 0
    count_C = invasion == :C ? 1 : N-1
    states = fill(invasion == :C ? 1 : n, length(graph.edge_u))
    active = Int[]
    pos = zeros(Int, length(states))
    refresh_incident!(active, pos, graph, index, strategies, states, mutant, n)
    sum_full = 0.0
    sum_av = 0.0

    for step in 1:max_steps
        dead = rand(rng, 1:N)
        gf, ga = local_drifts(dead, graph, index, states, strategies,
                              T, S, Tbar, Sbar)
        sum_full += gf
        sum_av += ga
        parent = rand(rng, graph.neighbors[dead])
        old = strategies[dead]
        new = strategies[parent]
        if new != old
            strategies[dead] = new
            count_C += new-old
            if count_C == 0 || count_C == N
                return sum_full, sum_av, step
            end
            refresh_incident!(active, pos, graph, index, strategies, states, dead, n)
        end
        update_active_environment!(rng, active, pos, graph, strategies, states, rates)
    end
    error("Neutral trial exceeded max_steps=$max_steps")
end

function paired_trial(seed, graph, index, rates, T, S, Tbar, Sbar, max_steps)
    N = length(graph.neighbors)
    n = length(T)
    strategy_rng = rng_from_seed(derive_seed(seed, UInt64(1)))
    env_rng_C = rng_from_seed(derive_seed(seed, UInt64(2)))
    env_rng_D = rng_from_seed(derive_seed(seed, UInt64(3)))
    mutant = rand(strategy_rng, 1:N)
    strategies_C = zeros(Int, N)
    strategies_C[mutant] = 1
    strategies_D = ones(Int, N)
    strategies_D[mutant] = 0
    states_C = ones(Int, length(graph.edge_u))
    states_D = fill(n, length(graph.edge_u))
    active_C = Int[]
    active_D = Int[]
    pos_C = zeros(Int, length(states_C))
    pos_D = zeros(Int, length(states_D))
    refresh_incident!(active_C, pos_C, graph, index, strategies_C,
                      states_C, mutant, n)
    refresh_incident!(active_D, pos_D, graph, index, strategies_D,
                      states_D, mutant, n)
    sum_full = 0.0
    sum_av = 0.0
    count_C = 1
    for step in 1:max_steps
        dead = rand(strategy_rng, 1:N)
        fC, aC = local_drifts(dead, graph, index, states_C, strategies_C,
                              T, S, Tbar, Sbar)
        fD, aD = local_drifts(dead, graph, index, states_D, strategies_D,
                              T, S, Tbar, Sbar)
        sum_full += fC+fD
        sum_av += aC+aD
        parent = rand(strategy_rng, graph.neighbors[dead])
        old = strategies_C[dead]
        new = strategies_C[parent]
        if new != old
            strategies_C[dead] = new
            strategies_D[dead] = 1-new
            count_C += new-old
            if count_C == 0 || count_C == N
                return sum_full, sum_av, step
            end
            refresh_incident!(active_C, pos_C, graph, index, strategies_C,
                              states_C, dead, n)
            refresh_incident!(active_D, pos_D, graph, index, strategies_D,
                              states_D, dead, n)
        end
        update_active_environment!(env_rng_C, active_C, pos_C, graph,
                                   strategies_C, states_C, rates)
        update_active_environment!(env_rng_D, active_D, pos_D, graph,
                                   strategies_D, states_D, rates)
    end
    error("Paired neutral trial exceeded max_steps=$max_steps")
end

function self_test()
    graph = generate_randomized_regular_graph(MersenneTwister(18), 40, 8;
                                              swaps_per_edge=2)
    index = make_edge_index(graph)
    rng = MersenneTwister(19)
    n = 4
    strategies = rand(rng, 0:1, 40)
    states = rand(rng, 1:n, length(graph.edge_u))
    rates = mixed_rates(0.7, ones(3), 2/3)
    weights = stationary_weights(0.7, ones(3))
    Tbar = dot(weights, TYPE_II_T)
    Sbar = dot(weights, TYPE_II_S)
    payoffs = zeros(40)
    compute_payoffs!(payoffs, graph, states, strategies, TYPE_II_T, TYPE_II_S)
    for v in 1:40
        pf, _ = payoff_pair(v, graph, index, states, strategies,
                            TYPE_II_T, TYPE_II_S, Tbar, Sbar)
        @assert isapprox(pf, payoffs[v]; atol=1e-12)
    end
    for dead in 1:40
        gf, _ = local_drifts(dead, graph, index, states, strategies,
                              TYPE_II_T, TYPE_II_S, Tbar, Sbar)
        candidates = graph.neighbors[dead]
        p = payoffs[candidates]
        a = p .- 1.0
        s = strategies[candidates]
        drift(delta) = sum(((1 .+ delta .* a) ./
                             sum(1 .+ delta .* a)) .* (s .- strategies[dead])) / 40
        h = 1e-5
        @assert isapprox(gf, (drift(h)-drift(-h))/(2h); atol=1e-10)
    end
    dense = copy(states)
    sparse = copy(states)
    active = Int[]
    pos = zeros(Int, length(states))
    for e in eachindex(states)
        edge_active(graph, strategies, sparse, e, n) && add_active!(active, pos, e)
    end
    for _ in 1:20
        vertex = rand(rng, 1:40)
        strategies[vertex] = 1-strategies[vertex]
        refresh_incident!(active, pos, graph, index, strategies, sparse, vertex, n)
        uniforms = rand(rng, length(states))
        for e in eachindex(dense)
            s = strategies[graph.edge_u[e]] + strategies[graph.edge_v[e]]
            state = dense[e]
            if s == 2
                dense[e] = min(n, state+1)
            elseif s == 0
                dense[e] = max(1, state-1)
            elseif uniforms[e] < rates.up[state]
                dense[e] = state+1
            elseif uniforms[e] < rates.up[state]+rates.down[state]
                dense[e] = state-1
            end
        end
        # Feed identical per-edge uniforms to the sparse update via a local loop.
        j = 1
        while j <= length(active)
            e = active[j]
            s = strategies[graph.edge_u[e]] + strategies[graph.edge_v[e]]
            state = sparse[e]
            if s == 2
                sparse[e] = min(n, state+1)
            elseif s == 0
                sparse[e] = max(1, state-1)
            elseif uniforms[e] < rates.up[state]
                sparse[e] = state+1
            elseif uniforms[e] < rates.up[state]+rates.down[state]
                sparse[e] = state-1
            end
            if edge_active(graph, strategies, sparse, e, n)
                j += 1
            else
                remove_active!(active, pos, e)
            end
        end
        @assert dense == sparse
    end
    println("self-test passed: local payoffs, exact drift derivative, sparse label updates")
end

function summarize_point(k, lambda, graphs, trial_count, full, av, steps,
                         output_dir, seed)
    difference = full .- av
    graph_count = length(full)
    assert_finite = all(isfinite, full) && all(isfinite, av)
    assert_finite || error("Nonfinite graph estimate")
    path = joinpath(output_dir, @sprintf("k%d_lambda_%s_graphs.csv", k,
                                          lambda_file_component(lambda)))
    open(path, "w") do io
        println(io, "k,lambda,graph_id,trials_per_direction,dprime_full,dprime_sampler,environment_correction,mean_steps")
        for g in eachindex(full)
            @printf(io, "%d,%.12g,%d,%d,%.12g,%.12g,%.12g,%.8g\n",
                    k, lambda, g, trial_count, full[g], av[g], difference[g], steps[g])
        end
    end
    boot_full = graph_bootstrap_interval(rng_from_seed(derive_seed(seed, UInt64(k),
        reinterpret(UInt64, lambda), UInt64(1))), full, 2000)
    boot_av = graph_bootstrap_interval(rng_from_seed(derive_seed(seed, UInt64(k),
        reinterpret(UInt64, lambda), UInt64(2))), av, 2000)
    boot_env = graph_bootstrap_interval(rng_from_seed(derive_seed(seed, UInt64(k),
        reinterpret(UInt64, lambda), UInt64(3))), difference, 2000)
    return (k=k, lambda=lambda, graphs=graph_count, trials_per_direction=trial_count,
            dprime_full=mean(full), full_se=std(full)/sqrt(graph_count),
            full_ci_low=boot_full[1], full_ci_high=boot_full[2],
            dprime_sampler=mean(av), sampler_ci_low=boot_av[1],
            sampler_ci_high=boot_av[2], environment_correction=mean(difference),
            env_ci_low=boot_env[1], env_ci_high=boot_env[2],
            mean_steps=mean(steps))
end

function run_point(graphs, indexes, k, lambda, trial_count, max_steps,
                   seed, output_dir, paired)
    T, S = k == 8 ? (TYPE_II_T, TYPE_II_S) : (THREE_ROOT_T, THREE_ROOT_S)
    weights = stationary_weights(lambda, ones(length(T)-1))
    Tbar = dot(weights, T)
    Sbar = dot(weights, S)
    rates = mixed_rates(lambda, ones(length(T)-1), 2/3)
    G = length(graphs)
    full = zeros(G)
    av = zeros(G)
    steps = zeros(G)
    @threads for g in 1:G
        fsum = 0.0
        asum = 0.0
        step_sum = 0
        for rep in 1:trial_count
            trial_seed = derive_seed(seed, UInt64(0x4e455554), UInt64(k),
                reinterpret(UInt64, lambda), UInt64(g), UInt64(rep))
            if paired
                f, a, nsteps = paired_trial(trial_seed, graphs[g], indexes[g],
                    rates, T, S, Tbar, Sbar, max_steps)
                fsum += f
                asum += a
                step_sum += 2nsteps
            else
                for (code, invasion) in ((1, :C), (2, :D))
                    trial_rng = rng_from_seed(derive_seed(trial_seed, UInt64(code)))
                    f, a, nsteps = one_trial(trial_rng, graphs[g], indexes[g],
                        rates, T, S, Tbar, Sbar, invasion, max_steps)
                    fsum += f
                    asum += a
                    step_sum += nsteps
                end
            end
        end
        full[g] = fsum / trial_count
        av[g] = asum / trial_count
        steps[g] = step_sum / (2trial_count)
    end
    return summarize_point(k, lambda, graphs, trial_count, full, av, steps,
                           output_dir, seed)
end

function exact_contrast(N, T, S, delta)
    ratio_product = 1.0
    partial = Float64[1.0]
    for i in 1:N-1
        pi_C = (i-1) + (N-i)*S
        pi_D = i*T
        fC = 1-delta+delta*pi_C
        fD = 1-delta+delta*pi_D
        p_up = (N-i)/N * i*fC/(i*fC+(N-i-1)*fD)
        p_down = i/N * (N-i)*fD/((i-1)*fC+(N-i)*fD)
        ratio_product *= p_down/p_up
        push!(partial, partial[end]+ratio_product)
    end
    rho_C_1 = 1/partial[end]
    rho_C_Nminus1 = partial[N-1]/partial[end]
    return rho_C_1+rho_C_Nminus1-1
end

function validate_complete_graph()
    N = 12
    edges = [(u,v) for u in 1:N-1 for v in u+1:N]
    graph = build_graph_from_edges(edges, N)
    index = make_edge_index(graph)
    T = fill(1.4, 4)
    S = fill(-0.2, 4)
    rates = mixed_rates(0.7, ones(3), 2/3)
    count = 20_000
    values = zeros(count)
    for rep in 1:count
        seed = derive_seed(UInt64(2244), UInt64(rep))
        full, av, _ = paired_trial(seed, graph, index, rates, T, S, T[1], S[1],
                                    100_000)
        @assert isapprox(full, av; atol=1e-10)
        values[rep] = full
    end
    h = 1e-5
    exact = (exact_contrast(N, T[1], S[1], h) -
             exact_contrast(N, T[1], S[1], -h))/(2h)
    estimate = mean(values)
    se = std(values)/sqrt(count)
    println("exact=$exact estimate=$estimate se=$se z=$(abs(estimate-exact)/se)")
    @assert abs(estimate-exact) < 4se
end

function neutral_main(args=ARGS)
    options, flags = parse_cli(args)
    if "self-test" in flags
        self_test()
        return
    end
    if "validate-complete-graph" in flags
        validate_complete_graph()
        return
    end
    N = get_int(options, "n", 500)
    graph_count = get_int(options, "graphs", 20)
    trial_count = get_int(options, "trials", 20)
    max_steps = get_int(options, "max-steps", 5_000_000)
    swaps = get_int(options, "swaps-per-edge", N == 500 ? 20 : 2)
    seed = parse(UInt64, get(options, "seed", string(BASE_SEED)))
    selected_k = get_int(options, "k", 0)
    paired = get_bool(options, "paired", true)
    selected_lambda = haskey(options, "lambda") ? parse(Float64, options["lambda"]) : NaN
    output_dir = abspath(get(options, "output", joinpath(@__DIR__, "runs", "pilot")))
    mkpath(output_dir)
    open(joinpath(output_dir, "run_config.txt"), "w") do io
        println(io, "created_utc=$(Dates.now(Dates.UTC))")
        println(io, "N=$N")
        println(io, "graphs=$graph_count")
        println(io, "trials_per_direction=$trial_count")
        println(io, "max_steps=$max_steps")
        println(io, "swaps_per_edge=$swaps")
        println(io, "seed=$seed")
        println(io, "paired=$paired")
        println(io, "omega=2/3")
        println(io, "environment_timing=post_replacement")
        println(io, "payoff_scale=cumulative")
        println(io, "fitness_map=linear_derivative_at_zero")
        println(io, "script_sha256=$(bytes2hex(sha256(read(@__FILE__))))")
        println(io, "simulator_sha256=$(bytes2hex(sha256(read(joinpath(@__DIR__, "supplement_precision_simulation.jl")))))")
    end
    all_results = NamedTuple[]
    for k in (8, 10)
        selected_k != 0 && selected_k != k && continue
        lambdas = k == 8 ? TYPE_II_DB_K8_LAMBDAS : THREE_ROOT_DB_K10_LAMBDAS
        isfinite(selected_lambda) && (lambdas = [selected_lambda])
        println("Generating $graph_count connected k=$k graphs with $swaps swaps per edge")
        graphs = [generate_randomized_regular_graph(
            rng_from_seed(derive_seed(seed, UInt64(0x47524150), UInt64(N),
                                      UInt64(k), UInt64(g))), N, k;
            swaps_per_edge=swaps) for g in 1:graph_count]
        indexes = make_edge_index.(graphs)
        for lambda in lambdas
            started = time()
            result = run_point(graphs, indexes, k, lambda, trial_count,
                               max_steps, seed, output_dir, paired)
            push!(all_results, result)
            @printf("k=%d lambda=%.9g Dprime(full)=%.6g [%.6g, %.6g] Dprime(sampler)=%.6g env=%.6g mean_steps=%.1f time=%.1fs\n",
                    k, lambda, result.dprime_full, result.full_ci_low,
                    result.full_ci_high, result.dprime_sampler,
                    result.environment_correction, result.mean_steps,
                    time()-started)
            flush(stdout)
        end
    end
    path = joinpath(output_dir, "neutral_derivative_summary.csv")
    header = propertynames(first(all_results))
    open(path, "w") do io
        println(io, join(string.(header), ','))
        for row in all_results
            println(io, join(string.(getproperty.(Ref(row), header)), ','))
        end
    end
    println("Saved $path")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    neutral_main()
end
