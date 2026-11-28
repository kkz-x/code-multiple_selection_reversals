#!/usr/bin/env julia

"""
General finite-population simulator for the ordered environmental ladder.

The default scientific convention is the one stated in the current manuscript:

1. evaluate payoffs from the current strategies and environmental labels;
2. perform one strategy-replacement event;
3. update every environmental label from the *post-replacement* edge type.

The program uses only Julia standard libraries.  It supports death-birth (DB),
imitation (IM), pairwise comparison (PC), and evolutionary birth-death (BD)
strategy rules, an arbitrary number of environmental rungs, homogeneous or
fixed non-uniform adjacent resilience profiles, deterministic per-trial seeds,
trial-level CSV output, and graph-level uncertainty summaries.

This standalone file independently reruns the 19 predeclared uncertain
supplementary points at higher precision by default.
Graph realizations within each bias point run concurrently. Trial RNG seeds remain
deterministic; raw CSV row order can vary with thread scheduling.
"""

using Dates
using LinearAlgebra
using Printf
using Random
using SHA
using Statistics
using Test
using Base.Threads

@enum UpdateRule DB IM PC BD
@enum FitnessMap ExponentialFitness LinearFitness
@enum PayoffScale AveragePayoff CumulativePayoff
@enum EnvironmentTiming PostReplacement PreReplacement

struct RegularGraph
    edge_u::Vector{Int}
    edge_v::Vector{Int}
    neighbors::Vector{Vector{Int}}
end

struct MixedRates
    up::Vector{Float64}
    down::Vector{Float64}
end

struct TrialResult
    fixated_mutant::Bool
    absorbing_state::Int
    steps::Int
    timeout::Bool
    mutant_vertex::Int
end

struct Experiment
    id::Int
    name::String
    rule::UpdateRule
    N::Int
    k::Int
    T::Vector{Float64}
    S::Vector{Float64}
    lambdas::Vector{Float64}
    eta::Vector{Float64}
    omega::Float64
    selection_strength::Float64
    fitness_map::FitnessMap
    payoff_scale::PayoffScale
    timing::EnvironmentTiming
    environment_sweeps::Int
    num_networks::Int
    repeats_per_network::Int
    max_steps::Int
    swaps_per_edge::Int
    bootstrap_samples::Int
end

struct RunOptions
    profile::String
    output_dir::String
    base_seed::UInt64
    raw_output::Bool
    resume::Bool
    fail_on_timeout::Bool
    dry_run::Bool
end

struct PointTask
    experiment::Experiment
    lambda_index::Int
    lambda::Float64
end

const TYPE_II_T = Float64[1.10, 0.90, 1.20, 0.70]
const TYPE_II_S = Float64[-0.10, -2.10, 0.60, 0.50]
const THREE_ROOT_T = Float64[1.21, 0.05, 2.82, 0.90]
const THREE_ROOT_S = Float64[-0.21, -0.05, 0.20, 0.10]

const TYPE_II_DB_K8_LAMBDAS = Float64[
    0.02, 0.03, 0.08, 0.20, 0.410350114, 0.80, 1.10, 1.50,
]

const THREE_ROOT_DB_K10_LAMBDAS = Float64[
    0.10, 0.18, 0.32, 0.466761506, 0.70,
    1.05, 1.423378360, 1.80, 2.70, 3.00,
]

const MATCHED_RULE_LAMBDAS = Float64[
    0.005, 0.010, 0.020, 0.10, 0.410350114, 0.90, 1.10, 1.40,
]

const PC_BD_LAMBDAS = Float64[0.50, 1.00, 1.30, 1.50, 2.00]

rule_name(rule::UpdateRule) =
    rule == DB ? "DB" : rule == IM ? "IM" : rule == PC ? "PC" : "BD"

fitness_map_name(map::FitnessMap) =
    map == ExponentialFitness ? "exponential" : "linear"

selection_map_name(experiment::Experiment) =
    experiment.rule == PC ? "fermi" : fitness_map_name(experiment.fitness_map)

payoff_scale_name(scale::PayoffScale) =
    scale == AveragePayoff ? "average" : "cumulative"

timing_name(timing::EnvironmentTiming) =
    timing == PostReplacement ? "post_replacement" : "pre_replacement"

function parse_rule(value::AbstractString)
    normalized = uppercase(strip(value))
    normalized == "DB" && return DB
    normalized == "IM" && return IM
    normalized == "PC" && return PC
    normalized == "BD" && return BD
    error("Unknown update rule '$value'. Use DB, IM, PC, or BD.")
end

function parse_fitness_map(value::AbstractString)
    normalized = lowercase(strip(value))
    normalized in ("exponential", "exp") && return ExponentialFitness
    normalized in ("linear", "lin") && return LinearFitness
    error("Unknown fitness map '$value'. Use exponential or linear.")
end

function parse_payoff_scale(value::AbstractString)
    normalized = lowercase(strip(value))
    normalized in ("average", "mean", "normalized") && return AveragePayoff
    normalized in ("cumulative", "sum") && return CumulativePayoff
    error("Unknown payoff scale '$value'. Use average or cumulative.")
end

function parse_timing(value::AbstractString)
    normalized = lowercase(strip(value))
    normalized in ("post", "post_replacement", "post-replacement") &&
        return PostReplacement
    normalized in ("pre", "pre_replacement", "pre-replacement") &&
        return PreReplacement
    error("Unknown timing '$value'. Use post or pre.")
end

function parse_bool(value::AbstractString)
    normalized = lowercase(strip(value))
    normalized in ("true", "1", "yes", "y", "on") && return true
    normalized in ("false", "0", "no", "n", "off") && return false
    error("Cannot parse Boolean value '$value'.")
end

function parse_cli(args::Vector{String})
    options = Dict{String, String}()
    flags = Set{String}()

    for argument in args
        startswith(argument, "--") || error("Unexpected argument '$argument'.")
        body = argument[3:end]
        if occursin('=', body)
            key, value = split(body, '='; limit=2)
            options[lowercase(key)] = value
        else
            push!(flags, lowercase(body))
        end
    end

    return options, flags
end

get_string(options, key, default) = get(options, key, default)
get_int(options, key, default) = parse(Int, get(options, key, string(default)))
get_float(options, key, default) = parse(Float64, get(options, key, string(default)))
get_bool(options, key, default) = parse_bool(get(options, key, string(default)))

function default_output_directory(profile::String)
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    return joinpath(dirname(@__DIR__), "data", "r1_simulation", "$(profile)_$timestamp")
end

function make_experiment(;
    id::Int,
    name::String,
    rule::UpdateRule,
    N::Int,
    k::Int,
    T::AbstractVector{<:Real},
    S::AbstractVector{<:Real},
    lambdas::AbstractVector{<:Real},
    eta::AbstractVector{<:Real}=ones(length(T) - 1),
    omega::Real=2 / 3,
    selection_strength::Real=0.10,
    fitness_map::FitnessMap=ExponentialFitness,
    payoff_scale::PayoffScale=AveragePayoff,
    timing::EnvironmentTiming=PostReplacement,
    environment_sweeps::Int=1,
    num_networks::Int=100,
    repeats_per_network::Int=200,
    max_steps::Int=5_000_000,
    swaps_per_edge::Int=20,
    bootstrap_samples::Int=2_000,
)
    return Experiment(
        id,
        name,
        rule,
        N,
        k,
        Float64.(T),
        Float64.(S),
        Float64.(lambdas),
        Float64.(eta),
        Float64(omega),
        Float64(selection_strength),
        fitness_map,
        payoff_scale,
        timing,
        environment_sweeps,
        num_networks,
        repeats_per_network,
        max_steps,
        swaps_per_edge,
        bootstrap_samples,
    )
end

function validate_experiment(experiment::Experiment)
    experiment.id > 0 || error("Experiment id must be positive.")
    isempty(strip(experiment.name)) && error("Experiment name cannot be empty.")
    experiment.N > experiment.k >= 3 || error("Require N > k >= 3.")
    iseven(experiment.N * experiment.k) || error("N*k must be even.")

    n = length(experiment.T)
    n >= 2 || error("At least two environmental states are required.")
    length(experiment.S) == n || error("T and S must have the same length.")
    length(experiment.eta) == n - 1 || error("eta must have n-1 entries.")
    all(isfinite, experiment.T) || error("T contains a non-finite value.")
    all(isfinite, experiment.S) || error("S contains a non-finite value.")
    all(isfinite, experiment.eta) || error("eta contains a non-finite value.")
    all(>(0.0), experiment.eta) || error("All eta values must be positive.")

    isempty(experiment.lambdas) && error("At least one lambda is required.")
    all(isfinite, experiment.lambdas) || error("lambda contains a non-finite value.")
    all(>(0.0), experiment.lambdas) || error("All lambda values must be positive.")
    issorted(experiment.lambdas) || error("lambda values must be sorted.")
    length(unique(experiment.lambdas)) == length(experiment.lambdas) ||
        error("lambda values must be unique.")

    0.0 < experiment.omega <= 1.0 || error("Require 0 < omega <= 1.")
    experiment.selection_strength >= 0.0 || error("Selection strength must be non-negative.")
    experiment.environment_sweeps >= 1 || error("environment_sweeps must be >= 1.")
    experiment.num_networks >= 1 || error("num_networks must be >= 1.")
    experiment.repeats_per_network >= 1 || error("repeats_per_network must be >= 1.")
    experiment.max_steps >= 1 || error("max_steps must be >= 1.")
    experiment.swaps_per_edge >= 1 || error("swaps_per_edge must be >= 1.")
    experiment.bootstrap_samples >= 0 || error("bootstrap_samples cannot be negative.")

    if experiment.fitness_map == LinearFitness && experiment.rule != PC
        minimum_stage_payoff = minimum(vcat(0.0, 1.0, experiment.T, experiment.S))
        minimum_payoff = experiment.payoff_scale == AveragePayoff ?
            minimum_stage_payoff : experiment.k * minimum_stage_payoff
        minimum_fitness = (
            1.0 - experiment.selection_strength +
            experiment.selection_strength * minimum_payoff
        )
        minimum_fitness > 0.0 || error(
            "Linear fitness is not guaranteed positive: lower bound=$minimum_fitness. " *
            "Use exponential fitness or reduce selection strength."
        )
    end

    return nothing
end

function structure_coefficient(rule::UpdateRule, k::Int)
    rule == DB && return (k + 1) / (k - 1)
    rule == IM && return (k + 3) / (k + 1)
    return 1.0
end

function profile_multipliers(eta::Vector{Float64})
    multipliers = ones(Float64, length(eta) + 1)
    for index in eachindex(eta)
        multipliers[index + 1] = multipliers[index] * eta[index]
    end
    return multipliers
end

function stationary_weights(lambda::Float64, eta::Vector{Float64})
    lambda > 0.0 || error("lambda must be positive.")
    log_lambda = log(lambda)
    log_weights = zeros(Float64, length(eta) + 1)

    for index in eachindex(eta)
        log_weights[index + 1] = log_weights[index] + log_lambda + log(eta[index])
    end

    maximum_log_weight = maximum(log_weights)
    weights = exp.(log_weights .- maximum_log_weight)
    weights ./= sum(weights)
    return weights
end

function response_phi(experiment::Experiment, lambda::Float64)
    deltas = experiment.T .- experiment.S
    return dot(stationary_weights(lambda, experiment.eta), deltas)
end

function mixed_rates(lambda::Float64, eta::Vector{Float64}, omega::Float64)
    n = length(eta) + 1
    raw_up = zeros(Float64, n)
    raw_down = zeros(Float64, n)

    for link in eachindex(eta)
        ratio = lambda * eta[link]
        raw_up[link] = ratio / (1.0 + ratio)
        raw_down[link + 1] = 1.0 / (1.0 + ratio)
    end

    maximum_row_activity = maximum(raw_up .+ raw_down)
    maximum_row_activity > 0.0 || error("Mixed-edge kernel has zero activity.")
    scale = omega / maximum_row_activity
    up = scale .* raw_up
    down = scale .* raw_down

    maximum(up .+ down) <= 1.0 + 64eps(Float64) ||
        error("Mixed-edge transition probabilities are not row-stochastic.")

    return MixedRates(up, down)
end

function mixed_transition_matrix(rates::MixedRates)
    n = length(rates.up)
    matrix = zeros(Float64, n, n)
    for state in 1:n
        matrix[state, state] = 1.0 - rates.up[state] - rates.down[state]
        state < n && (matrix[state, state + 1] = rates.up[state])
        state > 1 && (matrix[state, state - 1] = rates.down[state])
    end
    return matrix
end

function mixed_spectral_gap(rates::MixedRates)
    eigenvalues = eigvals(mixed_transition_matrix(rates))
    stationary_index = argmin(abs.(eigenvalues .- 1.0))
    nonstationary_moduli = Float64[
        abs(eigenvalues[index]) for index in eachindex(eigenvalues)
        if index != stationary_index
    ]
    isempty(nonstationary_moduli) && return 1.0
    return clamp(1.0 - maximum(nonstationary_moduli), 0.0, 1.0)
end

function positive_real_polynomial_roots(
    coefficients::AbstractVector{<:Real};
    coefficient_atol::Float64=1e-12,
    imaginary_atol::Float64=1e-9,
)
    working = Float64.(coefficients)
    while length(working) > 1 && abs(last(working)) <= coefficient_atol
        pop!(working)
    end

    degree = length(working) - 1
    degree <= 0 && return Float64[]
    all(abs.(working) .<= coefficient_atol) && return Float64[]

    leading = last(working)
    companion = zeros(Float64, degree, degree)
    for row in 2:degree
        companion[row, row - 1] = 1.0
    end
    companion[:, degree] .= -working[1:degree] ./ leading

    roots = Float64[]
    for root in eigvals(companion)
        real_part = real(root)
        tolerance = imaginary_atol * max(1.0, abs(real_part))
        if abs(imag(root)) <= tolerance && real_part > 0.0
            push!(roots, real_part)
        end
    end
    sort!(roots)
    return roots
end

function theoretical_roots(experiment::Experiment)
    sigma = structure_coefficient(experiment.rule, experiment.k)
    deltas = experiment.T .- experiment.S
    coefficients = profile_multipliers(experiment.eta) .* (sigma .- deltas)
    return positive_real_polynomial_roots(coefficients)
end

@inline function canonical_edge(u::Int, v::Int)
    return u < v ? (u, v) : (v, u)
end

function graph_is_connected(graph::RegularGraph)
    N = length(graph.neighbors)
    visited = falses(N)
    queue = Vector{Int}(undef, N)
    head = 1
    tail = 1
    queue[1] = 1
    visited[1] = true

    while head <= tail
        vertex = queue[head]
        head += 1
        for neighbor in graph.neighbors[vertex]
            if !visited[neighbor]
                tail += 1
                queue[tail] = neighbor
                visited[neighbor] = true
            end
        end
    end

    return all(visited)
end

function build_graph_from_edges(edges::Vector{Tuple{Int, Int}}, N::Int)
    sorted_edges = sort(edges)
    edge_u = Vector{Int}(undef, length(sorted_edges))
    edge_v = Vector{Int}(undef, length(sorted_edges))
    neighbors = [Int[] for _ in 1:N]

    for (edge_index, (u, v)) in enumerate(sorted_edges)
        edge_u[edge_index] = u
        edge_v[edge_index] = v
        push!(neighbors[u], v)
        push!(neighbors[v], u)
    end
    foreach(sort!, neighbors)
    return RegularGraph(edge_u, edge_v, neighbors)
end

function regular_graph_sha256(graph::RegularGraph)
    buffer = IOBuffer()
    for edge_index in eachindex(graph.edge_u)
        print(buffer, graph.edge_u[edge_index], ',', graph.edge_v[edge_index], ';')
    end
    return bytes2hex(sha256(take!(buffer)))
end

function generate_randomized_regular_graph(
    rng::AbstractRNG,
    N::Int,
    k::Int;
    swaps_per_edge::Int=20,
    maximum_attempts::Int=20,
)
    N > k >= 1 || error("Require N > k >= 1.")
    iseven(N * k) || error("N*k must be even.")
    isodd(k) && isodd(N) && error("N must be even when k is odd.")

    for _ in 1:maximum_attempts
        edge_set = Set{Tuple{Int, Int}}()
        half_k = div(k, 2)

        for distance in 1:half_k
            for vertex in 1:N
                neighbor = mod1(vertex + distance, N)
                push!(edge_set, canonical_edge(vertex, neighbor))
            end
        end

        if isodd(k)
            for vertex in 1:div(N, 2)
                push!(edge_set, (vertex, vertex + div(N, 2)))
            end
        end

        edges = sort!(collect(edge_set))
        number_of_edges = length(edges)
        target_swaps = swaps_per_edge * number_of_edges
        maximum_trials = max(1_000_000, 100 * target_swaps)
        successful_swaps = 0

        for _ in 1:maximum_trials
            successful_swaps >= target_swaps && break
            first_index = rand(rng, 1:number_of_edges)
            second_index = rand(rng, 1:number_of_edges)
            first_index == second_index && continue

            first_edge = edges[first_index]
            second_edge = edges[second_index]
            a, b = first_edge
            c, d = second_edge
            length(Set((a, b, c, d))) == 4 || continue

            if rand(rng) < 0.5
                new_first = canonical_edge(a, c)
                new_second = canonical_edge(b, d)
            else
                new_first = canonical_edge(a, d)
                new_second = canonical_edge(b, c)
            end

            new_first == new_second && continue
            delete!(edge_set, first_edge)
            delete!(edge_set, second_edge)

            if new_first in edge_set || new_second in edge_set
                push!(edge_set, first_edge)
                push!(edge_set, second_edge)
                continue
            end

            push!(edge_set, new_first)
            push!(edge_set, new_second)
            edges[first_index] = new_first
            edges[second_index] = new_second
            successful_swaps += 1
        end

        successful_swaps == target_swaps || continue
        graph = build_graph_from_edges(edges, N)
        all(length(neighbors) == k for neighbors in graph.neighbors) || continue
        graph_is_connected(graph) || continue
        return graph
    end

    error("Failed to generate a connected randomized k-regular graph.")
end

@inline function splitmix64(value::UInt64)
    value += UInt64(0x9e3779b97f4a7c15)
    value = xor(value, value >> 30) * UInt64(0xbf58476d1ce4e5b9)
    value = xor(value, value >> 27) * UInt64(0x94d049bb133111eb)
    return xor(value, value >> 31)
end

function derive_seed(base_seed::UInt64, components::UInt64...)
    value = base_seed
    for component in components
        value = splitmix64(xor(value, splitmix64(component)))
    end
    return value
end

function rng_from_seed(seed::UInt64)
    maximum_seed = UInt64(typemax(Int))
    return MersenneTwister(Int(seed % maximum_seed))
end

rule_seed_code(rule::UpdateRule) = UInt64(Int(rule) + 1)

function graph_seed(options::RunOptions, experiment::Experiment, graph_id::Int)
    return derive_seed(
        options.base_seed,
        UInt64(0x4752415048),
        UInt64(experiment.N),
        UInt64(experiment.k),
        UInt64(graph_id),
    )
end

function trial_seed(
    options::RunOptions,
    experiment::Experiment,
    lambda::Float64,
    graph_id::Int,
    invasion_code::Int,
    repeat_id::Int,
)
    return derive_seed(
        options.base_seed,
        UInt64(0x545249414c),
        UInt64(experiment.id),
        rule_seed_code(experiment.rule),
        reinterpret(UInt64, lambda),
        UInt64(graph_id),
        UInt64(invasion_code),
        UInt64(repeat_id),
    )
end

function bootstrap_seed(options::RunOptions, experiment::Experiment, lambda::Float64)
    return derive_seed(
        options.base_seed,
        UInt64(0x424f4f5453),
        UInt64(experiment.id),
        rule_seed_code(experiment.rule),
        reinterpret(UInt64, lambda),
    )
end

function compute_payoffs!(
    payoffs::Vector{Float64},
    graph::RegularGraph,
    edge_states::Vector{Int},
    strategies::Vector{Int},
    T::Vector{Float64},
    S::Vector{Float64},
)
    fill!(payoffs, 0.0)
    for edge_index in eachindex(graph.edge_u)
        u = graph.edge_u[edge_index]
        v = graph.edge_v[edge_index]
        state = edge_states[edge_index]
        strategy_u = strategies[u]
        strategy_v = strategies[v]

        if strategy_u == 1 && strategy_v == 1
            payoffs[u] += 1.0
            payoffs[v] += 1.0
        elseif strategy_u == 1 && strategy_v == 0
            payoffs[u] += S[state]
            payoffs[v] += T[state]
        elseif strategy_u == 0 && strategy_v == 1
            payoffs[u] += T[state]
            payoffs[v] += S[state]
        end
    end
    return payoffs
end

@inline function scaled_payoff(payoff::Float64, experiment::Experiment)
    return experiment.payoff_scale == AveragePayoff ? payoff / experiment.k : payoff
end

@inline function fitness_value(payoff::Float64, experiment::Experiment)
    scaled = scaled_payoff(payoff, experiment)
    if experiment.fitness_map == ExponentialFitness
        return exp(clamp(experiment.selection_strength * scaled, -700.0, 700.0))
    end

    fitness = (
        1.0 - experiment.selection_strength +
        experiment.selection_strength * scaled
    )
    fitness > 0.0 || error(
        "Non-positive linear fitness $fitness encountered. " *
        "Use exponential fitness or reduce selection strength."
    )
    return fitness
end

function weighted_neighbor(
    rng::AbstractRNG,
    candidates::Vector{Int},
    payoffs::Vector{Float64},
    experiment::Experiment,
)
    total_weight = 0.0
    for candidate in candidates
        total_weight += fitness_value(payoffs[candidate], experiment)
    end
    isfinite(total_weight) && total_weight > 0.0 || error("Invalid total fitness weight.")

    threshold = rand(rng) * total_weight
    cumulative = 0.0
    for candidate in candidates
        cumulative += fitness_value(payoffs[candidate], experiment)
        cumulative >= threshold && return candidate
    end
    return last(candidates)
end

function death_birth_update!(
    rng::AbstractRNG,
    strategies::Vector{Int},
    graph::RegularGraph,
    payoffs::Vector{Float64},
    experiment::Experiment,
)
    dead = rand(rng, eachindex(strategies))
    reproducer = weighted_neighbor(rng, graph.neighbors[dead], payoffs, experiment)
    strategies[dead] = strategies[reproducer]
    return nothing
end

function imitation_update!(
    rng::AbstractRNG,
    strategies::Vector{Int},
    graph::RegularGraph,
    payoffs::Vector{Float64},
    experiment::Experiment,
)
    focal = rand(rng, eachindex(strategies))
    total_weight = fitness_value(payoffs[focal], experiment)
    for neighbor in graph.neighbors[focal]
        total_weight += fitness_value(payoffs[neighbor], experiment)
    end

    threshold = rand(rng) * total_weight
    cumulative = fitness_value(payoffs[focal], experiment)
    if cumulative >= threshold
        return nothing
    end
    for neighbor in graph.neighbors[focal]
        cumulative += fitness_value(payoffs[neighbor], experiment)
        if cumulative >= threshold
            strategies[focal] = strategies[neighbor]
            return nothing
        end
    end
    strategies[focal] = strategies[last(graph.neighbors[focal])]
    return nothing
end

@inline function logistic(value::Float64)
    if value >= 0.0
        return 1.0 / (1.0 + exp(-min(value, 700.0)))
    end
    exponential = exp(max(value, -700.0))
    return exponential / (1.0 + exponential)
end

function pairwise_comparison_update!(
    rng::AbstractRNG,
    strategies::Vector{Int},
    graph::RegularGraph,
    payoffs::Vector{Float64},
    experiment::Experiment,
)
    focal = rand(rng, eachindex(strategies))
    model = rand(rng, graph.neighbors[focal])
    payoff_difference = (
        scaled_payoff(payoffs[model], experiment) -
        scaled_payoff(payoffs[focal], experiment)
    )
    adoption_probability = logistic(experiment.selection_strength * payoff_difference)
    if rand(rng) < adoption_probability
        strategies[focal] = strategies[model]
    end
    return nothing
end

function birth_death_update!(
    rng::AbstractRNG,
    strategies::Vector{Int},
    graph::RegularGraph,
    payoffs::Vector{Float64},
    experiment::Experiment,
)
    total_weight = 0.0
    for individual in eachindex(strategies)
        total_weight += fitness_value(payoffs[individual], experiment)
    end
    threshold = rand(rng) * total_weight
    cumulative = 0.0
    reproducer = lastindex(strategies)
    for individual in eachindex(strategies)
        cumulative += fitness_value(payoffs[individual], experiment)
        if cumulative >= threshold
            reproducer = individual
            break
        end
    end
    dead = rand(rng, graph.neighbors[reproducer])
    strategies[dead] = strategies[reproducer]
    return nothing
end

function strategy_update!(
    rng::AbstractRNG,
    strategies::Vector{Int},
    graph::RegularGraph,
    payoffs::Vector{Float64},
    experiment::Experiment,
)
    experiment.rule == DB &&
        return death_birth_update!(rng, strategies, graph, payoffs, experiment)
    experiment.rule == IM &&
        return imitation_update!(rng, strategies, graph, payoffs, experiment)
    experiment.rule == PC &&
        return pairwise_comparison_update!(rng, strategies, graph, payoffs, experiment)
    return birth_death_update!(rng, strategies, graph, payoffs, experiment)
end

function update_environment!(
    rng::AbstractRNG,
    edge_states::Vector{Int},
    graph::RegularGraph,
    strategies::Vector{Int},
    rates::MixedRates,
)
    n = length(rates.up)
    for edge_index in eachindex(graph.edge_u)
        u = graph.edge_u[edge_index]
        v = graph.edge_v[edge_index]
        cooperators = strategies[u] + strategies[v]
        state = edge_states[edge_index]

        if cooperators == 2
            edge_states[edge_index] = min(state + 1, n)
        elseif cooperators == 0
            edge_states[edge_index] = max(state - 1, 1)
        else
            random_value = rand(rng)
            if random_value < rates.up[state]
                edge_states[edge_index] = state + 1
            elseif random_value < rates.up[state] + rates.down[state]
                edge_states[edge_index] = state - 1
            end
        end
    end
    return nothing
end

function fixation_state(strategies::Vector{Int})
    cooperators = sum(strategies)
    cooperators == 0 && return 0
    cooperators == length(strategies) && return 1
    return -1
end

function initialize_trial(
    rng::AbstractRNG,
    graph::RegularGraph,
    number_of_states::Int,
    invasion::Symbol,
)
    N = length(graph.neighbors)
    mutant_vertex = rand(rng, 1:N)
    if invasion == :C
        strategies = zeros(Int, N)
        strategies[mutant_vertex] = 1
        edge_states = ones(Int, length(graph.edge_u))
    elseif invasion == :D
        strategies = ones(Int, N)
        strategies[mutant_vertex] = 0
        edge_states = fill(number_of_states, length(graph.edge_u))
    else
        error("Invasion must be :C or :D.")
    end
    return strategies, edge_states, mutant_vertex
end

function population_step!(
    rng::AbstractRNG,
    graph::RegularGraph,
    strategies::Vector{Int},
    edge_states::Vector{Int},
    payoffs::Vector{Float64},
    experiment::Experiment,
    rates::MixedRates,
)
    compute_payoffs!(
        payoffs,
        graph,
        edge_states,
        strategies,
        experiment.T,
        experiment.S,
    )

    if experiment.timing == PreReplacement
        for _ in 1:experiment.environment_sweeps
            update_environment!(rng, edge_states, graph, strategies, rates)
        end
        strategy_update!(rng, strategies, graph, payoffs, experiment)
    else
        strategy_update!(rng, strategies, graph, payoffs, experiment)
        for _ in 1:experiment.environment_sweeps
            update_environment!(rng, edge_states, graph, strategies, rates)
        end
    end
    return nothing
end

function run_fixation_trial(
    rng::AbstractRNG,
    graph::RegularGraph,
    experiment::Experiment,
    rates::MixedRates,
    invasion::Symbol,
)
    strategies, edge_states, mutant_vertex = initialize_trial(
        rng,
        graph,
        length(experiment.T),
        invasion,
    )
    payoffs = zeros(Float64, experiment.N)

    for step in 1:experiment.max_steps
        population_step!(
            rng,
            graph,
            strategies,
            edge_states,
            payoffs,
            experiment,
            rates,
        )

        absorbing_state = fixation_state(strategies)
        if absorbing_state != -1
            mutant_state = invasion == :C ? 1 : 0
            return TrialResult(
                absorbing_state == mutant_state,
                absorbing_state,
                step,
                false,
                mutant_vertex,
            )
        end
    end

    return TrialResult(false, -1, experiment.max_steps, true, mutant_vertex)
end

function wilson_interval(successes::Int, attempts::Int; z::Float64=1.959963984540054)
    attempts > 0 || return (NaN, NaN)
    probability = successes / attempts
    z2 = z^2
    denominator = 1.0 + z2 / attempts
    center = (probability + z2 / (2attempts)) / denominator
    half_width = (
        z * sqrt(probability * (1.0 - probability) / attempts + z2 / (4attempts^2)) /
        denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)
end

function newcombe_difference_interval(
    success_C::Int,
    attempts_C::Int,
    success_D::Int,
    attempts_D::Int,
)
    probability_C = success_C / attempts_C
    probability_D = success_D / attempts_D
    lower_C, upper_C = wilson_interval(success_C, attempts_C)
    lower_D, upper_D = wilson_interval(success_D, attempts_D)
    difference = probability_C - probability_D
    lower = difference - sqrt((probability_C - lower_C)^2 + (upper_D - probability_D)^2)
    upper = difference + sqrt((upper_C - probability_C)^2 + (probability_D - lower_D)^2)
    return lower, upper
end

function graph_bootstrap_interval(
    rng::AbstractRNG,
    graph_advantages::Vector{Float64},
    bootstrap_samples::Int,
)
    graph_count = length(graph_advantages)
    if graph_count < 2 || bootstrap_samples < 1
        return NaN, NaN
    end

    estimates = Vector{Float64}(undef, bootstrap_samples)
    for sample in 1:bootstrap_samples
        total = 0.0
        for _ in 1:graph_count
            total += graph_advantages[rand(rng, 1:graph_count)]
        end
        estimates[sample] = total / graph_count
    end
    return quantile(estimates, 0.025), quantile(estimates, 0.975)
end

function csv_escape(value)
    text = string(value)
    if occursin(',', text) || occursin('"', text) || occursin('\n', text)
        return "\"" * replace(text, "\"" => "\"\"") * "\""
    end
    return text
end

function vector_field(values::AbstractVector)
    return join((@sprintf("%.12g", Float64(value)) for value in values), ';')
end

function safe_name(value::AbstractString)
    return replace(lowercase(value), r"[^a-z0-9_-]+" => "_")
end

function lambda_file_component(lambda::Float64)
    return replace(@sprintf("%.9g", lambda), "." => "p", "-" => "m", "+" => "")
end

function point_basename(task::PointTask)
    experiment = task.experiment
    return @sprintf(
        "%03d_%s_%s_k%d_lambda_%s",
        experiment.id,
        safe_name(experiment.name),
        lowercase(rule_name(experiment.rule)),
        experiment.k,
        lambda_file_component(task.lambda),
    )
end

function write_raw_header(io::IO)
    println(
        io,
        "experiment_id,experiment,rule,num_states,N,k,lambda,omega,eta," *
        "mixed_up_rates,mixed_down_rates,rate_normalization," *
        "selection_strength,selection_map,payoff_scale,environment_timing," *
        "environment_initialization,environment_sweeps,graph_id,repeat_id," *
        "invasion,mutant_vertex," *
        "graph_seed,graph_sha256,trial_seed,fixated_mutant,absorbing_state,steps,timeout",
    )
end

function write_raw_row(
    io::IO,
    experiment::Experiment,
    lambda::Float64,
    rates::MixedRates,
    graph_id::Int,
    repeat_id::Int,
    invasion::Symbol,
    graph_seed_value::UInt64,
    graph_hash::String,
    trial_seed_value::UInt64,
    result::TrialResult,
)
    fields = Any[
        experiment.id,
        experiment.name,
        rule_name(experiment.rule),
        length(experiment.T),
        experiment.N,
        experiment.k,
        @sprintf("%.12g", lambda),
        @sprintf("%.12g", experiment.omega),
        vector_field(experiment.eta),
        vector_field(rates.up),
        vector_field(rates.down),
        "max_row_activity",
        @sprintf("%.12g", experiment.selection_strength),
        selection_map_name(experiment),
        payoff_scale_name(experiment.payoff_scale),
        timing_name(experiment.timing),
        "resident_equilibrium_floor_ceiling",
        experiment.environment_sweeps,
        graph_id,
        repeat_id,
        String(invasion),
        result.mutant_vertex,
        graph_seed_value,
        graph_hash,
        trial_seed_value,
        result.fixated_mutant,
        result.absorbing_state,
        result.steps,
        result.timeout,
    ]
    println(io, join(csv_escape.(fields), ','))
end

const POINT_SUMMARY_HEADER = (
    "experiment_id,experiment,rule,num_states,N,k,lambda,omega,eta," *
    "mixed_up_rates,mixed_down_rates,rate_normalization,T,S," *
    "selection_strength,selection_map,payoff_scale,environment_timing," *
    "environment_initialization,environment_sweeps,num_networks," *
    "repeats_per_network,attempts_C,attempts_D," *
    "success_C,success_D,timeout_C,timeout_D,rhoC,rhoD,rhoC_minus_rhoD," *
    "graph_se,graph_ci95_low,graph_ci95_high,newcombe_ci95_low," *
    "newcombe_ci95_high,mean_steps_C,mean_steps_D,phi,sigma,sigma_minus_phi," *
    "theory_favoured,spectral_gap,N_times_spectral_gap,max_steps,bootstrap_samples"
)

function write_point_summary(
    path::String,
    experiment::Experiment,
    lambda::Float64,
    attempts::Vector{Int},
    successes::Vector{Int},
    timeouts::Vector{Int},
    step_sums::Vector{Int},
    graph_advantages::Vector{Float64},
    graph_interval::Tuple{Float64, Float64},
    newcombe_interval::Tuple{Float64, Float64},
)
    no_timeouts = sum(timeouts) == 0
    rho_C = no_timeouts ? successes[1] / attempts[1] : NaN
    rho_D = no_timeouts ? successes[2] / attempts[2] : NaN
    advantage = rho_C - rho_D
    graph_se = length(graph_advantages) > 1 ?
        std(graph_advantages) / sqrt(length(graph_advantages)) : NaN
    rates = mixed_rates(lambda, experiment.eta, experiment.omega)
    spectral_gap = mixed_spectral_gap(rates)
    phi = response_phi(experiment, lambda)
    sigma = structure_coefficient(experiment.rule, experiment.k)
    gap = sigma - phi
    theory_favoured = gap > 1e-12 ? "C" : gap < -1e-12 ? "D" : "boundary"

    fields = Any[
        experiment.id,
        experiment.name,
        rule_name(experiment.rule),
        length(experiment.T),
        experiment.N,
        experiment.k,
        @sprintf("%.12g", lambda),
        @sprintf("%.12g", experiment.omega),
        vector_field(experiment.eta),
        vector_field(rates.up),
        vector_field(rates.down),
        "max_row_activity",
        vector_field(experiment.T),
        vector_field(experiment.S),
        @sprintf("%.12g", experiment.selection_strength),
        selection_map_name(experiment),
        payoff_scale_name(experiment.payoff_scale),
        timing_name(experiment.timing),
        "resident_equilibrium_floor_ceiling",
        experiment.environment_sweeps,
        experiment.num_networks,
        experiment.repeats_per_network,
        attempts[1],
        attempts[2],
        successes[1],
        successes[2],
        timeouts[1],
        timeouts[2],
        rho_C,
        rho_D,
        advantage,
        graph_se,
        graph_interval[1],
        graph_interval[2],
        newcombe_interval[1],
        newcombe_interval[2],
        step_sums[1] / attempts[1],
        step_sums[2] / attempts[2],
        phi,
        sigma,
        gap,
        theory_favoured,
        spectral_gap,
        experiment.N * spectral_gap,
        experiment.max_steps,
        experiment.bootstrap_samples,
    ]

    temporary_path = path * ".tmp"
    open(temporary_path, "w") do io
        println(io, POINT_SUMMARY_HEADER)
        println(io, join(csv_escape.(fields), ','))
    end
    mv(temporary_path, path; force=true)
    return nothing
end

function run_point(task::PointTask, options::RunOptions, print_lock::ReentrantLock)
    experiment = task.experiment
    lambda = task.lambda
    basename = point_basename(task)
    raw_path = joinpath(options.output_dir, basename * "_raw.csv")
    summary_path = joinpath(options.output_dir, basename * "_summary.csv")

    if options.resume && isfile(summary_path) && (!options.raw_output || isfile(raw_path))
        lock(print_lock) do
            println("[skip] $basename already complete")
        end
        return nothing
    end
    if !options.resume && (isfile(summary_path) || (options.raw_output && isfile(raw_path)))
        error("Output for $basename already exists. Use a new directory or --resume=true.")
    end

    lock(print_lock) do
        println(
            "[start] $basename with $(min(nthreads(), experiment.num_networks)) graph workers; " *
            "$(experiment.num_networks * experiment.repeats_per_network) trials/direction"
        )
    end

    rates = mixed_rates(lambda, experiment.eta, experiment.omega)
    num_graphs = experiment.num_networks
    success_by_graph = zeros(Int, num_graphs, 2)
    timeout_by_graph = zeros(Int, num_graphs, 2)
    steps_by_graph = zeros(Int, num_graphs, 2)
    raw_temporary_path = raw_path * ".tmp"

    # One graph belongs to one task. No simulation counters are shared between
    # tasks; only complete per-graph CSV buffers pass through the I/O lock.
    raw_io = options.raw_output ? open(raw_temporary_path, "w") : nothing
    raw_lock = ReentrantLock()
    options.raw_output && write_raw_header(raw_io)

    try
        Threads.@threads :dynamic for graph_id in 1:num_graphs
            graph_seed_value = graph_seed(options, experiment, graph_id)
            graph = generate_randomized_regular_graph(
                rng_from_seed(graph_seed_value),
                experiment.N,
                experiment.k;
                swaps_per_edge=experiment.swaps_per_edge,
            )
            graph_hash = options.raw_output ? regular_graph_sha256(graph) : ""
            raw_buffer = IOBuffer()

            for (direction_index, invasion) in enumerate((:C, :D))
                for repeat_id in 1:experiment.repeats_per_network
                    trial_seed_value = trial_seed(
                        options,
                        experiment,
                        lambda,
                        graph_id,
                        direction_index,
                        repeat_id,
                    )
                    result = run_fixation_trial(
                        rng_from_seed(trial_seed_value),
                        graph,
                        experiment,
                        rates,
                        invasion,
                    )

                    steps_by_graph[graph_id, direction_index] += result.steps
                    if result.timeout
                        timeout_by_graph[graph_id, direction_index] += 1
                    elseif result.fixated_mutant
                        success_by_graph[graph_id, direction_index] += 1
                    end

                    if options.raw_output
                        write_raw_row(
                            raw_buffer,
                            experiment,
                            lambda,
                            rates,
                            graph_id,
                            repeat_id,
                            invasion,
                            graph_seed_value,
                            graph_hash,
                            trial_seed_value,
                            result,
                        )
                    end
                end
            end

            if options.raw_output
                lock(raw_lock) do
                    write(raw_io, take!(raw_buffer))
                end
            end
        end
    finally
        options.raw_output && close(raw_io)
    end

    if options.raw_output
        mv(raw_temporary_path, raw_path; force=true)
    end

    attempts = fill(num_graphs * experiment.repeats_per_network, 2)
    successes = vec(sum(success_by_graph; dims=1))
    timeouts = vec(sum(timeout_by_graph; dims=1))
    step_sums = vec(sum(steps_by_graph; dims=1))

    graph_advantages = Float64[]
    if sum(timeouts) == 0
        for graph_id in 1:experiment.num_networks
            push!(
                graph_advantages,
                (
                    success_by_graph[graph_id, 1] -
                    success_by_graph[graph_id, 2]
                ) / experiment.repeats_per_network,
            )
        end
    end

    graph_interval = if isempty(graph_advantages)
        (NaN, NaN)
    else
        graph_bootstrap_interval(
            rng_from_seed(bootstrap_seed(options, experiment, lambda)),
            graph_advantages,
            experiment.bootstrap_samples,
        )
    end

    newcombe_interval = if sum(timeouts) == 0
        newcombe_difference_interval(
            successes[1], attempts[1], successes[2], attempts[2]
        )
    else
        (NaN, NaN)
    end

    write_point_summary(
        summary_path,
        experiment,
        lambda,
        attempts,
        successes,
        timeouts,
        step_sums,
        graph_advantages,
        graph_interval,
        newcombe_interval,
    )

    lock(print_lock) do
        println(
            "[done] $basename: successes C=$(successes[1]), D=$(successes[2]), " *
            "timeouts=$(sum(timeouts))"
        )
    end

    if options.fail_on_timeout && sum(timeouts) > 0
        error(
            "$basename produced $(sum(timeouts)) timeouts. " *
            "Increase --max-steps and rerun this point; do not condition on completed trials."
        )
    end
    return nothing
end

function combine_point_summaries(tasks::Vector{PointTask}, output_dir::String)
    output_path = joinpath(output_dir, "summary.csv")
    temporary_path = output_path * ".tmp"
    open(temporary_path, "w") do output
        println(output, POINT_SUMMARY_HEADER)
        for task in tasks
            point_path = joinpath(output_dir, point_basename(task) * "_summary.csv")
            isfile(point_path) || error("Missing point summary $point_path.")
            lines = readlines(point_path)
            length(lines) == 2 || error("Malformed point summary $point_path.")
            println(output, lines[2])
        end
    end
    mv(temporary_path, output_path; force=true)
    return output_path
end

function write_configuration(experiments::Vector{Experiment}, options::RunOptions, args)
    mkpath(options.output_dir)
    metadata_path = joinpath(options.output_dir, "run_metadata.txt")
    code_hash = bytes2hex(sha256(read(@__FILE__)))
    open(metadata_path, "w") do io
        println(io, "schema_version=1")
        println(io, "created_at=$(now())")
        println(io, "julia_version=$(VERSION)")
        println(io, "julia_threads=$(nthreads())")
        println(io, "profile=$(options.profile)")
        println(io, "base_seed=$(options.base_seed)")
        println(io, "raw_output=$(options.raw_output)")
        println(io, "fail_on_timeout=$(options.fail_on_timeout)")
        println(io, "graph_ensemble=edge_swapped_circulant_regular_connected")
        println(io, "environment_initialization=resident_equilibrium_floor_ceiling")
        println(io, "mixed_rate_normalization=max_row_activity")
        println(io, "code_sha256=$code_hash")
        println(io, "command_line=$(join(args, ' '))")
    end

    configuration_path = joinpath(options.output_dir, "experiments.csv")
    open(configuration_path, "w") do io
        println(
            io,
            "experiment_id,experiment,rule,num_states,N,k,T,S,lambdas,eta,omega," *
            "selection_strength,selection_map,payoff_scale,environment_timing," *
            "environment_initialization,environment_sweeps,num_networks," *
            "repeats_per_network,total_per_direction," *
            "max_steps,swaps_per_edge,bootstrap_samples,theoretical_roots",
        )
        for experiment in experiments
            roots = theoretical_roots(experiment)
            fields = Any[
                experiment.id,
                experiment.name,
                rule_name(experiment.rule),
                length(experiment.T),
                experiment.N,
                experiment.k,
                vector_field(experiment.T),
                vector_field(experiment.S),
                vector_field(experiment.lambdas),
                vector_field(experiment.eta),
                experiment.omega,
                experiment.selection_strength,
                selection_map_name(experiment),
                payoff_scale_name(experiment.payoff_scale),
                timing_name(experiment.timing),
                "resident_equilibrium_floor_ceiling",
                experiment.environment_sweeps,
                experiment.num_networks,
                experiment.repeats_per_network,
                experiment.num_networks * experiment.repeats_per_network,
                experiment.max_steps,
                experiment.swaps_per_edge,
                experiment.bootstrap_samples,
                vector_field(roots),
            ]
            println(io, join(csv_escape.(fields), ','))
        end
    end
    return nothing
end

function common_profile_values(options::Dict{String, String}; smoke::Bool=false)
    default_networks = smoke ? 2 : 100
    default_repeats = smoke ? 5 : 100
    default_steps = smoke ? 100_000 : 5_000_000
    default_bootstrap = smoke ? 100 : 2_000
    return (
        N=get_int(options, "n", smoke ? 40 : 500),
        omega=get_float(options, "omega", 2 / 3),
        selection_strength=get_float(options, "selection", 0.01),
        fitness_map=parse_fitness_map(get_string(options, "fitness-map", "linear")),
        payoff_scale=parse_payoff_scale(get_string(options, "payoff-scale", "cumulative")),
        timing=parse_timing(get_string(options, "timing", "post")),
        environment_sweeps=get_int(options, "environment-sweeps", 1),
        num_networks=get_int(options, "networks", default_networks),
        repeats_per_network=get_int(options, "repeats", default_repeats),
        max_steps=get_int(options, "max-steps", default_steps),
        swaps_per_edge=get_int(options, "swaps-per-edge", smoke ? 5 : 20),
        bootstrap_samples=get_int(options, "bootstrap", default_bootstrap),
    )
end

function profile_experiments(profile::String, cli_options::Dict{String, String})
    normalized = lowercase(profile)
    smoke = normalized == "smoke"
    common = common_profile_values(cli_options; smoke=smoke)
    lambda_override = haskey(cli_options, "lambdas") ?
        parse.(Float64, split(cli_options["lambdas"], ",")) : nothing

    type_ii(; id, name, rule=DB, k=8, lambdas=TYPE_II_DB_K8_LAMBDAS, eta=ones(3)) =
        make_experiment(
            id=id,
            name=name,
            rule=rule,
            N=common.N,
            k=k,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=lambda_override === nothing ? lambdas : lambda_override,
            eta=eta,
            omega=common.omega,
            selection_strength=common.selection_strength,
            fitness_map=common.fitness_map,
            payoff_scale=common.payoff_scale,
            timing=common.timing,
            environment_sweeps=common.environment_sweeps,
            num_networks=common.num_networks,
            repeats_per_network=common.repeats_per_network,
            max_steps=common.max_steps,
            swaps_per_edge=common.swaps_per_edge,
            bootstrap_samples=common.bootstrap_samples,
        )

    three_root(; id=2, name="current_three_root_db_k10") = make_experiment(
        id=id,
        name=name,
        rule=DB,
        N=common.N,
        k=10,
        T=THREE_ROOT_T,
        S=THREE_ROOT_S,
        lambdas=lambda_override === nothing ? THREE_ROOT_DB_K10_LAMBDAS : lambda_override,
        omega=common.omega,
        selection_strength=common.selection_strength,
        fitness_map=common.fitness_map,
        payoff_scale=common.payoff_scale,
        timing=common.timing,
        environment_sweeps=common.environment_sweeps,
        num_networks=common.num_networks,
        repeats_per_network=common.repeats_per_network,
        max_steps=common.max_steps,
        swaps_per_edge=common.swaps_per_edge,
        bootstrap_samples=common.bootstrap_samples,
    )

    if normalized == "smoke"
        return Experiment[
            type_ii(
                id=90,
                name="smoke_type_ii_db_k6",
                k=6,
                lambdas=Float64[0.08, 0.410350114, 1.00],
            ),
        ]
    elseif normalized == "typeii"
        return Experiment[type_ii(id=1, name="current_type_ii_db_k8")]
    elseif normalized == "three"
        return Experiment[three_root()]
    elseif normalized in ("main", "production")
        return Experiment[
            type_ii(id=1, name="current_type_ii_db_k8"),
            three_root(),
        ]
    elseif normalized == "rules"
        return Experiment[
            type_ii(
                id=11,
                name="matched_sigma_db_k10",
                rule=DB,
                k=10,
                lambdas=MATCHED_RULE_LAMBDAS,
            ),
            type_ii(
                id=12,
                name="matched_sigma_im_k8",
                rule=IM,
                k=8,
                lambdas=MATCHED_RULE_LAMBDAS,
            ),
            type_ii(
                id=13,
                name="type_ii_pc_k8",
                rule=PC,
                k=8,
                lambdas=PC_BD_LAMBDAS,
            ),
            type_ii(
                id=14,
                name="type_ii_bd_k8",
                rule=BD,
                k=8,
                lambdas=PC_BD_LAMBDAS,
            ),
        ]
    elseif normalized == "nonuniform"
        return Experiment[
            type_ii(id=21, name="type_ii_uniform", eta=Float64[1.0, 1.0, 1.0]),
            type_ii(id=22, name="type_ii_front_loaded", eta=Float64[1.35, 0.72, 1.18]),
            type_ii(id=23, name="type_ii_back_loaded", eta=Float64[0.72, 1.32, 0.82]),
        ]
    end

    error(
        "Unknown profile '$profile'. Use smoke, typeii, three, main, rules, or nonuniform."
    )
end

function print_experiment_summary(experiments::Vector{Experiment})
    println("Configured experiments:")
    for experiment in experiments
        roots = theoretical_roots(experiment)
        minimum_N_gap = minimum(
            experiment.N * mixed_spectral_gap(
                mixed_rates(lambda, experiment.eta, experiment.omega)
            ) for lambda in experiment.lambdas
        )
        minimum_N_gap_text = @sprintf("%.3f", minimum_N_gap)
        println(
            "  [$(experiment.id)] $(experiment.name): rule=$(rule_name(experiment.rule)), " *
            "N=$(experiment.N), k=$(experiment.k), n=$(length(experiment.T)), " *
            "points=$(length(experiment.lambdas)), trials/direction/point=" *
            "$(experiment.num_networks * experiment.repeats_per_network)"
        )
        println("      T=$(experiment.T)")
        println("      S=$(experiment.S)")
        println(
            "      eta=$(experiment.eta), roots=$(roots), " *
            "min(N*gap)=$minimum_N_gap_text"
        )
        println(
            "      selection_map=$(selection_map_name(experiment)), " *
            "scale=$(payoff_scale_name(experiment.payoff_scale)), " *
            "strength=$(experiment.selection_strength), timing=$(timing_name(experiment.timing))"
        )
    end
end

function run_self_tests()
    @testset "r1_simulation" begin
        graph_rng = MersenneTwister(12345)
        graph = generate_randomized_regular_graph(
            graph_rng, 30, 4; swaps_per_edge=3
        )
        @test length(graph.edge_u) == 60
        @test all(length(neighbors) == 4 for neighbors in graph.neighbors)
        @test graph_is_connected(graph)
        graph_again = generate_randomized_regular_graph(
            MersenneTwister(12345), 30, 4; swaps_per_edge=3
        )
        @test regular_graph_sha256(graph) == regular_graph_sha256(graph_again)

        weights = stationary_weights(2.0, ones(3))
        @test isapprox(weights[2] / weights[1], 2.0; atol=1e-12)
        @test isapprox(weights[4] / weights[3], 2.0; atol=1e-12)
        @test isapprox(sum(weights), 1.0; atol=1e-14)

        rates = mixed_rates(2.0, ones(3), 2 / 3)
        @test isapprox(rates.up[1], 4 / 9; atol=1e-12)
        @test isapprox(rates.down[2], 2 / 9; atol=1e-12)
        @test maximum(rates.up .+ rates.down) <= 1.0
        transition_matrix = mixed_transition_matrix(rates)
        @test maximum(abs.(sum(transition_matrix; dims=2) .- 1.0)) < 1e-14
        @test maximum(abs.(vec(weights' * transition_matrix) .- weights)) < 1e-14
        @test mixed_spectral_gap(rates) > 0.0

        nonuniform_eta = Float64[1.35, 0.72, 1.18]
        nonuniform_rates = mixed_rates(0.4, nonuniform_eta, 2 / 3)
        for link in eachindex(nonuniform_eta)
            @test isapprox(
                nonuniform_rates.up[link] / nonuniform_rates.down[link + 1],
                0.4 * nonuniform_eta[link];
                atol=1e-14,
            )
        end

        main_common = (
            num_networks=1,
            repeats_per_network=1,
            max_steps=100_000,
            swaps_per_edge=3,
            bootstrap_samples=10,
        )
        type_ii = make_experiment(
            id=1,
            name="test_type_ii",
            rule=DB,
            N=30,
            k=8,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=Float64[0.02],
            num_networks=main_common.num_networks,
            repeats_per_network=main_common.repeats_per_network,
            max_steps=main_common.max_steps,
            swaps_per_edge=main_common.swaps_per_edge,
            bootstrap_samples=main_common.bootstrap_samples,
        )
        roots = theoretical_roots(type_ii)
        @test length(roots) == 2
        @test isapprox(roots[1], 0.051130385; atol=2e-9)
        @test isapprox(roots[2], 0.947273746; atol=2e-9)
        for root in roots
            @test isapprox(
                response_phi(type_ii, root),
                structure_coefficient(DB, 8);
                atol=2e-9,
            )
        end

        linear_type_ii = make_experiment(
            id=8,
            name="test_linear_fitness",
            rule=DB,
            N=30,
            k=8,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=Float64[0.4],
            selection_strength=0.01,
            fitness_map=LinearFitness,
            payoff_scale=CumulativePayoff,
            num_networks=1,
            repeats_per_network=1,
            max_steps=100,
            swaps_per_edge=3,
            bootstrap_samples=10,
        )
        @test validate_experiment(linear_type_ii) === nothing
        @test isapprox(fitness_value(-16.8, linear_type_ii), 0.822; atol=1e-15)

        invalid_linear_type_ii = make_experiment(
            id=9,
            name="test_invalid_linear_fitness",
            rule=DB,
            N=30,
            k=8,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=Float64[0.4],
            selection_strength=0.06,
            fitness_map=LinearFitness,
            payoff_scale=CumulativePayoff,
            num_networks=1,
            repeats_per_network=1,
            max_steps=100,
            swaps_per_edge=3,
            bootstrap_samples=10,
        )
        @test_throws ErrorException validate_experiment(invalid_linear_type_ii)

        wilson_zero = wilson_interval(0, 100)
        @test isapprox(wilson_zero[1], 0.0; atol=1e-15)
        @test isapprox(wilson_zero[2], 0.03699349820698568; atol=1e-14)

        three_root = make_experiment(
            id=2,
            name="test_three_root",
            rule=DB,
            N=30,
            k=10,
            T=THREE_ROOT_T,
            S=THREE_ROOT_S,
            lambdas=Float64[0.10],
            num_networks=1,
            repeats_per_network=1,
            max_steps=100_000,
            swaps_per_edge=3,
            bootstrap_samples=10,
        )
        roots_three = theoretical_roots(three_root)
        @test length(roots_three) == 3
        @test isapprox(roots_three[1], 0.246026286; atol=2e-9)
        @test isapprox(roots_three[2], 0.866034635; atol=2e-9)
        @test isapprox(roots_three[3], 2.198465395; atol=2e-9)

        tiny_graph = RegularGraph(Int[1], Int[2], [Int[2], Int[1]])
        edge_states = Int[1]
        update_environment!(
            MersenneTwister(1), edge_states, tiny_graph, Int[1, 1], rates
        )
        @test edge_states[1] == 2
        update_environment!(
            MersenneTwister(1), edge_states, tiny_graph, Int[0, 0], rates
        )
        @test edge_states[1] == 1

        cycle_graph = build_graph_from_edges(
            Tuple{Int, Int}[(1, 2), (2, 3), (3, 4), (1, 4)],
            4,
        )
        post_experiment = make_experiment(
            id=30,
            name="test_post_chronology",
            rule=DB,
            N=4,
            k=2,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=Float64[1.0],
            selection_strength=0.0,
            timing=PostReplacement,
            num_networks=1,
            repeats_per_network=1,
            max_steps=10,
            swaps_per_edge=1,
            bootstrap_samples=0,
        )
        frozen_mixed_rates = MixedRates(zeros(4), zeros(4))
        post_strategies = Int[0, 1, 0, 1]
        post_edge_states = fill(2, 4)
        population_step!(
            MersenneTwister(42),
            cycle_graph,
            post_strategies,
            post_edge_states,
            zeros(4),
            post_experiment,
            frozen_mixed_rates,
        )
        @test sum(post_strategies) in (1, 3)
        for edge_index in eachindex(cycle_graph.edge_u)
            cooperators = (
                post_strategies[cycle_graph.edge_u[edge_index]] +
                post_strategies[cycle_graph.edge_v[edge_index]]
            )
            expected_state = cooperators == 2 ? 3 : cooperators == 0 ? 1 : 2
            @test post_edge_states[edge_index] == expected_state
        end

        pre_experiment = make_experiment(
            id=31,
            name="test_pre_chronology",
            rule=DB,
            N=4,
            k=2,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=Float64[1.0],
            selection_strength=0.0,
            timing=PreReplacement,
            num_networks=1,
            repeats_per_network=1,
            max_steps=10,
            swaps_per_edge=1,
            bootstrap_samples=0,
        )
        pre_strategies = Int[0, 1, 0, 1]
        pre_edge_states = fill(2, 4)
        population_step!(
            MersenneTwister(42),
            cycle_graph,
            pre_strategies,
            pre_edge_states,
            zeros(4),
            pre_experiment,
            frozen_mixed_rates,
        )
        @test all(==(2), pre_edge_states)

        reproducibility_experiment = make_experiment(
            id=3,
            name="test_reproducibility",
            rule=DB,
            N=30,
            k=4,
            T=TYPE_II_T,
            S=TYPE_II_S,
            lambdas=Float64[0.4],
            selection_strength=0.0,
            num_networks=1,
            repeats_per_network=1,
            max_steps=100_000,
            swaps_per_edge=3,
            bootstrap_samples=10,
        )
        reproducibility_rates = mixed_rates(0.4, ones(3), 2 / 3)
        first = run_fixation_trial(
            MersenneTwister(999), graph, reproducibility_experiment,
            reproducibility_rates, :C
        )
        second = run_fixation_trial(
            MersenneTwister(999), graph, reproducibility_experiment,
            reproducibility_rates, :C
        )
        @test first == second

        success_C = 0
        success_D = 0
        neutral_trials = 400
        for trial in 1:neutral_trials
            success_C += run_fixation_trial(
                MersenneTwister(10_000 + trial), graph,
                reproducibility_experiment, reproducibility_rates, :C
            ).fixated_mutant
            success_D += run_fixation_trial(
                MersenneTwister(20_000 + trial), graph,
                reproducibility_experiment, reproducibility_rates, :D
            ).fixated_mutant
        end
        @test abs(success_C / neutral_trials - 1 / 30) < 0.04
        @test abs(success_D / neutral_trials - 1 / 30) < 0.04
    end
    return nothing
end

function print_help()
    println(
        """
followup_fixation_simulation.jl -- graph-parallel reproducible simulator for the environmental-ladder manuscript

Usage:
  julia --threads=auto followup_fixation_simulation.jl --self-test
  julia --threads=4 followup_fixation_simulation.jl --profile=smoke
  julia --threads=8 followup_fixation_simulation.jl --profile=typeii --lambdas=0.03,0.8 --networks=200 --repeats=500
  julia --threads=8 followup_fixation_simulation.jl --profile=main --networks=100 --repeats=200

Profiles:
  smoke       Small end-to-end run using the current Type-II landscape at k=6.
  typeii      Current manuscript Type-II landscape, DB, k=8.
  three       Current manuscript three-root construction, DB, k=10.
  main        Both current main examples (typeii + three).
  rules       Matched DB(k=10)/IM(k=8), plus PC and BD tests.
  nonuniform Current uniform/front-loaded/back-loaded eta profiles.

Main options (all use --key=value syntax):
  --output=PATH                Output directory (default: timestamped data/r1_simulation run).
  --networks=100               Independent randomized regular graphs per point.
  --repeats=200                Trials per graph, invasion direction, and point.
  --selection=0.01             Selection strength (current linear-fitness preset).
  --lambdas=0.03,0.8           Sorted comma-separated bias subset for one profile.
  --fitness-map=linear         linear (current preset) or exponential.
  --payoff-scale=cumulative    cumulative (current preset) or average.
  --omega=0.6666666667         Mixed-edge transition activity.
  --timing=post                post (current Methods; default) or pre (legacy only).
  --environment-sweeps=1       Global environmental sweeps per strategy event.
  --max-steps=5000000          Maximum strategy events per fixation trial.
  --bootstrap=2000             Graph-level bootstrap samples.
  --raw=true                   Save every fixation trial (recommended and default).
  --resume=true                Skip completed point files in an existing output directory.
  --fail-on-timeout=true       Fail after preserving point output if any timeout occurs.
  --base-seed=20260816         Reproducible master seed.
  --dry-run                    Print and archive configuration without simulating.

Use --threads=auto or --threads=8 at Julia startup to enable multiple workers.
Each bias point runs its graphs in parallel; bias points are processed sequentially.
Raw CSV row order can vary by thread schedule, but trial seeds and summaries are stable.
With no arguments, the original full main-profile preset is launched.
Use --help, --self-test, or --dry-run before a long run.
"""
    )
end

function main(args::Vector{String}=ARGS)
    if isempty(args)
        args = [
            "--profile=main",
            "--n=500",
            "--networks=100",
            "--repeats=100",
            "--selection=0.01",
            "--fitness-map=linear",
            "--payoff-scale=cumulative",
            "--omega=0.6666666667",
            "--timing=post",
            "--environment-sweeps=1",
            "--max-steps=5000000",
            "--bootstrap=2000",
            "--raw=true",
            "--output=../data/sim_main",
            "--fail-on-timeout=true",
        ]
    end

    cli_options, flags = parse_cli(args)
    if "help" in flags || "h" in flags
        print_help()
        return nothing
    end
    if "self-test" in flags
        run_self_tests()
        return nothing
    end

    profile = lowercase(get_string(cli_options, "profile", "smoke"))
    experiments = profile_experiments(profile, cli_options)
    for experiment in experiments
        validate_experiment(experiment)
    end
    length(unique(experiment.id for experiment in experiments)) == length(experiments) ||
        error("Experiment ids must be unique.")
    length(unique(experiment.name for experiment in experiments)) == length(experiments) ||
        error("Experiment names must be unique.")

    output_dir = abspath(get_string(
        cli_options,
        "output",
        default_output_directory(profile),
    ))
    options = RunOptions(
        profile,
        output_dir,
        parse(UInt64, get_string(cli_options, "base-seed", "20260816")),
        get_bool(cli_options, "raw", true),
        get_bool(cli_options, "resume", false),
        get_bool(cli_options, "fail-on-timeout", true),
        "dry-run" in flags || get_bool(cli_options, "dry-run", false),
    )

    println("Julia threads available: $(nthreads())")
    nthreads() == 1 && println("Tip: restart with julia --threads=auto followup_fixation_simulation.jl for parallel graph runs.")
    print_experiment_summary(experiments)
    println("Output directory: $(options.output_dir)")
    write_configuration(experiments, options, args)
    options.dry_run && return nothing

    tasks = PointTask[]
    for experiment in experiments
        for (lambda_index, lambda) in enumerate(experiment.lambdas)
            push!(tasks, PointTask(experiment, lambda_index, lambda))
        end
    end

    print_lock = ReentrantLock()
    for task in tasks
        run_point(task, options, print_lock)
    end

    summary_path = combine_point_summaries(tasks, options.output_dir)
    println("All points complete. Combined summary: $summary_path")
    return nothing
end


# ============================================================================
# One-file precision rerun for five-lambda figures. No external source required.
# The R1 simulator above is unchanged except that its standalone entry point
# is replaced by the batch entry point below.
# ============================================================================

struct FiveLambdaGroup
    name::String
    profile::String
    lambdas::Vector{Float64}
    selection::Float64
    omega::Float64
    networks::Int
    repeats::Int
    seed::UInt64
end

function five_lambda_groups()
    # Predeclared criterion: rerun every point whose existing graph-bootstrap
    # 95% interval includes zero in the complete five-lambda FigS1/FigS2 grids.
    # This selection includes old and R4 points; none is selected by a desired
    # sign. Keep prior estimates for independent-replicate analysis.
    return FiveLambdaGroup[
        FiveLambdaGroup("S1_delta0001_k8_precision", "typeii",
            Float64[0.02, 0.08, 0.410350114, 1.10], 0.001, 2 / 3, 200, 500, 20261111),
        FiveLambdaGroup("S1_delta0001_k10_precision", "three",
            Float64[0.10, 0.32, 0.466761506, 1.423378360, 3.00],
            0.001, 2 / 3, 200, 500, 20261111),
        FiveLambdaGroup("S1_delta0003_k8_precision", "typeii",
            Float64[0.08, 1.10], 0.003, 2 / 3, 200, 500, 20261111),
        FiveLambdaGroup("S1_delta0003_k10_precision", "three",
            Float64[0.32, 1.423378360, 3.00],
            0.003, 2 / 3, 200, 500, 20261111),
        FiveLambdaGroup("S2_omega02_k8_precision", "typeii",
            Float64[0.02], 0.01, 0.2, 200, 500, 20261111),
        FiveLambdaGroup("S2_omega02_k10_precision", "three",
            Float64[0.32, 0.466761506], 0.01, 0.2, 200, 500, 20261111),
        FiveLambdaGroup("S2_omega09_k10_precision", "three",
            Float64[0.32, 0.466761506], 0.01, 0.9, 200, 500, 20261111),
    ]
end

function five_lambda_args(group::FiveLambdaGroup, output::String; smoke::Bool=false)
    networks = smoke ? 2 : group.networks
    repeats = smoke ? 2 : group.repeats
    bootstrap = smoke ? 100 : 2_000
    return String[
        "--profile=$(group.profile)", "--n=500",
        "--lambdas=$(join(string.(group.lambdas), ','))",
        "--selection=$(group.selection)", "--omega=$(group.omega)",
        "--networks=$networks", "--repeats=$repeats",
        "--fitness-map=linear", "--payoff-scale=cumulative",
        "--timing=post", "--environment-sweeps=1",
        "--swaps-per-edge=20", "--max-steps=5000000",
        "--bootstrap=$bootstrap", "--raw=true",
        "--base-seed=$(group.seed)", "--fail-on-timeout=true",
        "--resume=true", "--output=$output",
    ]
end

function five_lambda_manifest(groups::Vector{FiveLambdaGroup}; smoke::Bool=false)
    lines = String[
        "schema_version=1",
        "purpose=independent precision rerun of 19 predeclared zero-crossing points",
        "smoke=$smoke",
        "code_sha256=$(bytes2hex(sha256(read(@__FILE__))))",
        "julia_version=$(VERSION)",
    ]
    for group in groups
        args = five_lambda_args(group, group.name; smoke=smoke)
        push!(lines, "group=$(group.name)|$(join(args, '|'))")
    end
    return join(lines, "\n") * "\n"
end

function five_lambda_output_root(smoke::Bool)
    suffix = smoke ? "r5_uncertain_smoke" : "r5_uncertain"
    return joinpath(@__DIR__, "runs", suffix)
end

function ensure_five_lambda_manifest(root::String, expected::String)
    manifest = joinpath(root, "r5_plan_manifest.txt")
    if isfile(manifest)
        read(manifest, String) == expected ||
            error("Existing output manifest differs from this source or plan: $root")
        println("Resuming existing batch in $root")
    else
        isdir(root) && !isempty(readdir(root)) &&
            error("Output root is nonempty without an R5 manifest: $root")
        mkpath(root)
        open(manifest, "w") do io
            write(io, expected)
        end
    end
    return nothing
end

function combine_five_lambda_summaries(groups::Vector{FiveLambdaGroup}, root::String)
    output = joinpath(root, "summary_all.csv")
    temporary = output * ".tmp"
    open(temporary, "w") do io
        println(io, "r5_group," * POINT_SUMMARY_HEADER)
        for group in groups
            path = joinpath(root, group.name, "summary.csv")
            isfile(path) || error("Missing group summary: $path")
            lines = readlines(path)
            length(lines) == length(group.lambdas) + 1 ||
                error("Incomplete group summary: $path")
            lines[1] == POINT_SUMMARY_HEADER || error("Unexpected summary header: $path")
            for line in lines[2:end]
                println(io, group.name * "," * line)
            end
        end
    end
    mv(temporary, output; force=true)
    println("Combined summary: $output")
    return output
end

function run_five_lambda_batch(args::Vector{String}=ARGS)
    allowed = Set(["--check", "--smoke-test"])
    all(arg in allowed for arg in args) ||
        error("Unknown arguments. Run with no arguments for the full batch, --check for a plan preview, or --smoke-test for a tiny test.")
    smoke = "--smoke-test" in args
    check = "--check" in args
    smoke && check && error("Use --check and --smoke-test separately.")
    groups = five_lambda_groups()
    root = five_lambda_output_root(smoke)
    total_points = sum(length(group.lambdas) for group in groups)
    records = sum(2 * length(group.lambdas) *
        (smoke ? 2 : group.networks) * (smoke ? 2 : group.repeats) for group in groups)
    println("One-file uncertainty rerun; Julia threads=$(nthreads())")
    println("Output root: $root")
    for group in groups
        println("  $(group.name): delta=$(group.selection), omega=$(group.omega), " *
                "lambda=$(join(group.lambdas, ','))")
        options, _ = parse_cli(five_lambda_args(group, joinpath(root, group.name); smoke=smoke))
        experiments = profile_experiments(group.profile, options)
        length(experiments) == 1 || error("One experiment per group is required")
        validate_experiment(only(experiments))
    end
    println("Total: $total_points parameter points; $records trial records across both directions")
    if check
        println("Check complete. No simulation output was written.")
        return nothing
    end
    nthreads() > 1 || error("Run with julia --threads=8 supplement_precision_simulation.jl to enable parallel graph workers.")
    ensure_five_lambda_manifest(root, five_lambda_manifest(groups; smoke=smoke))
    for group in groups
        println("\n=== $(group.name) ===")
        main(five_lambda_args(group, joinpath(root, group.name); smoke=smoke))
    end
    combine_five_lambda_summaries(groups, root)
    println("All 19 independent precision reruns are complete.")
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    run_five_lambda_batch()
end
