### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 75ac1904-b7cc-4635-b6e6-0f1b6886a078
using Pkg

# ╔═╡ 36ad6396-f4ca-482c-b048-effe38205596
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 2f0538d5-4beb-4f17-8d1e-06a9f979a729
begin
	# Classical fits for comparison
	using GLM

	# Reproducible simulated data
	using StableRNGs

	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 764fdd65-8d0f-4671-924d-1ccccf628dbe
md"## See chapter 14 in Regression and Other Stories.

###### This notebook covers sections 14.1 to 14.3. Notebook 14.02 covers sections 14.4 to 14.6."

# ╔═╡ 5b80b786-9cf5-44d8-bd0f-64e488c98555
md" ###### Widen the notebook."

# ╔═╡ afe8f791-6c61-480f-b68e-dee8f8eb6fd9
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 2000px;
    	padding-left: max(160px, 10%);
    	padding-right: max(160px, 10%);
	}
</style>
"""

# ╔═╡ b0eb4b00-89a5-4f36-bcf7-8ad9bc7ab038
md" ###### All fits use one Stan model for logistic regression with rstanarm's default weakly informative priors (normal(0, 2.5) for the intercept at the means of the predictors, normal(0, 2.5/sd(xₖ)) for the coefficients), unless other priors are given. `fit_logit` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ 898b4e2b-05e5-4259-a1af-aa6d84ed715e
stan13_logit = "
data {
	int<lower=1> N;
	int<lower=0> K;
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
	vector[K] beta_mu;               // prior means of the coefficients
	vector<lower=0>[K] beta_sd;      // prior sds of the coefficients
}
transformed data {
	vector[K] mx;
	for (k in 1:K) mx[k] = mean(col(X, k));
}
parameters {
	real alpha;
	vector[K] beta;
}
model {
	// rstanarm's default prior: normal(0, 2.5) on the intercept at the means of the predictors
	target += normal_lpdf(alpha + dot_product(mx, beta) | 0, 2.5);
	beta ~ normal(beta_mu, beta_sd);
	y ~ bernoulli_logit(alpha + X * beta);
}";

# ╔═╡ 728b1688-e539-4336-bb91-19b679be5043
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ 61e8d470-975c-4f81-8c4b-61c4cc076731
function fit_logit(df, y::Symbol, xs::Vector{Symbol}; beta_mu=nothing, beta_sd=nothing, seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	K = size(X, 2)
	# rstanarm's default prior for the coefficients: normal(0, 2.5 / sd(x))
	mu = isnothing(beta_mu) ? zeros(K) : fill(Float64(beta_mu), K)
	sd = isnothing(beta_sd) ? 2.5 ./ vec(std(X; dims=1)) : fill(Float64(beta_sd), K)
	data = (N=size(X, 1), K=K, X=X, y=Int.(df[:, y]), beta_mu=mu, beta_sd=sd)
	post = posterior_df(stan(m13_logit, Sample(); data, seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs)]
	# draws × observations: the linear predictor and the log likelihood, log Pr(yᵢ | θ)
	eta = post.Intercept .+ (K == 0 ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	log_lik = ifelse.(data.y' .== 1, -log1p.(exp.(-eta)), -log1p.(exp.(eta)))
	(post = post[:, pars], ms = model_summary(post, pars), eta = eta, log_lik = log_lik)
end

# ╔═╡ cfc7a2df-5939-4ace-945a-027ff81ccdea
logit(p) = log(p / (1 - p))

# ╔═╡ 125df5ac-9144-46e0-9d20-6a7a9ff6c426
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ b01ae797-b09d-422d-acfd-afcf0469dc3a
jitter_binary(y; jitt=0.05) = [v == 0 ? rand(Uniform(0, jitt)) : rand(Uniform(1 - jitt, 1)) for v in y]

# ╔═╡ 4d3de7b5-5da3-4331-a1b1-f3564656be46
function loo_summary(fit)
	elpd, loos, ks = psisloo(fit.log_lik)
	n = length(loos)
	(elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = sum(lppd(fit.log_lik)) - elpd, pareto_k = pk_qualify(ks), loos = loos)
end

# ╔═╡ 9e31eeeb-d2b9-4d99-8ee1-59e33210c788
md" ###### `compare_loos(a, b)`: the difference in elpd_loo of model b over model a, with its standard error (positive favours b)."

# ╔═╡ 0eec01cd-99e1-4dcf-ace4-39409522dd09
compare_loos(a, b) = (elpd_diff = sum(b.loos .- a.loos), se = sqrt(length(a.loos) * var(b.loos .- a.loos)))

# ╔═╡ 5184ac03-a7d8-4ab1-a81d-872a95716e0a
coefs(fit) = (; (Symbol(p) => median(fit.post[:, p]) for p in names(fit.post))...)

# ╔═╡ 5af54130-510d-4970-91a1-016ac678b79f
md" ### 14.1 Graphing logistic regression and binary data.

###### 50 points simulated from Pr(y = 1) = logit⁻¹(2 + 3x), with x normal around −a/b. The simulated values differ from the book's, so the fitted coefficients do too."

# ╔═╡ bea09a35-295f-47f0-80ce-45b9bef4b64a
sim_1 = let
	rng = StableRNG(14)
	a, b, n = 2, 3, 50
	x = rand(rng, Normal(-a / b, 4 / b), n)
	y = [rand(rng) < invlogit(a + b * xᵢ) ? 1 : 0 for xᵢ in x]
	DataFrame(x = x, y = y)
end;

# ╔═╡ 3728d8d5-37e6-49ac-bf0d-35eaa8e9531a
sim_fit_1 = fit_logit(sim_1, :y, [:x]; seed=1);

# ╔═╡ 815953b0-1051-4aa6-8f73-30fc9ccf992e
sim_fit_1.ms

# ╔═╡ cdbee0c3-dca9-45ec-96ff-790e52e9ab64
md" ###### Figure 14.1: (a) the data with the true and fitted curves; (b) the data with averages of y and x in five bins with equal numbers of points."

# ╔═╡ ea7fb9b8-6c72-421e-a8ca-50011226ac11
let
	a, b = coefs(sim_fit_1)
	x = LinRange(minimum(sim_1.x) - 0.2, maximum(sim_1.x) + 0.2, 100)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="x", ylabel="y", title="Data and true and fitted curves")
	scatter!(ax1, sim_1.x, sim_1.y; color=:black, markersize=6)
	lines!(ax1, x, invlogit.(2 .+ 3 .* x); color=:grey, linestyle=:dash, label="true: invlogit(2 + 3x)")
	lines!(ax1, x, invlogit.(a .+ b .* x); color=:black,
		label="fitted: invlogit($(round(a; digits=1)) + $(round(b; digits=1))x)")
	axislegend(ax1; position=:rb)
	ax2 = Axis(f[1, 2]; xlabel="x", ylabel="y", title="Data and binned averages")
	scatter!(ax2, sim_1.x, sim_1.y; color=:grey, markersize=6)
	s = sortperm(sim_1.x)
	bins = [s[i:min(i + 9, end)] for i in 1:10:length(s)]
	scatter!(ax2, [mean(sim_1.x[i]) for i in bins], [mean(sim_1.y[i]) for i in bins]; color=:darkred, markersize=12)
	f
end

# ╔═╡ 1da4c26e-1c7e-4313-91a2-e83d5ffb9507
md" ###### 100 points simulated from Pr(y = 1) = logit⁻¹(2 + 3x₁ + 4x₂):"

# ╔═╡ c082d8aa-fb84-47bf-a14b-09afe51484fe
sim_2 = let
	rng = StableRNG(142)
	n = 100
	x1 = rand(rng, Normal(0, 0.4), n)
	x2 = rand(rng, Normal(-0.5, 0.4), n)
	y = [rand(rng) < invlogit(2 + 3 * x1[i] + 4 * x2[i]) ? 1 : 0 for i in 1:n]
	DataFrame(x1 = x1, x2 = x2, y = y)
end;

# ╔═╡ f1fbff0b-67dd-4976-93e0-591a47568a13
sim_fit_2 = fit_logit(sim_2, :y, [:x1, :x2]; seed=2);

# ╔═╡ d20f1b9b-52dc-4c71-83f3-36b57a7728b2
sim_fit_2.ms

# ╔═╡ 39e15bc2-ce56-4cba-acc5-5bd737a495f3
md" ###### Figure 14.2: open circles for y = 1, solid circles for y = 0, and the lines where the fitted Pr(y = 1) is 0.1, 0.5 and 0.9, that is a + b₁x₁ + b₂x₂ = logit(p)."

# ╔═╡ be78051e-6a8f-4b78-9f23-46951e51963a
let
	a, b1, b2 = coefs(sim_fit_2)
	f = Figure(; size=(700, 600))
	ax = Axis(f[1, 1]; xlabel="x1", ylabel="x2", title="Data and 10%, 50%, 90% discrimination lines")
	one = sim_2.y .== 1
	scatter!(ax, sim_2.x1[one], sim_2.x2[one]; color=:white, strokecolor=:black, strokewidth=1)
	scatter!(ax, sim_2.x1[.!one], sim_2.x2[.!one]; color=:black)
	x1 = LinRange(extrema(sim_2.x1)..., 10)
	for (p, style) in ((0.1, :dot), (0.5, :solid), (0.9, :dot))
		lines!(ax, x1, (logit(p) - a) / b2 .- (b1 / b2) .* x1; color=:black, linestyle=style)
	end
	ylims!(ax, extrema(sim_2.x2) .+ (-0.1, 0.1))
	f
end

# ╔═╡ b3e83432-6828-4a12-9639-c2ce0fe643fb
md" ### 14.2 Logistic regression with interactions.

###### The well-switching data of section 13.7, with the interaction of distance and arsenic:"

# ╔═╡ 17407072-0849-4c02-8e88-9409ec735af7
wells = let
	w = CSV.read(ros_datadir("Arsenic", "wells.csv"), DataFrame)
	# centered inputs, and their products for the interactions
	w.c_dist100 = w.dist100 .- mean(w.dist100)
	w.c_arsenic = w.arsenic .- mean(w.arsenic)
	w.c_educ4 = w.educ4 .- mean(w.educ4)
	w.log_arsenic = log.(w.arsenic)
	w.c_log_arsenic = w.log_arsenic .- mean(w.log_arsenic)
	w.dist100_arsenic = w.dist100 .* w.arsenic
	w.c_dist100_c_arsenic = w.c_dist100 .* w.c_arsenic
	w.c_dist100_c_educ4 = w.c_dist100 .* w.c_educ4
	w.c_arsenic_c_educ4 = w.c_arsenic .* w.c_educ4
	w.c_log_arsenic_c_educ4 = w.c_log_arsenic .* w.c_educ4
	w
end;

# ╔═╡ 38345180-7c57-438e-a0ff-f6e34f459298
md" ###### Interactions enter `fit_logit` as product columns, so `dist100_arsenic` is dist100 × arsenic."

# ╔═╡ fd21b851-457d-45df-b9ea-141ea2ab6019
fit_4 = fit_logit(wells, :switch, [:dist100, :arsenic, :dist100_arsenic]);

# ╔═╡ a34caff1-ad1b-4042-8bd1-e7d20aa0d326
fit_4.ms

# ╔═╡ 873f34eb-8c5b-4669-9196-eaafa0bb5e8d
md" ###### Interpreting the coefficients at the means of the inputs, and dividing by 4 for the change on the probability scale:"

# ╔═╡ 4178f9fa-4e9e-4e8b-abcc-b0f306da0933
let
	b = coefs(fit_4)
	d̄, ā = mean(wells.dist100), mean(wells.arsenic)
	dist_coef = b.dist100 + b.dist100_arsenic * ā
	arsenic_coef = b.arsenic + b.dist100_arsenic * d̄
	(mean_dist100 = d̄, mean_arsenic = ā, pr_at_zero = invlogit(b.Intercept),
		pr_at_means = invlogit(b.Intercept + b.dist100 * d̄ + b.arsenic * ā + b.dist100_arsenic * d̄ * ā),
		dist100_at_mean_arsenic = dist_coef, divided_by_4 = dist_coef / 4,
		arsenic_at_mean_dist100 = arsenic_coef, arsenic_divided_by_4 = arsenic_coef / 4)
end

# ╔═╡ 293a68f7-85e9-457a-a21e-2eb7e3c8f28b
md" ###### With centered inputs the main effects are the coefficients at the means of the other input, and logit⁻¹ of the intercept is the probability at the means:"

# ╔═╡ ac88acec-2272-4e45-827e-897ee291c936
fit_5 = fit_logit(wells, :switch, [:c_dist100, :c_arsenic, :c_dist100_c_arsenic]);

# ╔═╡ e3df59bb-ce16-484b-ba2f-db64340fdb5d
fit_5.ms

# ╔═╡ 0e1933de-5a26-4c67-b8bc-50206477ae2b
invlogit(coefs(fit_5).Intercept)

# ╔═╡ 9ae53b25-d718-46cf-81e1-6fe0939cf727
md" ###### LOO for the model with the interaction, and its comparison with the model without it (fit_3 in section 13.7):"

# ╔═╡ 59490d2f-22dd-4260-b957-9fe8f3bc197c
fit_3 = fit_logit(wells, :switch, [:dist100, :arsenic]);

# ╔═╡ f8348050-028d-4c2a-af88-15668cec2477
loo_3, loo_4 = loo_summary(fit_3), loo_summary(fit_4);

# ╔═╡ 1a0b54d1-6bae-47b6-821e-eef95e880c3d
(elpd_loo_4 = loo_4.elpd_loo, se = loo_4.se, compare_3_4 = compare_loos(loo_3, loo_4))

# ╔═╡ fa5b9a9f-1c09-4186-be7a-f3e31f7788c9
md" ###### Figure 14.3: the fitted probability of switching for the model with the interaction, against each input, with the other one at two values."

# ╔═╡ ffd18a08-8c99-4c60-9f4d-3b338f322a68
let
	b = coefs(fit_4)
	pr(d100, as) = invlogit(b.Intercept + b.dist100 * d100 + b.arsenic * as + b.dist100_arsenic * d100 * as)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Distance (in meters) to nearest safe well", ylabel="Pr (switching)")
	scatter!(ax1, wells.dist, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0, maximum(wells.dist), 100)
	for As in [0.5, 1.0]
		lines!(ax1, x, pr.(x ./ 100, As); linewidth=2, label="if As = $As")
	end
	axislegend(ax1; position=:rt)
	ax2 = Axis(f[1, 2]; xlabel="Arsenic concentration in well water", ylabel="Pr (switching)")
	scatter!(ax2, wells.arsenic, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0, maximum(wells.arsenic), 100)
	for d in [0, 50]
		lines!(ax2, x, pr.(d / 100, x); linewidth=2, label="if dist = $d")
	end
	axislegend(ax2; position=:rb)
	f
end

# ╔═╡ fe7c05db-a19a-4ad8-adda-233ecdccdaee
md" ###### Adding education (in units of 4 years) and membership of a community association:"

# ╔═╡ dedc7670-de89-4f38-9034-c1111263ac14
fit_6 = fit_logit(wells, :switch, [:dist100, :arsenic, :educ4, :assoc]);

# ╔═╡ 6c662db1-4d89-40b2-9589-a0692692ab81
fit_6.ms

# ╔═╡ 0ef97e41-e890-406d-b4ae-ef0bf63fc075
md" ###### The association coefficient is small and uncertain, so it is left out:"

# ╔═╡ 39ac6641-8529-4905-9c85-fe810b4cf194
fit_7 = fit_logit(wells, :switch, [:dist100, :arsenic, :educ4]);

# ╔═╡ 7ce34bcf-e236-44b3-a7f7-d1304376cccd
fit_7.ms

# ╔═╡ 44357e3b-aac4-40ed-9136-f59c706ebff1
loo_7 = loo_summary(fit_7);

# ╔═╡ 909901b6-afb7-42da-9ff1-16f015b31411
compare_loos(loo_4, loo_7)

# ╔═╡ dba1d940-82e6-49e1-932f-bcc76a6d6c79
md" ###### Interactions of centered education with centered distance and arsenic, as in the book's table (education itself not centered):"

# ╔═╡ bfb1c0ed-ec6a-4afb-aaf1-6df42e65fa36
fit_8a = fit_logit(wells, :switch, [:c_dist100, :c_arsenic, :educ4, :c_dist100_c_educ4, :c_arsenic_c_educ4]);

# ╔═╡ 35ca3abb-8ecc-4b6a-b483-cb68b68a4780
fit_8a.ms

# ╔═╡ 686e4ab6-4ecb-40d1-bca4-117430e643a9
loo_8a = loo_summary(fit_8a);

# ╔═╡ 5a19a538-cab3-4f05-b339-531c10511cc8
md" ###### Compared with fit_4, the model with distance, arsenic and their interaction but without education:"

# ╔═╡ 5ddc02a0-06f5-49db-b4f4-ab2fe009e2c7
compare_loos(loo_4, loo_8a)

# ╔═╡ 92953e2d-f1e6-4a40-a7d7-41e92e5e4e43
md" ### 14.3 Predictive simulation.

###### Switching on distance only (fit_1 in section 13.7):"

# ╔═╡ b54dc23f-89e6-48cf-a3c1-0ed2490dd005
fit_1 = fit_logit(wells, :switch, [:dist100]);

# ╔═╡ 7246d38c-595e-4e96-8c4b-67913b245831
fit_1.ms

# ╔═╡ 421de27a-8c70-4694-b8d2-aab0f1ef3c1c
md" ###### Figure 14.4: (a) the draws of β₀ and β₁; (b) the data with 20 curves from the draws (grey) and the curve at the posterior means (black)."

# ╔═╡ 11c91f0d-f5ef-490a-aa57-762e47e0eb00
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="β₀", ylabel="β₁")
	scatter!(ax1, fit_1.post.Intercept, fit_1.post.dist100; markersize=3, color=(:black, 0.4))
	ax2 = Axis(f[1, 2]; xlabel="Distance (in 100 meters) to nearest safe well", ylabel="Pr (switching)")
	scatter!(ax2, wells.dist100, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0, maximum(wells.dist100), 100)
	for s in 1:20
		lines!(ax2, x, invlogit.(fit_1.post.Intercept[s] .+ fit_1.post.dist100[s] .* x); color=:grey, linewidth=0.5)
	end
	lines!(ax2, x, invlogit.(mean(fit_1.post.Intercept) .+ mean(fit_1.post.dist100) .* x); color=:black, linewidth=2)
	f
end

# ╔═╡ ab7acee8-71ce-4a95-a895-4834a477c10f
md" ###### Figure 14.5: predictions for 10 new households, here with the distances of the first 10 households in the data. Each row is one draw of (β₀, β₁) with one simulated outcome per household; the bottom row holds the means."

# ╔═╡ 9effa9cb-bb09-45c9-ad64-d73318cc39b9
y_new = let
	rng = StableRNG(145)
	x_new = wells.dist100[1:10]
	p_new = invlogit.(fit_1.post.Intercept .+ fit_1.post.dist100 .* x_new')
	Int.(rand(rng, size(p_new)...) .< p_new)
end;

# ╔═╡ 0bf50eb4-8714-4537-abe0-ac005378eacf
let
	df = DataFrame(sim = string.(1:size(y_new, 1)), β₀ = round.(fit_1.post.Intercept; digits=2),
		β₁ = round.(fit_1.post.dist100; digits=2))
	for i in 1:10
		df[!, "y$i"] = string.(y_new[:, i])
	end
	means = ["mean"; round(mean(fit_1.post.Intercept); digits=2); round(mean(fit_1.post.dist100); digits=2);
		string.(round.(vec(mean(y_new; dims=1)); digits=2))]
	vcat(first(df, 3), DataFrame(permutedims(means), names(df)))
end

# ╔═╡ 070bea0c-8416-4940-a492-2b4cb048cd69
md" ###### The same predictions through the latent-data formulation: add logistic errors to the linear predictor and set y = 1 where the result is positive. The means agree with the binomial simulation up to simulation noise."

# ╔═╡ 48b07778-de6f-42cb-883a-e8eb11274b30
let
	rng = StableRNG(146)
	x_new = wells.dist100[1:10]
	z_new = fit_1.post.Intercept .+ fit_1.post.dist100 .* x_new' .+ logit.(rand(rng, length(fit_1.post.Intercept), 10))
	(latent = round.(vec(mean(z_new .> 0; dims=1)); digits=2), binomial = round.(vec(mean(y_new; dims=1)); digits=2))
end

# ╔═╡ Cell order:
# ╠═75ac1904-b7cc-4635-b6e6-0f1b6886a078
# ╠═36ad6396-f4ca-482c-b048-effe38205596
# ╠═2f0538d5-4beb-4f17-8d1e-06a9f979a729
# ╟─764fdd65-8d0f-4671-924d-1ccccf628dbe
# ╟─5b80b786-9cf5-44d8-bd0f-64e488c98555
# ╟─afe8f791-6c61-480f-b68e-dee8f8eb6fd9
# ╟─b0eb4b00-89a5-4f36-bcf7-8ad9bc7ab038
# ╠═898b4e2b-05e5-4259-a1af-aa6d84ed715e
# ╠═728b1688-e539-4336-bb91-19b679be5043
# ╠═61e8d470-975c-4f81-8c4b-61c4cc076731
# ╠═cfc7a2df-5939-4ace-945a-027ff81ccdea
# ╠═125df5ac-9144-46e0-9d20-6a7a9ff6c426
# ╠═b01ae797-b09d-422d-acfd-afcf0469dc3a
# ╠═4d3de7b5-5da3-4331-a1b1-f3564656be46
# ╟─9e31eeeb-d2b9-4d99-8ee1-59e33210c788
# ╠═0eec01cd-99e1-4dcf-ace4-39409522dd09
# ╠═5184ac03-a7d8-4ab1-a81d-872a95716e0a
# ╟─5af54130-510d-4970-91a1-016ac678b79f
# ╠═bea09a35-295f-47f0-80ce-45b9bef4b64a
# ╠═3728d8d5-37e6-49ac-bf0d-35eaa8e9531a
# ╠═815953b0-1051-4aa6-8f73-30fc9ccf992e
# ╟─cdbee0c3-dca9-45ec-96ff-790e52e9ab64
# ╠═ea7fb9b8-6c72-421e-a8ca-50011226ac11
# ╟─1da4c26e-1c7e-4313-91a2-e83d5ffb9507
# ╠═c082d8aa-fb84-47bf-a14b-09afe51484fe
# ╠═f1fbff0b-67dd-4976-93e0-591a47568a13
# ╠═d20f1b9b-52dc-4c71-83f3-36b57a7728b2
# ╟─39e15bc2-ce56-4cba-acc5-5bd737a495f3
# ╠═be78051e-6a8f-4b78-9f23-46951e51963a
# ╟─b3e83432-6828-4a12-9639-c2ce0fe643fb
# ╠═17407072-0849-4c02-8e88-9409ec735af7
# ╟─38345180-7c57-438e-a0ff-f6e34f459298
# ╠═fd21b851-457d-45df-b9ea-141ea2ab6019
# ╠═a34caff1-ad1b-4042-8bd1-e7d20aa0d326
# ╟─873f34eb-8c5b-4669-9196-eaafa0bb5e8d
# ╠═4178f9fa-4e9e-4e8b-abcc-b0f306da0933
# ╟─293a68f7-85e9-457a-a21e-2eb7e3c8f28b
# ╠═ac88acec-2272-4e45-827e-897ee291c936
# ╠═e3df59bb-ce16-484b-ba2f-db64340fdb5d
# ╠═0e1933de-5a26-4c67-b8bc-50206477ae2b
# ╟─9ae53b25-d718-46cf-81e1-6fe0939cf727
# ╠═59490d2f-22dd-4260-b957-9fe8f3bc197c
# ╠═f8348050-028d-4c2a-af88-15668cec2477
# ╠═1a0b54d1-6bae-47b6-821e-eef95e880c3d
# ╟─fa5b9a9f-1c09-4186-be7a-f3e31f7788c9
# ╠═ffd18a08-8c99-4c60-9f4d-3b338f322a68
# ╟─fe7c05db-a19a-4ad8-adda-233ecdccdaee
# ╠═dedc7670-de89-4f38-9034-c1111263ac14
# ╠═6c662db1-4d89-40b2-9589-a0692692ab81
# ╟─0ef97e41-e890-406d-b4ae-ef0bf63fc075
# ╠═39ac6641-8529-4905-9c85-fe810b4cf194
# ╠═7ce34bcf-e236-44b3-a7f7-d1304376cccd
# ╠═44357e3b-aac4-40ed-9136-f59c706ebff1
# ╠═909901b6-afb7-42da-9ff1-16f015b31411
# ╟─dba1d940-82e6-49e1-932f-bcc76a6d6c79
# ╠═bfb1c0ed-ec6a-4afb-aaf1-6df42e65fa36
# ╠═35ca3abb-8ecc-4b6a-b483-cb68b68a4780
# ╠═686e4ab6-4ecb-40d1-bca4-117430e643a9
# ╟─5a19a538-cab3-4f05-b339-531c10511cc8
# ╠═5ddc02a0-06f5-49db-b4f4-ab2fe009e2c7
# ╟─92953e2d-f1e6-4a40-a7d7-41e92e5e4e43
# ╠═b54dc23f-89e6-48cf-a3c1-0ed2490dd005
# ╠═7246d38c-595e-4e96-8c4b-67913b245831
# ╟─421de27a-8c70-4694-b8d2-aab0f1ef3c1c
# ╠═11c91f0d-f5ef-490a-aa57-762e47e0eb00
# ╟─ab7acee8-71ce-4a95-a895-4834a477c10f
# ╠═9effa9cb-bb09-45c9-ad64-d73318cc39b9
# ╠═0bf50eb4-8714-4537-abe0-ac005378eacf
# ╟─070bea0c-8416-4940-a492-2b4cb048cd69
# ╠═48b07778-de6f-42cb-883a-e8eb11274b30
