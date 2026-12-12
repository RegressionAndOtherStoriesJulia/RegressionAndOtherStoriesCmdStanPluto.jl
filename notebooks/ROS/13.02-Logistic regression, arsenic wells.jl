### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c752649e-c826-45d5-8c9d-266b54de6eca
using Pkg

# ╔═╡ 01a6b7b8-7b7f-45b7-8201-fac3c52720a3
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 90ea776a-81d4-4918-ab7b-1a0e73399b5a
begin
	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 379953d2-1230-4402-8677-83119c1e82ec
md"## See chapter 13 in Regression and Other Stories.

###### This notebook covers section 13.7. Notebook 13.01 covers sections 13.1 to 13.6."

# ╔═╡ 37fdce79-55f6-4e1a-a72d-93eff302acaf
md" ###### Widen the notebook."

# ╔═╡ 2a2ed07b-57ad-43e0-95bb-67f36e051d29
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

# ╔═╡ bbdc0eb6-9299-424c-be5d-a460dda60076
md" ###### All fits use one Stan model for logistic regression with rstanarm's default weakly informative priors (normal(0, 2.5) for the intercept at the means of the predictors, normal(0, 2.5/sd(xₖ)) for the coefficients), unless other priors are given. `fit_logit` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ e2a4b36a-817e-422f-a331-908fb8685254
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

# ╔═╡ 19761e42-7de3-47c4-8d35-05f6f3949470
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ 8a1ffd4e-cf96-4c89-9b48-cd2c916bceb5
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

# ╔═╡ ef3fec42-eabc-4418-ab27-3a5a357f65ec
logit(p) = log(p / (1 - p))

# ╔═╡ ee66b773-efa0-4732-af9d-1e169a8e6e69
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ e40c7b80-8e52-44b5-812a-d90e9a8d6915
jitter_binary(y; jitt=0.05) = [v == 0 ? rand(Uniform(0, jitt)) : rand(Uniform(1 - jitt, 1)) for v in y]

# ╔═╡ 83db7a3c-fb18-45b7-a3eb-22274d55d280
function loo_summary(fit)
	elpd, loos, ks = psisloo(fit.log_lik)
	n = length(loos)
	(elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = sum(lppd(fit.log_lik)) - elpd, pareto_k = pk_qualify(ks), loos = loos)
end

# ╔═╡ 3f6d2c05-2a63-4840-8d2e-566c27b363cc
compare_loos(a, b) = (elpd_diff = sum(b .- a), se = sqrt(length(a) * var(b .- a)))

# ╔═╡ 9dbc1047-4c68-4c92-8319-58f21da7b713
md" ### 13.7 Building a logistic regression model: wells in Bangladesh.

###### Figure 13.7: the measured wells in an area of Araihazar, Bangladesh. Grey dots are unsafe wells (arsenic above 0.5, in hundreds of micrograms per liter), black dots safe wells."

# ╔═╡ ae81d8b5-be58-48b1-9b70-83f56fd43103
let
	loc = CSV.read(ros_datadir("Arsenic", "well_locations.csv"), DataFrame)
	x = (loc.x .- mean(loc.x)) ./ 1000
	y = (loc.y .- mean(loc.y)) ./ 1000
	unsafe = loc.arsenic .> 0.5
	f = Figure(; size=(700, 650))
	ax = Axis(f[1, 1]; xlabel="kilometers", ylabel="kilometers", aspect=DataAspect())
	scatter!(ax, x[unsafe], y[unsafe]; markersize=2, color=:grey60)
	scatter!(ax, x[.!unsafe], y[.!unsafe]; markersize=2, color=:black)
	f
end

# ╔═╡ 8cbf9094-17db-4a32-96ca-ac37a0acb314
md" ###### The households with unsafe wells, and whether they switched to another well a few years later:"

# ╔═╡ fb252771-bf5f-49ac-b01d-04a3bbae6221
wells = CSV.read(ros_datadir("Arsenic", "wells.csv"), DataFrame);

# ╔═╡ 8bb1dae0-e439-4465-924b-4d73bbfe6149
describe(wells, :mean, :min, :median, :max)

# ╔═╡ 40f10716-be68-4b5d-a7cd-5a517296af04
md" ###### Switching on distance (meters) to the nearest safe well:"

# ╔═╡ 549bd400-383c-471f-9296-4ad05a61f8df
well_fit_0 = fit_logit(wells, :switch, [:dist]);

# ╔═╡ c2e1dc33-5f4a-4522-af49-bc00db08d1ea
well_fit_0.ms

# ╔═╡ 13228629-db9b-47e7-9ff7-ff3712931117
md" ###### Distance in 100-meter units is easier to read:"

# ╔═╡ 23c8b167-c837-4224-8ac9-55e247b94fe5
well_fit_1 = fit_logit(wells, :switch, [:dist100]);

# ╔═╡ 81cebd3c-8b50-478b-a2e6-5e549f75eaec
well_fit_1.ms

# ╔═╡ b026a88f-26d3-4125-a12f-e6535968d058
md" ###### Figure 13.8: (a) the distances to the nearest safe well; (b) the fitted curve with the jittered data."

# ╔═╡ 5c1e350c-f432-49b3-abc1-7e61047b45b9
let
	a, b = median(well_fit_1.post.Intercept), median(well_fit_1.post.dist100)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Distance (in meters) to nearest safe well")
	hist!(ax1, wells.dist; bins=0:10:350, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	ax2 = Axis(f[1, 2]; xlabel="Distance (in meters) to nearest safe well", ylabel="Pr (switching)")
	scatter!(ax2, wells.dist, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0, maximum(wells.dist), 100)
	lines!(ax2, x, invlogit.(a .+ b .* x ./ 100); color=:darkred, linewidth=2)
	f
end

# ╔═╡ 29b030d2-7a78-4e80-bc8a-6ffa1ab89efb
md" ###### Interpreting the coefficients: the probability of switching right next to a safe well, the slope at the mean distance and with the divide-by-4 rule, and a 95% interval for the coefficient."

# ╔═╡ 4fd6f87a-bbed-4609-a8e6-1348ef752391
let
	a, b = median(well_fit_1.post.Intercept), median(well_fit_1.post.dist100)
	se = mad(well_fit_1.post.dist100)
	x̄ = mean(wells.dist100)
	(pr_at_zero = invlogit(a), mean_dist100 = x̄, slope_at_mean = b * invlogit(a + b * x̄) * (1 - invlogit(a + b * x̄)),
		divide_by_4 = b / 4, interval_95 = (b - 2se, b + 2se))
end

# ╔═╡ 122ffdd4-8b76-4f13-bd72-ebcc5e0ac988
md" ###### The log score of a constant probability of switching, and the LOO log score of the model with distance:"

# ╔═╡ b9a39067-2dac-490f-bd41-c278d4581b20
well_loo_1 = loo_summary(well_fit_1);

# ╔═╡ c3f38710-da24-4e71-ad24-3f2c0bd85e29
let
	p = mean(wells.switch)
	(overall_probability = p, logscore_constant = sum(wells.switch .* log(p) .+ (1 .- wells.switch) .* log(1 - p)),
		elpd_loo_dist = well_loo_1.elpd_loo)
end

# ╔═╡ eacb3327-54c0-4b61-a089-e3127cf0b788
md" ###### Figure 13.9: arsenic levels in the unsafe wells."

# ╔═╡ 3da48167-1df9-4cb5-b837-cdd4ed1e5d13
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Arsenic concentration in well water")
	hist!(ax, wells.arsenic; bins=0.5:0.25:10, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	f
end

# ╔═╡ f3bc4a16-73d9-4ac2-abcc-a805bb4014a7
md" ###### Adding the arsenic level:"

# ╔═╡ 084bad49-8b48-4e62-8c11-ff0073ffff9e
well_fit_3 = fit_logit(wells, :switch, [:dist100, :arsenic]);

# ╔═╡ 1866c3f4-713a-47c9-9e0b-f29d185f50b6
well_fit_3.ms

# ╔═╡ 6dce2599-7b52-4c52-80ff-04075d2ef0ee
md" ###### Divide by 4, and compare the predictors per standard deviation, as distance varies less than arsenic:"

# ╔═╡ b2abc72a-9f1d-49f1-9ea9-2244114f25d4
let
	b_d, b_a = median(well_fit_3.post.dist100), median(well_fit_3.post.arsenic)
	sd_d, sd_a = std(wells.dist100), std(wells.arsenic)
	(dist100_by_4 = b_d / 4, arsenic_by_4 = b_a / 4, sd_dist100 = sd_d, sd_arsenic = sd_a,
		dist100_per_sd = b_d * sd_d, arsenic_per_sd = b_a * sd_a,
		dist100_per_sd_by_4 = b_d * sd_d / 4, arsenic_per_sd_by_4 = b_a * sd_a / 4)
end

# ╔═╡ 7a830541-bbe5-472b-9ac7-53e4636be2f9
md" ###### LOO for the model with arsenic, and the comparison with the model with distance only (a positive difference favours the arsenic model):"

# ╔═╡ 7b299092-50e3-4159-bdad-9c9805b21020
well_loo_3 = loo_summary(well_fit_3);

# ╔═╡ b1e4d13a-2b11-4861-8445-9b77a3b7e1b7
(elpd_loo = well_loo_3.elpd_loo, se = well_loo_3.se, compare = compare_loos(well_loo_1.loos, well_loo_3.loos))

# ╔═╡ 234bce9f-6f46-4531-b15a-da04d0e408b0
md" ###### The distance coefficient changes from −0.62 to −0.90 because wells far from a safe well also tend to have more arsenic.

###### Figure 13.10: the fitted probability of switching against each predictor, with the other one fixed at two values."

# ╔═╡ 7f0d3842-6ce9-48b8-af4f-808fda53295a
let
	a, bd, ba = [median(well_fit_3.post[:, p]) for p in ["Intercept", "dist100", "arsenic"]]
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Distance (in meters) to nearest safe well", ylabel="Pr (switching)")
	scatter!(ax1, wells.dist, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0, maximum(wells.dist), 100)
	for As in [0.5, 1.0]
		lines!(ax1, x, invlogit.(a .+ bd .* x ./ 100 .+ ba * As); linewidth=2, label="if As = $As")
	end
	axislegend(ax1; position=:rt)
	ax2 = Axis(f[1, 2]; xlabel="Arsenic concentration in well water", ylabel="Pr (switching)")
	scatter!(ax2, wells.arsenic, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0.5, maximum(wells.arsenic), 100)
	for d in [0, 50]
		lines!(ax2, x, invlogit.(a .+ bd * d / 100 .+ ba .* x); linewidth=2, label="if dist = $d")
	end
	axislegend(ax2; position=:rb)
	f
end

# ╔═╡ Cell order:
# ╠═c752649e-c826-45d5-8c9d-266b54de6eca
# ╠═01a6b7b8-7b7f-45b7-8201-fac3c52720a3
# ╠═90ea776a-81d4-4918-ab7b-1a0e73399b5a
# ╟─379953d2-1230-4402-8677-83119c1e82ec
# ╟─37fdce79-55f6-4e1a-a72d-93eff302acaf
# ╟─2a2ed07b-57ad-43e0-95bb-67f36e051d29
# ╟─bbdc0eb6-9299-424c-be5d-a460dda60076
# ╠═e2a4b36a-817e-422f-a331-908fb8685254
# ╠═19761e42-7de3-47c4-8d35-05f6f3949470
# ╠═8a1ffd4e-cf96-4c89-9b48-cd2c916bceb5
# ╠═ef3fec42-eabc-4418-ab27-3a5a357f65ec
# ╠═ee66b773-efa0-4732-af9d-1e169a8e6e69
# ╠═e40c7b80-8e52-44b5-812a-d90e9a8d6915
# ╠═83db7a3c-fb18-45b7-a3eb-22274d55d280
# ╠═3f6d2c05-2a63-4840-8d2e-566c27b363cc
# ╟─9dbc1047-4c68-4c92-8319-58f21da7b713
# ╠═ae81d8b5-be58-48b1-9b70-83f56fd43103
# ╟─8cbf9094-17db-4a32-96ca-ac37a0acb314
# ╠═fb252771-bf5f-49ac-b01d-04a3bbae6221
# ╠═8bb1dae0-e439-4465-924b-4d73bbfe6149
# ╟─40f10716-be68-4b5d-a7cd-5a517296af04
# ╠═549bd400-383c-471f-9296-4ad05a61f8df
# ╠═c2e1dc33-5f4a-4522-af49-bc00db08d1ea
# ╟─13228629-db9b-47e7-9ff7-ff3712931117
# ╠═23c8b167-c837-4224-8ac9-55e247b94fe5
# ╠═81cebd3c-8b50-478b-a2e6-5e549f75eaec
# ╟─b026a88f-26d3-4125-a12f-e6535968d058
# ╠═5c1e350c-f432-49b3-abc1-7e61047b45b9
# ╟─29b030d2-7a78-4e80-bc8a-6ffa1ab89efb
# ╠═4fd6f87a-bbed-4609-a8e6-1348ef752391
# ╟─122ffdd4-8b76-4f13-bd72-ebcc5e0ac988
# ╠═b9a39067-2dac-490f-bd41-c278d4581b20
# ╠═c3f38710-da24-4e71-ad24-3f2c0bd85e29
# ╟─eacb3327-54c0-4b61-a089-e3127cf0b788
# ╠═3da48167-1df9-4cb5-b837-cdd4ed1e5d13
# ╟─f3bc4a16-73d9-4ac2-abcc-a805bb4014a7
# ╠═084bad49-8b48-4e62-8c11-ff0073ffff9e
# ╠═1866c3f4-713a-47c9-9e0b-f29d185f50b6
# ╟─6dce2599-7b52-4c52-80ff-04075d2ef0ee
# ╠═b2abc72a-9f1d-49f1-9ea9-2244114f25d4
# ╟─7a830541-bbe5-472b-9ac7-53e4636be2f9
# ╠═7b299092-50e3-4159-bdad-9c9805b21020
# ╠═b1e4d13a-2b11-4861-8445-9b77a3b7e1b7
# ╟─234bce9f-6f46-4531-b15a-da04d0e408b0
# ╠═7f0d3842-6ce9-48b8-af4f-808fda53295a
