### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a0fa3548-c940-4a9b-95d5-399e48923b1d
using Pkg

# ╔═╡ a70a716f-e3c0-4852-ad3a-f60a25dd0dfd
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 83e0fa45-9e66-421d-8737-f1fa2e255d20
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

# ╔═╡ df6c95d3-215e-472b-8d42-1c92bd2ee914
md"## See chapter 15 in Regression and Other Stories.

###### This notebook covers sections 15.1 to 15.3. Notebook 15.02 covers sections 15.4 to 15.6, notebook 15.03 sections 15.7 and 15.8."

# ╔═╡ 4986cdb1-22a5-4692-8897-30cfeb7a73a8
md" ###### Widen the notebook."

# ╔═╡ 0fd60052-4a6c-417c-be4d-a63ac0b039c9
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

# ╔═╡ 75c95114-fb2c-461f-9d8a-9b409e3b20b8
md" ###### Count models use one Stan model for Poisson and negative binomial regression with rstanarm's default priors: normal(0, 2.5) for the intercept at the means of the predictors, normal(0, 2.5/sd(xₖ)) for the coefficients and exponential(1) for the reciprocal dispersion φ. `fit_count` returns the draws, a summary, the linear predictor and log likelihood (draws × observations), and `dist(η, s)`, the outcome distribution for draw s."

# ╔═╡ d17e9a54-231f-472f-871a-22c485866965
stan15_count = "
data {
	int<lower=1> N;
	int<lower=0> K;
	matrix[N, K] X;
	array[N] int<lower=0> y;
	vector[N] log_exposure;          // the offset, or zeros
	int<lower=0, upper=1> nb;        // 0: Poisson, 1: negative binomial
	vector<lower=0>[K] beta_sd;
}
transformed data {
	vector[K] mx;
	for (k in 1:K) mx[k] = mean(col(X, k));
}
parameters {
	real alpha;
	vector[K] beta;
	array[nb] real<lower=0> phi;     // reciprocal dispersion, only for the negative binomial
}
model {
	// rstanarm's default priors
	target += normal_lpdf(alpha + dot_product(mx, beta) | 0, 2.5);
	beta ~ normal(0, beta_sd);
	if (nb == 1) {
		phi[1] ~ exponential(1);
		y ~ neg_binomial_2_log(log_exposure + alpha + X * beta, phi[1]);
	} else {
		y ~ poisson_log(log_exposure + alpha + X * beta);
	}
}";

# ╔═╡ ecfe1f34-526c-49ae-adaf-3755a9d7fc47
m15_count = StanModel("m15_count", stan15_count);

# ╔═╡ 9b446398-5dd2-4d52-a7f2-bc241f995fea
function fit_count(df, y::Symbol, xs::Vector{Symbol}; offset=zeros(nrow(df)), nb=false, seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	K = size(X, 2)
	data = (N=size(X, 1), K=K, X=X, y=Int.(df[:, y]), log_exposure=Float64.(offset), nb=Int(nb),
		beta_sd=2.5 ./ vec(std(X; dims=1)))
	post = posterior_df(stan(m15_count, Sample(); data, seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	nb && rename!(post, "phi.1" => "phi")
	pars = ["Intercept"; string.(xs); nb ? ["phi"] : String[]]
	# draws × observations: the linear predictor (with the offset) and the log likelihood
	eta = post.Intercept .+ Matrix(post[:, string.(xs)]) * X' .+ data.log_exposure'
	dist(η, s) = nb ? NegativeBinomial(post.phi[s], post.phi[s] / (post.phi[s] + exp(η))) : Poisson(exp(η))
	log_lik = [logpdf(dist(eta[s, i], s), data.y[i]) for s in axes(eta, 1), i in axes(eta, 2)]
	(post = post[:, pars], ms = model_summary(post, pars), eta = eta, log_lik = log_lik, dist = dist)
end

# ╔═╡ b96d7ef6-77b9-4569-9fe8-3644cd45f72c
function predict_counts(fit; rng=StableRNG(1))
	# one replicated dataset per draw (rows: draws, columns: observations)
	[rand(rng, fit.dist(fit.eta[s, i], s)) for s in axes(fit.eta, 1), i in axes(fit.eta, 2)]
end

# ╔═╡ 2e8510b0-19fe-4eb6-87dd-3a2495e14548
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ 759e9449-be38-4688-ae53-02fa3e71d5ea
md" ### 15.1 Definition and notation.

###### A generalized linear model combines a linear predictor Xβ, a link function g with E(y | X, β) = g⁻¹(Xβ), and a distribution for the data, possibly with extra parameters such as an overdispersion or cutpoints.

### 15.2 Poisson and negative binomial regression.

###### 50 points simulated from yᵢ ~ Poisson(exp(1 + 2xᵢ)), with x uniform on (−2, 2):"

# ╔═╡ 663d1aa8-929f-4494-a2f3-a8926a5679bc
fake = let
	rng = StableRNG(152)
	n = 50
	x = rand(rng, Uniform(-2, 2), n)
	DataFrame(x = x, y = [rand(rng, Poisson(exp(1 + 2xᵢ))) for xᵢ in x])
end;

# ╔═╡ b5da3141-3b97-49fd-a9ef-191c2905f6fd
fit_fake = fit_count(fake, :y, [:x]; seed=1);

# ╔═╡ a5db72cb-c282-4d2d-a660-1e7ed6d4dbe2
fit_fake.ms

# ╔═╡ 4d0514c5-a096-4b6d-a516-9c21a1ef911d
md" ###### Figure 15.1: the simulated data and the fitted curve exp(a + bx). The spread around the curve grows with E(y), as sd(y) = √E(y) for the Poisson."

# ╔═╡ fea42254-c06a-4774-ad59-ff1dc0eb9979
let
	a, b = median(fit_fake.post.Intercept), median(fit_fake.post.x)
	f = Figure(; size=(700, 450))
	ax = Axis(f[1, 1]; xlabel="x", ylabel="y", title="Simulated data from Poisson regression")
	scatter!(ax, fake.x, fake.y; color=:black, markersize=7)
	x = LinRange(-2, 2, 100)
	lines!(ax, x, exp.(a .+ b .* x); color=:black)
	f
end

# ╔═╡ c12b7754-a3a6-4d76-ba43-8e18ebc13b3a
md" ###### The same x values with negative binomial outcomes, for reciprocal dispersions φ = 0.1, 1 and 10 (sd(y) = √(E(y) + E(y)²/φ)):"

# ╔═╡ 649f8f2b-7e6a-48e3-b350-a68f9b7da0f5
nb_fits = let
	rng = StableRNG(1522)
	map([0.1, 1, 10]) do φ
		d = DataFrame(x = fake.x, y = [rand(rng, NegativeBinomial(φ, φ / (φ + exp(1 + 2xᵢ)))) for xᵢ in fake.x])
		(phi = φ, data = d, fit = fit_count(d, :y, [:x]; nb=true, seed=2))
	end
end;

# ╔═╡ b9265c85-c21f-463d-a60a-bd4236bee605
DataFrame([(phi = r.phi, a = median(r.fit.post.Intercept), b = median(r.fit.post.x), phi_estimate = median(r.fit.post.phi)) for r in nb_fits])

# ╔═╡ 5b8c8524-dfdf-4273-a3d1-eed8b76e1c43
md" ###### Figure 15.2: the negative binomial data and the fitted curves. The lower φ, the larger the spread around the curve."

# ╔═╡ 72060757-66b7-41af-8d5d-b2b3bbb4416b
let
	f = Figure(; size=(1200, 400))
	Label(f[0, 1:3], "Simulated data from overdispersed Poisson (negative binomial) regression"; fontsize=16)
	for (j, r) in enumerate(nb_fits)
		a, b = median(r.fit.post.Intercept), median(r.fit.post.x)
		ax = Axis(f[1, j]; xlabel="x", ylabel="y", title="φ = $(r.phi)")
		scatter!(ax, r.data.x, r.data.y; color=:black, markersize=6)
		x = LinRange(-2, 2, 100)
		lines!(ax, x, exp.(a .+ b .* x); color=:black)
	end
	f
end

# ╔═╡ 3c321bb7-aa47-4e78-bbc3-668bc42c049e
md" ###### Interpreting coefficients: exponentiate them to get multiplicative changes, as in the book's traffic accident example with coefficients 0.012 (per mph), 0.12 (per 10 mph) and −0.20 (traffic signal):"

# ╔═╡ 50456e12-4b1d-4f63-900c-dd4818dbc211
(per_mph = exp(0.012), per_10_mph = exp(0.12), signal = exp(-0.20))

# ╔═╡ 1442aa52-c074-47fc-bfea-728516549bfa
md" ###### The roaches study: y is the number of roaches caught, exposure2 the number of trap-days, roach1 the count before treatment."

# ╔═╡ 808100a1-b494-4267-b6c7-6b64aa0bcc6a
roaches = let
	r = CSV.read(ros_datadir("Roaches", "roaches.csv"), DataFrame)
	r.roach100 = r.roach1 ./ 100
	r
end;

# ╔═╡ f294672b-5805-460a-a4d3-04eb3d1d09a7
(n = nrow(roaches), treated = sum(roaches.treatment), control = sum(1 .- roaches.treatment), zeros = mean(roaches.y .== 0), max = maximum(roaches.y))

# ╔═╡ 7c593a36-2949-44bd-ae4d-ef07b1b5223b
md" ###### Negative binomial regression with log(exposure) as the offset:"

# ╔═╡ a53819a1-6f4d-43a6-ab2c-8e4b67f513d9
roach_nb = fit_count(roaches, :y, [:roach100, :treatment, :senior]; offset=log.(roaches.exposure2), nb=true, seed=3);

# ╔═╡ a92c558e-bb4a-43ea-be83-8d9a2923a993
roach_nb.ms

# ╔═╡ 995ae169-dacb-4a2d-8b8a-dcdfd5ed0715
md" ###### The estimated overdispersion is 1/φ:"

# ╔═╡ 14540d06-3e58-49e6-8ca3-233c4df2c5c1
1 / median(roach_nb.post.phi)

# ╔═╡ b446d7fa-57b6-4da3-b7c2-c8d849a4ce5b
md" ###### Replicated datasets from the fitted model, one per draw:"

# ╔═╡ f43e5ff3-3b4e-452e-9cac-16ea1d3307f8
yrep_nb = predict_counts(roach_nb);

# ╔═╡ fe23aede-2100-4ca8-88bb-d290f01cedc6
md" ###### The proportion of zeros in each replicated dataset, against the observed proportion:"

# ╔═╡ 97cb96be-50e9-4ae8-8928-361c7901cadf
let
	z = vec(mean(yrep_nb .== 0; dims=2))
	(observed = mean(roaches.y .== 0), min = minimum(z), max = maximum(z), interval_80 = quantile(z, [0.1, 0.9]),
		max_count_data = maximum(roaches.y), max_count_replications = maximum(yrep_nb))
end

# ╔═╡ 310deaab-85ab-45a7-8932-e27b3634b34b
md" ###### Poisson regression, which ignores the overdispersion:"

# ╔═╡ 7e3ea547-e265-4bf2-8787-713229c0666f
roach_pois = fit_count(roaches, :y, [:roach100, :treatment, :senior]; offset=log.(roaches.exposure2), seed=4);

# ╔═╡ 42870f55-2dc6-43db-909d-24e6c1d7782d
roach_pois.ms

# ╔═╡ 3da172eb-e8cd-4359-9adc-a6283cc3c9dd
yrep_pois = predict_counts(roach_pois);

# ╔═╡ e33ec522-91bc-4b7c-af5c-15d2fdf42719
let
	z = vec(mean(yrep_pois .== 0; dims=2))
	(observed = mean(roaches.y .== 0), mean_replications = mean(yrep_pois .== 0), min = minimum(z), max = maximum(z))
end

# ╔═╡ 0720f22c-e080-4748-adab-d193a0661be6
md" ###### `ppc_density!` draws the density of log10(y + 1) for the data (black) and for 100 replicated datasets (grey)."

# ╔═╡ d2a3e4b4-d5e2-4826-9ed6-aafbfd5a33d3
function ppc_density!(ax, y, yrep; nrep=100, rng=StableRNG(3))
	for s in rand(rng, axes(yrep, 1), nrep)
		k = kde(log10.(yrep[s, :] .+ 1))
		lines!(ax, k.x, k.density; color=(:grey, 0.3), linewidth=0.5)
	end
	k = kde(log10.(y .+ 1))
	lines!(ax, k.x, k.density; color=:black, linewidth=2)
end

# ╔═╡ d172b928-bca4-4d66-a824-e7b427a84ea3
md" ###### Figure 15.3: the data against replications from (a) the Poisson and (b) the negative binomial model. The Poisson model has far too few zeros; the negative binomial model fits better but predicts too many large counts."

# ╔═╡ 20195977-951e-4606-b7ad-d97fa24792f4
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="log10(y+1)", title="Poisson")
	ppc_density!(ax1, roaches.y, yrep_pois)
	ax2 = Axis(f[1, 2]; xlabel="log10(y+1)", title="negative-binomial")
	ppc_density!(ax2, roaches.y, yrep_nb)
	xlims!(ax2, -0.5, 4)
	f
end

# ╔═╡ 74fbdcb0-5559-4c9b-8141-7cab0755a637
md" ### 15.3 Logistic-binomial model.

###### 100 simulated basketball players with 20 shots each, where the probability of success rises from 30% at 5'9\" to 40% at 6' and so on:"

# ╔═╡ d8e61a78-b50d-410b-b083-53fbb7e75c43
basketball = let
	rng = StableRNG(153)
	N = 100
	height = rand(rng, Normal(72, 3), N)
	p = clamp.(0.4 .+ 0.1 .* (height .- 72) ./ 3, 0, 1)
	DataFrame(n = fill(20, N), y = [rand(rng, Binomial(20, pᵢ)) for pᵢ in p], height = height)
end;

# ╔═╡ 9f7d2a11-b366-4e50-8051-3033feb3cb29
stan15_binomial = "
data {
	int<lower=1> N;
	vector[N] x;
	array[N] int<lower=0> n;
	array[N] int<lower=0> y;
}
parameters {
	real alpha;
	real beta;
}
model {
	// rstanarm's default priors
	target += normal_lpdf(alpha + mean(x) * beta | 0, 2.5);
	beta ~ normal(0, 2.5 / sd(x));
	y ~ binomial_logit(n, alpha + beta * x);
}";

# ╔═╡ 216d2842-d434-41d4-af70-60730366d264
fit_basketball = let
	m = StanModel("m15_binomial", stan15_binomial)
	data = (N=nrow(basketball), x=basketball.height, n=basketball.n, y=basketball.y)
	post = posterior_df(stan(m, Sample(); data, seed=5))
	(post = post, ms = model_summary(post, ["alpha", "beta"]))
end;

# ╔═╡ 9c0516a3-eb54-4da6-93eb-e24ebc0b3e8f
fit_basketball.ms

# ╔═╡ 5445145e-00db-400d-b7c6-b080cebbff1f
md" ###### The standardized residuals zᵢ = (yᵢ − nᵢp̂ᵢ)/√(nᵢp̂ᵢ(1 − p̂ᵢ)) and the estimated overdispersion Σzᵢ²/(N − k). For these simulated binomial data it should be close to 1; the χ² test compares Σzᵢ² with a χ² distribution with N − k degrees of freedom."

# ╔═╡ a313cb9d-1f36-4f75-86cb-306ce9dc0928
let
	a, b = median(fit_basketball.post.alpha), median(fit_basketball.post.beta)
	p̂ = invlogit.(a .+ b .* basketball.height)
	z = (basketball.y .- basketball.n .* p̂) ./ sqrt.(basketball.n .* p̂ .* (1 .- p̂))
	N, k = nrow(basketball), 2
	(overdispersion = sum(z .^ 2) / (N - k), p_value = 1 - cdf(Chisq(N - k), sum(z .^ 2)))
end

# ╔═╡ fd47a11f-5071-4793-a2b0-05790039ca96
md" ###### The book's death sentence example has no data in ROS-Examples and is not reproduced."

# ╔═╡ Cell order:
# ╠═a0fa3548-c940-4a9b-95d5-399e48923b1d
# ╠═a70a716f-e3c0-4852-ad3a-f60a25dd0dfd
# ╠═83e0fa45-9e66-421d-8737-f1fa2e255d20
# ╟─df6c95d3-215e-472b-8d42-1c92bd2ee914
# ╟─4986cdb1-22a5-4692-8897-30cfeb7a73a8
# ╟─0fd60052-4a6c-417c-be4d-a63ac0b039c9
# ╟─75c95114-fb2c-461f-9d8a-9b409e3b20b8
# ╠═d17e9a54-231f-472f-871a-22c485866965
# ╠═ecfe1f34-526c-49ae-adaf-3755a9d7fc47
# ╠═9b446398-5dd2-4d52-a7f2-bc241f995fea
# ╠═b96d7ef6-77b9-4569-9fe8-3644cd45f72c
# ╠═2e8510b0-19fe-4eb6-87dd-3a2495e14548
# ╟─759e9449-be38-4688-ae53-02fa3e71d5ea
# ╠═663d1aa8-929f-4494-a2f3-a8926a5679bc
# ╠═b5da3141-3b97-49fd-a9ef-191c2905f6fd
# ╠═a5db72cb-c282-4d2d-a660-1e7ed6d4dbe2
# ╟─4d0514c5-a096-4b6d-a516-9c21a1ef911d
# ╠═fea42254-c06a-4774-ad59-ff1dc0eb9979
# ╟─c12b7754-a3a6-4d76-ba43-8e18ebc13b3a
# ╠═649f8f2b-7e6a-48e3-b350-a68f9b7da0f5
# ╠═b9265c85-c21f-463d-a60a-bd4236bee605
# ╟─5b8c8524-dfdf-4273-a3d1-eed8b76e1c43
# ╠═72060757-66b7-41af-8d5d-b2b3bbb4416b
# ╟─3c321bb7-aa47-4e78-bbc3-668bc42c049e
# ╠═50456e12-4b1d-4f63-900c-dd4818dbc211
# ╟─1442aa52-c074-47fc-bfea-728516549bfa
# ╠═808100a1-b494-4267-b6c7-6b64aa0bcc6a
# ╠═f294672b-5805-460a-a4d3-04eb3d1d09a7
# ╟─7c593a36-2949-44bd-ae4d-ef07b1b5223b
# ╠═a53819a1-6f4d-43a6-ab2c-8e4b67f513d9
# ╠═a92c558e-bb4a-43ea-be83-8d9a2923a993
# ╟─995ae169-dacb-4a2d-8b8a-dcdfd5ed0715
# ╠═14540d06-3e58-49e6-8ca3-233c4df2c5c1
# ╟─b446d7fa-57b6-4da3-b7c2-c8d849a4ce5b
# ╠═f43e5ff3-3b4e-452e-9cac-16ea1d3307f8
# ╟─fe23aede-2100-4ca8-88bb-d290f01cedc6
# ╠═97cb96be-50e9-4ae8-8928-361c7901cadf
# ╟─310deaab-85ab-45a7-8932-e27b3634b34b
# ╠═7e3ea547-e265-4bf2-8787-713229c0666f
# ╠═42870f55-2dc6-43db-909d-24e6c1d7782d
# ╠═3da172eb-e8cd-4359-9adc-a6283cc3c9dd
# ╠═e33ec522-91bc-4b7c-af5c-15d2fdf42719
# ╟─0720f22c-e080-4748-adab-d193a0661be6
# ╠═d2a3e4b4-d5e2-4826-9ed6-aafbfd5a33d3
# ╟─d172b928-bca4-4d66-a824-e7b427a84ea3
# ╠═20195977-951e-4606-b7ad-d97fa24792f4
# ╟─74fbdcb0-5559-4c9b-8141-7cab0755a637
# ╠═d8e61a78-b50d-410b-b083-53fbb7e75c43
# ╠═9f7d2a11-b366-4e50-8051-3033feb3cb29
# ╠═216d2842-d434-41d4-af70-60730366d264
# ╠═9c0516a3-eb54-4da6-93eb-e24ebc0b3e8f
# ╟─5445145e-00db-400d-b7c6-b080cebbff1f
# ╠═a313cb9d-1f36-4f75-86cb-306ce9dc0928
# ╟─fd47a11f-5071-4793-a2b0-05790039ca96
