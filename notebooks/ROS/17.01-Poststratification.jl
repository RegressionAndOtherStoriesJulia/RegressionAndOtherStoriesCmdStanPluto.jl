### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 27f3a9d8-3c83-4029-a2e8-ece7f05ebdd1
using Pkg

# ╔═╡ 947137fc-d2e4-44cf-906e-07d7acb773fc
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 9cd66ec9-21b4-498d-ae3c-6a3faef2815c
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

# ╔═╡ 7389a0b3-1357-4933-904b-2ed3184d7ff7
md"## See chapter 17 in Regression and Other Stories.

###### This notebook covers sections 17.1 and 17.2. Notebook 17.02 covers sections 17.3 to 17.6."

# ╔═╡ 9193563e-3c24-4150-8a0f-a14435074e59
md" ###### Widen the notebook."

# ╔═╡ 17759580-7c2b-42c1-b6c2-a82c8e003f5e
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

# ╔═╡ 207d9431-497d-470b-a45f-d364243d53e8
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ 5f3c4fcb-8343-4fd8-8ec3-d14b8a19882a
stan17_lm = "
data {
	int<lower=1> N;
	int<lower=0> K;
	matrix[N, K] X;
	vector[N] y;
}
transformed data {
	real my = mean(y);
	real sy = sd(y);
	vector[K] mx;
	vector[K] sx;
	for (k in 1:K) {
		mx[k] = mean(col(X, k));
		sx[k] = sd(col(X, k));
	}
}
parameters {
	real alpha;
	vector[K] beta;
	real<lower=0> sigma;
}
model {
	// rstanarm's default priors; the intercept prior applies at the means of the predictors
	target += normal_lpdf(alpha + dot_product(mx, beta) | my, 2.5 * sy);
	beta ~ normal(0, 2.5 * sy ./ sx);
	sigma ~ exponential(1 / sy);
	y ~ normal(alpha + X * beta, sigma);
}";

# ╔═╡ bfd89226-25c9-44ce-83d4-44d37fadf836
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ 954c78a8-7f4d-4eaf-87c2-ced3b388c848
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ d1bf3429-8d72-41e8-b5cb-2e8f1171d569
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ 8705289a-695b-40dd-802a-ced1f1f8f82d
md" ###### The simulation in section 17.2 uses the logistic regression model of chapters 13 and 14, also with rstanarm's default priors."

# ╔═╡ 9cea5e6a-7df3-4394-9b43-d18d9839dd36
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

# ╔═╡ 4f48f624-441b-4157-97ea-b597eda52fc6
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ f83593e3-78f4-4180-8f01-481f85236a36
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

# ╔═╡ 02e3fe7e-bebd-466d-a1f4-28334eeba9c0
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ b0345726-d1a2-428b-a4b6-c2a5b3261651
md" ### 17.1 Poststratification: using regression to generalize to a new population.

###### A CBS News poll of October 2016: among likely voters for one of the two candidates, 45% for Trump. Respondents were 33% Republican, 40% Democrat and 27% other, against an assumed 33%, 36% and 31% among voters. Weighting the support within each party group by the population shares, and by the sample shares:"

# ╔═╡ 8a74b39e-63d0-43e9-bc52-bc2bfa48c553
let
	ȳ = [0.91, 0.05, 0.49]
	(population_weighted = sum([0.33, 0.36, 0.31] .* ȳ), sample_weighted = sum([0.33, 0.40, 0.27] .* ȳ))
end

# ╔═╡ ca4df516-f0de-4d5a-b8b4-b2bac76c6a4a
md" ###### Weighting by the sample shares just gives back the raw average. The reconstructed poll data (respondents preferring neither candidate have a missing vote):"

# ╔═╡ 760697ee-135a-4195-902f-eda59bd334c4
poll = let
	p = CSV.read(ros_datadir("Poststrat", "poll.csv"), DataFrame; missingstring="NA")
	p = dropmissing(p)
	p.independent = Int.(p.pid .== "Independent")
	p.republican = Int.(p.pid .== "Republican")
	p
end;

# ╔═╡ dec2fb2e-bb57-443a-bd00-e0c185e4b170
combine(groupby(poll, :pid), nrow => :n, :vote => mean => :trump)

# ╔═╡ 274e5b93-d0ff-445e-8a12-7cdcb03f2a0f
md" ###### Figure 17.1: (a) the first rows of the data; (b) the poststratification table."

# ╔═╡ f3375477-9a16-45ca-877b-5b767c9d7b0d
first(poll[:, [:vote, :pid]], 5)

# ╔═╡ e439ea1c-22f0-4f84-830a-232a659a2f36
poststrat_1 = DataFrame(pid = ["Republican", "Democrat", "Independent"], N = [0.33, 0.36, 0.31], independent = [0, 0, 1], republican = [1, 0, 0])

# ╔═╡ 2051ebad-d14c-4c04-ab66-bfb3c5551845
md" ###### The linear regression of vote on party identification (Democrat is the baseline):"

# ╔═╡ 00b4a273-a13c-46bb-99a4-c0f6e5101aec
fit_1 = fit_lm(poll, :vote, [:independent, :republican]; seed=1);

# ╔═╡ 11e82af8-c341-4f13-b89a-09a9d107a3c7
fit_1.ms

# ╔═╡ 30b2a4b6-571a-4da1-95a0-805f6ca049db
md" ###### Predictions for the three cells, averaged with the population shares, give the poststratified estimate and its uncertainty:"

# ╔═╡ d3df4416-6c67-4c3e-a945-9edf52e25f6d
poststrat_est_1 = let
	epred = linpred(fit_1, poststrat_1)
	vec(epred * poststrat_1.N ./ sum(poststrat_1.N))
end;

# ╔═╡ 8165b453-7b55-4c8e-b197-514b35bd00a6
(mean = mean(poststrat_est_1), mad_sd = mad(poststrat_est_1))

# ╔═╡ 1e02606d-1fc8-4357-b590-e2a94acfcccd
md" ###### Allowing for 2 percentage points of extra error from nonresponse and changing opinions:"

# ╔═╡ 74fc6e13-baf0-4a45-a09b-e91cfbc12bd9
let
	est = poststrat_est_1 .+ rand(StableRNG(171), Normal(0, 0.02), length(poststrat_est_1))
	(mean = mean(est), mad_sd = mad(est))
end

# ╔═╡ 327a644f-9b6f-4f8d-a01a-849762db37c3
md" ###### Adjusting for two factors, party and sex, needs a table with 3 × 2 cells (figure 17.2b). The reconstructed poll has no sex variable, so only the table is shown; the fit would add `male` (and possibly its interactions with party) as predictors and then proceed as above."

# ╔═╡ 5fa881c5-4601-4444-aed8-2af258a6543b
DataFrame(pid = repeat(["Republican", "Democrat", "Independent"]; inner=2), male = repeat([0, 1], 3), N = [0.16, 0.17, 0.19, 0.17, 0.16, 0.15])

# ╔═╡ 37823198-b813-463f-adc6-568b998c3bf7
md" ###### The Xbox survey example (figures 17.3 to 17.5) uses data that are not in ROS-Examples and is not reproduced.

### 17.2 Fake-data simulation for regression and poststratification.

###### The poststratification table: 2 sexes × 4 age groups × 4 ethnicities, with made-up population shares assumed independent, for 250 million adults:"

# ╔═╡ 32a6c2f8-0650-450f-9b02-4eb5ee152fb9
poststrat = let
	p_sex, p_age, p_eth = [0.52, 0.48], [0.2, 0.25, 0.3, 0.25], [0.7, 0.1, 0.1, 0.1]
	cells = [(sex = s, age = a, eth = e) for s in 1:2 for a in 1:4 for e in 1:4]
	df = DataFrame(cells)
	df.N = 250e6 .* p_sex[df.sex] .* p_age[df.age] .* p_eth[df.eth]
	df
end;

# ╔═╡ 754db43d-63f4-4d10-821d-0e54ab2f8799
md" ###### Women, older people and whites are more likely to respond; the survey responses follow a logistic regression on the three factors:"

# ╔═╡ c6e7fe72-01a9-4f6c-9b77-70124c52ff25
world = let
	p_response = 0.1 .* [1, 0.8][poststrat.sex] .* [1, 1.2, 1.6, 2.5][poststrat.age] .* [1, 0.8, 0.7, 0.6][poststrat.eth]
	prob_yes = invlogit.(0.6 .+ [0, -0.2][poststrat.sex] .+ [0, -0.2, -0.3, -0.4][poststrat.age] .+ [0, 0.6, 0.3, 0.3][poststrat.eth])
	(p_response = p_response, prob_yes = prob_yes)
end;

# ╔═╡ 84c775aa-1887-4f6d-91fa-4528c4a9e8f1
md" ###### A sample of 1000 respondents, drawn with probabilities proportional to N × Pr(response):"

# ╔═╡ 7baa9ecf-ae39-4766-a2c4-1da90c3cde2d
fake = let
	rng = StableRNG(172)
	w = poststrat.N .* world.p_response
	cw = cumsum(w) ./ sum(w)
	people = [min(searchsortedfirst(cw, rand(rng)), length(cw)) for _ in 1:1000]
	y = [rand(rng) < world.prob_yes[j] ? 1 : 0 for j in people]
	df = DataFrame(y = y, cell = people, sex = poststrat.sex[people], age = poststrat.age[people], eth = poststrat.eth[people])
	df
end;

# ╔═╡ ebfd2559-e075-4fd4-a02e-7adffef52b6f
md" ###### The sample shares of the cells against the population shares (the first 8 cells):"

# ╔═╡ ad952ded-4d42-4fd8-8bce-f3125c101d5e
let
	n_cell = [count(==(j), fake.cell) for j in 1:nrow(poststrat)]
	first(DataFrame(sex = poststrat.sex, age = poststrat.age, eth = poststrat.eth,
		sample = round.(n_cell ./ nrow(fake); digits=3), population = round.(poststrat.N ./ sum(poststrat.N); digits=3)), 8)
end

# ╔═╡ 0a822209-28d1-431c-8418-720bfdd190ad
md" ###### Indicators for the levels of each factor (the first level is the baseline), for the data and for the poststratification cells:"

# ╔═╡ f5cf42ed-cc3f-477a-8af3-6fef97e9dfcb
function add_indicators!(df)
	df.male = Int.(df.sex .== 2)
	for a in 2:4; df[!, "age$a"] = Int.(df.age .== a); end
	for e in 2:4; df[!, "eth$e"] = Int.(df.eth .== e); end
	df
end

# ╔═╡ f7eb7559-d602-4f45-9699-23f1f122dd89
factors = [:male, :age2, :age3, :age4, :eth2, :eth3, :eth4];

# ╔═╡ d412455e-cbf1-470a-8ac6-b3babf6d9ad1
begin add_indicators!(fake); add_indicators!(poststrat); end;

# ╔═╡ 4564273b-bb00-4188-b5eb-d0540f964852
fit_fake = fit_logit(fake, :y, factors; seed=2);

# ╔═╡ 5d1b5f90-1c95-461f-a97d-47fcbb2bd767
fit_fake.ms

# ╔═╡ 0e3d61d4-520b-4ffb-8ae2-b6b11303e887
md" ###### The estimated proportion of Yes in each cell, averaged over the population; the truth in this artificial world; the raw average of this sample; and the raw average a survey with this nonresponse pattern would give on average. One simulated sample of 1000 is noisy, so the poststratified estimate can miss the truth by a standard error or two."

# ╔═╡ 96fa5c58-ed00-4a88-ac33-c278201674ae
poststrat_sim = let
	η = fit_fake.post.Intercept .+ Matrix(fit_fake.post[:, string.(factors)]) * Matrix{Float64}(poststrat[:, factors])'
	vec(invlogit.(η) * poststrat.N ./ sum(poststrat.N))
end;

# ╔═╡ 455554cd-f45f-4fea-89f6-e95b35b0aeca
(poststratified = mean(poststrat_sim), sd = std(poststrat_sim), truth = sum(poststrat.N .* world.prob_yes) / sum(poststrat.N),
	raw_mean = mean(fake.y),
	expected_raw_mean = sum(poststrat.N .* world.p_response .* world.prob_yes) / sum(poststrat.N .* world.p_response))

# ╔═╡ Cell order:
# ╠═27f3a9d8-3c83-4029-a2e8-ece7f05ebdd1
# ╠═947137fc-d2e4-44cf-906e-07d7acb773fc
# ╠═9cd66ec9-21b4-498d-ae3c-6a3faef2815c
# ╟─7389a0b3-1357-4933-904b-2ed3184d7ff7
# ╟─9193563e-3c24-4150-8a0f-a14435074e59
# ╟─17759580-7c2b-42c1-b6c2-a82c8e003f5e
# ╟─207d9431-497d-470b-a45f-d364243d53e8
# ╠═5f3c4fcb-8343-4fd8-8ec3-d14b8a19882a
# ╠═bfd89226-25c9-44ce-83d4-44d37fadf836
# ╠═954c78a8-7f4d-4eaf-87c2-ced3b388c848
# ╠═d1bf3429-8d72-41e8-b5cb-2e8f1171d569
# ╟─8705289a-695b-40dd-802a-ced1f1f8f82d
# ╠═9cea5e6a-7df3-4394-9b43-d18d9839dd36
# ╠═4f48f624-441b-4157-97ea-b597eda52fc6
# ╠═f83593e3-78f4-4180-8f01-481f85236a36
# ╠═02e3fe7e-bebd-466d-a1f4-28334eeba9c0
# ╟─b0345726-d1a2-428b-a4b6-c2a5b3261651
# ╠═8a74b39e-63d0-43e9-bc52-bc2bfa48c553
# ╟─ca4df516-f0de-4d5a-b8b4-b2bac76c6a4a
# ╠═760697ee-135a-4195-902f-eda59bd334c4
# ╠═dec2fb2e-bb57-443a-bd00-e0c185e4b170
# ╟─274e5b93-d0ff-445e-8a12-7cdcb03f2a0f
# ╠═f3375477-9a16-45ca-877b-5b767c9d7b0d
# ╠═e439ea1c-22f0-4f84-830a-232a659a2f36
# ╟─2051ebad-d14c-4c04-ab66-bfb3c5551845
# ╠═00b4a273-a13c-46bb-99a4-c0f6e5101aec
# ╠═11e82af8-c341-4f13-b89a-09a9d107a3c7
# ╟─30b2a4b6-571a-4da1-95a0-805f6ca049db
# ╠═d3df4416-6c67-4c3e-a945-9edf52e25f6d
# ╠═8165b453-7b55-4c8e-b197-514b35bd00a6
# ╟─1e02606d-1fc8-4357-b590-e2a94acfcccd
# ╠═74fc6e13-baf0-4a45-a09b-e91cfbc12bd9
# ╟─327a644f-9b6f-4f8d-a01a-849762db37c3
# ╠═5fa881c5-4601-4444-aed8-2af258a6543b
# ╟─37823198-b813-463f-adc6-568b998c3bf7
# ╠═32a6c2f8-0650-450f-9b02-4eb5ee152fb9
# ╟─754db43d-63f4-4d10-821d-0e54ab2f8799
# ╠═c6e7fe72-01a9-4f6c-9b77-70124c52ff25
# ╟─84c775aa-1887-4f6d-91fa-4528c4a9e8f1
# ╠═7baa9ecf-ae39-4766-a2c4-1da90c3cde2d
# ╟─ebfd2559-e075-4fd4-a02e-7adffef52b6f
# ╠═ad952ded-4d42-4fd8-8bce-f3125c101d5e
# ╟─0a822209-28d1-431c-8418-720bfdd190ad
# ╠═f5cf42ed-cc3f-477a-8af3-6fef97e9dfcb
# ╠═f7eb7559-d602-4f45-9699-23f1f122dd89
# ╠═d412455e-cbf1-470a-8ac6-b3babf6d9ad1
# ╠═4564273b-bb00-4188-b5eb-d0540f964852
# ╠═5d1b5f90-1c95-461f-a97d-47fcbb2bd767
# ╟─0e3d61d4-520b-4ffb-8ae2-b6b11303e887
# ╠═96fa5c58-ed00-4a88-ac33-c278201674ae
# ╠═455554cd-f45f-4fea-89f6-e95b35b0aeca
