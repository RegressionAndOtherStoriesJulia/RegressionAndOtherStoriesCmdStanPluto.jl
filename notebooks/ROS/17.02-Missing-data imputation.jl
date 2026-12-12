### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a0b73705-2669-4951-b521-8ee98332d19c
using Pkg

# ╔═╡ 4eb26c8b-c4d8-40fd-a0f5-ba92fceeacdb
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 4b766b61-c286-4b90-aab4-63852f766653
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

# ╔═╡ 34f68df1-4c3b-4316-9fc5-f0ee13ad8bd7
md"## See chapter 17 in Regression and Other Stories.

###### This notebook covers sections 17.3 to 17.6. Notebook 17.01 covers sections 17.1 and 17.2."

# ╔═╡ 6ef543c7-764e-4120-91ec-65b54806db30
md" ###### Widen the notebook."

# ╔═╡ a219ffb4-eb16-4fb2-ab04-81a4f964ad9c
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

# ╔═╡ e609cf3c-1471-47b1-b905-191785badfa2
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ 7fe47c35-109c-481b-a2f7-80cdfa4db19f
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

# ╔═╡ c2d00993-c034-48c5-a893-2541133588a2
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ 82ba9dc3-5e6e-4bb2-b4f7-62fbe20902d1
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ f3be9398-2a02-409c-aa36-37ecbead3afa
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ 60f190f9-c7cb-48ba-825d-6e462c7549f4
md" ###### The two-stage imputation also uses the logistic regression model of chapters 13 and 14."

# ╔═╡ 52dc53d2-a00d-4eaa-ab49-4dbfd3bf8862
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

# ╔═╡ 6d0d6718-bf25-4848-8b2a-ed6ad0041004
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ 35e8c118-ae1e-47dd-b04e-191a58f39cc3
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

# ╔═╡ 707eb952-b15b-43a7-91c9-e7a4375e3321
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ ce7e7219-b9d3-48e1-9ed7-f088bbb21da4
md" ### 17.3 Models for missingness.

###### The 2001 Social Indicators Survey of New York City families. Earnings and interest income are in thousands of dollars; `missing` marks the values that were not reported."

# ╔═╡ 4765078b-12f2-4f5e-9b7d-2f41a30b29b7
SIS = CSV.read(ros_datadir("Imputation", "SIS.csv"), DataFrame; missingstring="NA");

# ╔═╡ 699a4c41-4691-4dfd-b236-fcd065678109
SIS[91:95, [:male, :white, :educ_r, :earnings]]

# ╔═╡ cc54d146-9677-423e-bbe6-80a3aa6323c9
DataFrame(variable = names(SIS), missing = [count(ismissing, c) for c in eachcol(SIS)])

# ╔═╡ a1918ef2-53a2-48cf-869f-c3517ff6bdff
md" ###### Missingness completely at random, at random (depending only on observed variables), depending on unobserved predictors, or depending on the missing value itself. The response rate to the earnings question differs between groups, so it is not missing completely at random:"

# ╔═╡ 4413a2bd-0da4-43df-bf7a-668470dfd80d
combine(groupby(SIS, :white), nrow => :n, :earnings => (e -> mean(.!ismissing.(e))) => :reported)

# ╔═╡ 4bfba080-fba3-4a9e-bf4f-82eabe2f4dde
md" ### 17.4 Simple approaches for handling missing data.

###### All 1501 respondents gave their education, but 16% did not report earnings. Respondents who worked zero months and hours can be given zero earnings by a logical rule; in this data file that has already been done, so all missing earnings are of people who worked:"

# ╔═╡ a8c82b8f-ca08-4d2d-9be2-dfbcf98695bb
let
	miss = ismissing.(SIS.earnings)
	zero_work = (SIS.workmos .== 0) .& (SIS.workhrs_top .== 0)
	(respondents = nrow(SIS), refused = mean(miss), zero_work = sum(zero_work), zero_work_with_zero_earnings = sum(coalesce.(SIS.earnings[zero_work] .== 0, false)),
		missing_among_working = sum(miss .& .!zero_work), positive = sum(coalesce.(SIS.earnings .> 0, false)))
end

# ╔═╡ e0c36bcc-47c2-42e7-a03b-9d60a6c43ba4
md" ###### Mean imputation shrinks the spread and correlations; carrying the last value forward and imputing from related reports have their own biases. Complete-case and available-case analyses throw away data and can be biased.

### 17.5 Understanding multiple imputation.

###### Combining M imputed datasets: average the estimates; the standard error combines the within-imputation variance W (the mean of the squared standard errors) and the between-imputation variance B: se = √(W + (1 + 1/M)B)."

# ╔═╡ 06680523-2986-483c-b293-e55ef043f187
function combine_imputations(estimates, ses)
	M = length(estimates)
	W, B = mean(ses .^ 2), var(estimates)
	(estimate = mean(estimates), se = sqrt(W + (1 + 1 / M) * B))
end

# ╔═╡ f229cda3-d687-4d50-8c5f-ba1b9683767c
md" ###### Helper functions: random imputation from the observed values, topcoding, and filling in the missing values:"

# ╔═╡ 7eace80d-9298-47da-8eb2-58164d03f478
function random_imp(a; rng=StableRNG(175))
	imputed = collect(a)
	miss = findall(ismissing, a)
	imputed[miss] = rand(rng, collect(skipmissing(a)), length(miss))
	imputed
end

# ╔═╡ 948e528a-1ce5-4fb6-8220-48c64974c3a9
topcode(a, top) = [ismissing(x) ? missing : min(x, top) for x in a]

# ╔═╡ 7b7542ae-ac37-49c3-8567-4d83538bb2f1
impute(a, a_impute) = Float64.(coalesce.(a, a_impute))

# ╔═╡ f7470e51-acd3-4acc-b1ac-f662a4eaa12e
md" ###### Earnings topcoded at 100 (thousand dollars); the regressions use the respondents with positive earnings. Figure 17.6a below shows their distribution."

# ╔═╡ 2c27725d-50f1-4e9f-ab01-175c9d134ac6
begin
	SIS.earnings_top = topcode(SIS.earnings, 100)
	predictors = [:male, :over65, :white, :immig, :educ_r, :workmos, :workhrs_top, :any_ssi, :any_welfare, :any_charity]
	positive = dropmissing(SIS[coalesce.(SIS.earnings .> 0, false), :], :earnings)
	positive.sqrt_earnings_top = sqrt.(positive.earnings_top)
	# the missing values of earnings among those who worked: these get imputed
	to_impute = ismissing.(SIS.earnings) .& ((SIS.workmos .> 0) .| (SIS.workhrs_top .> 0))
	(positive = nrow(positive), zero_work = sum((SIS.workmos .== 0) .& (SIS.workhrs_top .== 0)), to_impute = sum(to_impute))
end

# ╔═╡ 5e9f7974-9885-4ed9-b642-739f1c5d901b
md" ###### A regression of earnings on the predictors, and deterministic imputation with its point predictions (respondents who did not work get zero):"

# ╔═╡ f8968daa-1da1-4b52-aa57-8a2c585d6d37
fit_imp_1 = fit_lm(positive, :earnings, predictors; seed=1);

# ╔═╡ 89e49629-8741-463c-99f4-81684af4feb4
fit_imp_1.ms

# ╔═╡ 16119af6-736e-4199-aa61-281739d49517
earnings_imp_1 = let
	pred_1 = vec(median(linpred(fit_imp_1, SIS); dims=1))
	impute(SIS.earnings, ifelse.(to_impute, pred_1, 0.0))
end;

# ╔═╡ 44a79e5d-af50-46ed-a468-c3dd90a7b5ce
md" ###### On the square root scale, which a linear model fits better:"

# ╔═╡ d2e3a20d-c3d7-4d93-b6b6-c5085905d7c0
fit_imp_2 = fit_lm(positive, :sqrt_earnings_top, predictors; seed=2);

# ╔═╡ 699ee8a1-71dc-4256-877f-7327d073632e
fit_imp_2.ms

# ╔═╡ 76451183-8d3d-4740-a0ac-92bb8e870166
md" ###### R² of this regression: the predictions vary much less than the data, so deterministic imputations bunch in the middle:"

# ╔═╡ 604fc6df-ee0b-4967-914d-ad6d04d517bf
let
	r2 = 1 - median(fit_imp_2.post.sigma)^2 / var(positive.sqrt_earnings_top)
	(R2 = r2, explained_sd = sqrt(r2))
end

# ╔═╡ f0a7536d-ac19-4f36-a6ef-0b2b7844939c
md" ###### Deterministic imputations (the point predictions) and random imputations (one draw from the predictive distribution), squared back and topcoded:"

# ╔═╡ 0a92b60b-16f0-4d03-a3ad-ab226f4fc065
imputations = let
	rng = StableRNG(1752)
	μ = linpred(fit_imp_2, SIS)
	pred_2 = topcode(vec(median(μ; dims=1)) .^ 2, 100)
	s = 1
	pred_4 = topcode((μ[s, :] .+ fit_imp_2.post.sigma[s] .* randn(rng, nrow(SIS))) .^ 2, 100)
	(deterministic = ifelse.(to_impute, pred_2, 0.0), random = ifelse.(to_impute, pred_4, 0.0), prediction = pred_2)
end;

# ╔═╡ 21b40f7f-3e5d-449e-8a60-1f138bd17b3a
md" ###### Figure 17.6: (a) observed positive earnings; (b) deterministic and (c) random imputations for the missing values, all topcoded at 100."

# ╔═╡ 4596c67c-621e-4c8b-9be6-be1e23111713
let
	f = Figure(; size=(1200, 400))
	for (j, (v, t)) in enumerate(((positive.earnings_top, "Observed earnings (excluding 0's)"),
			(imputations.deterministic[to_impute], "Deterministic imputation of earnings"),
			(imputations.random[to_impute], "Random imputation of earnings")))
		ax = Axis(f[1, j]; xlabel="earnings", title=t)
		hist!(ax, v; bins=0:5:100, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	end
	f
end

# ╔═╡ 0acad766-290a-4b81-ae5a-7c9a53a4656b
md" ###### Figure 17.7: observed earnings (grey) and imputations (black) against the regression prediction, (a) deterministic, (b) random."

# ╔═╡ be1935ad-41e4-4f89-86ed-3ba0e31fa977
let
	f = Figure(; size=default_figure_resolution)
	obs = .!ismissing.(SIS.earnings) .& coalesce.(SIS.earnings .> 0, false)
	for (j, (v, t)) in enumerate(((imputations.deterministic, "Deterministic imputation"), (imputations.random, "Random imputation")))
		ax = Axis(f[1, j]; xlabel="Regression prediction", ylabel="Earnings", title=t)
		scatter!(ax, imputations.prediction[obs], SIS.earnings_top[obs]; color=:grey, markersize=4)
		scatter!(ax, imputations.prediction[to_impute], v[to_impute]; color=:black, markersize=5)
	end
	f
end

# ╔═╡ c8bdd75d-47da-4d14-8ce0-e6dc290d6c80
md" ###### Two-stage imputation, as if the work variables were not available: a logistic regression for positive earnings, then the regression on the square root scale for the positive values."

# ╔═╡ c69ca114-c6e2-497d-8e6c-b8355f96528e
two_stage = let
	obs = dropmissing(SIS, :earnings)
	obs.positive = Int.(obs.earnings .> 0)
	xs = [:male, :over65, :white, :immig, :educ_r, :any_ssi, :any_welfare, :any_charity]
	fit_positive = fit_logit(obs, :positive, xs; seed=3)
	fit_positive_sqrt = fit_lm(positive, :sqrt_earnings_top, xs; seed=4)
	(fit_positive = fit_positive, fit_positive_sqrt = fit_positive_sqrt, xs = xs)
end;

# ╔═╡ acdc5de3-6428-4508-8b29-8c333d2bcfd5
two_stage.fit_positive.ms

# ╔═╡ 1f02a4b2-c012-48b5-853d-96073aa4b87f
two_stage.fit_positive_sqrt.ms

# ╔═╡ 46c74468-5228-4f92-9a1c-8b38d89da6d7
earnings_two_stage = let
	rng = StableRNG(1753)
	s = 1
	fp, fs = two_stage.fit_positive, two_stage.fit_positive_sqrt
	X = Matrix{Float64}(SIS[:, two_stage.xs])
	p = invlogit.(fp.post.Intercept[s] .+ X * Vector(fp.post[s, string.(two_stage.xs)]))
	sign = rand(rng, nrow(SIS)) .< p
	pos = topcode((linpred(fs, SIS)[s, :] .+ fs.post.sigma[s] .* randn(rng, nrow(SIS))) .^ 2, 100)
	impute(SIS.earnings_top, sign .* pos)
end;

# ╔═╡ c6fe6b28-53f1-41a1-8740-8a3573c93e8e
(missing = sum(ismissing.(SIS.earnings)), imputed_zero = sum(earnings_two_stage[ismissing.(SIS.earnings)] .== 0))

# ╔═╡ fadda453-e03e-435e-9afb-a88a4fb1c691
md" ###### Multiple imputation: five random regression imputations from different draws, and the mean (topcoded) earnings combined across them:"

# ╔═╡ dbffd95e-aec9-4f7a-8fb3-59885500aa1a
let
	rng = StableRNG(1754)
	μ = linpred(fit_imp_2, SIS)
	estimates, ses = Float64[], Float64[]
	for m in 1:5
		s = rand(rng, axes(μ, 1))
		imp = topcode((μ[s, :] .+ fit_imp_2.post.sigma[s] .* randn(rng, nrow(SIS))) .^ 2, 100)
		e = impute(SIS.earnings_top, ifelse.(to_impute, imp, 0.0))
		push!(estimates, mean(e)); push!(ses, std(e) / sqrt(length(e)))
	end
	(estimates = round.(estimates; digits=2), combined = combine_imputations(estimates, ses),
		complete_case = mean(skipmissing(SIS.earnings_top)))
end

# ╔═╡ ddffe6ad-1f1f-43a1-9ab8-efd56adadeee
md" ###### Iterative regression imputation of earnings and interest income, each given the other and the fully observed predictors, starting from random imputations and taking one predictive draw per step (on the original scale, so some imputations can be negative):"

# ╔═╡ 87cddc7d-22a1-4e11-88ac-2901af536523
iterative = let
	rng = StableRNG(1755)
	d = copy(SIS)
	d.interest_imp = random_imp(SIS.interest; rng)
	d.earnings_imp = random_imp(SIS.earnings; rng)
	draw(fit) = linpred(fit, d)[1, :] .+ fit.post.sigma[1] .* randn(rng, nrow(d))
	for loop in 1:10
		fit1 = fit_lm(dropmissing(d, :earnings), :earnings, [:interest_imp; predictors]; seed=loop)
		d.earnings_imp = impute(d.earnings, draw(fit1))
		fit2 = fit_lm(dropmissing(d, :interest), :interest, [:earnings_imp; predictors]; seed=100 + loop)
		d.interest_imp = impute(d.interest, draw(fit2))
	end
	d
end;

# ╔═╡ bc4996a7-0c02-413a-b7ed-75cd2d6d297e
(earnings_negative = sum(iterative.earnings_imp .< 0), interest_negative = sum(iterative.interest_imp .< 0),
	mean_earnings_imputed = mean(iterative.earnings_imp[ismissing.(SIS.earnings)]),
	mean_earnings_observed = mean(skipmissing(SIS.earnings)))

# ╔═╡ 65038d1e-8a0a-4ef8-86aa-1f1f7b2c3a18
md" ###### These separate regressions need to be consistent with each other, and do not in general correspond to a joint model; checking histograms and scatterplots of observed and imputed values helps.

### 17.6 Nonignorable missing-data models.

###### The book's example, censored waiting times for death penalty appeals (figure 17.8), has no data in ROS-Examples and is not reproduced. The observed waiting time is yᵢ = zᵢ if zᵢ ≤ 1995 − tᵢ, and censored otherwise, where tᵢ is the year of sentencing."

# ╔═╡ Cell order:
# ╠═a0b73705-2669-4951-b521-8ee98332d19c
# ╠═4eb26c8b-c4d8-40fd-a0f5-ba92fceeacdb
# ╠═4b766b61-c286-4b90-aab4-63852f766653
# ╟─34f68df1-4c3b-4316-9fc5-f0ee13ad8bd7
# ╟─6ef543c7-764e-4120-91ec-65b54806db30
# ╟─a219ffb4-eb16-4fb2-ab04-81a4f964ad9c
# ╟─e609cf3c-1471-47b1-b905-191785badfa2
# ╠═7fe47c35-109c-481b-a2f7-80cdfa4db19f
# ╠═c2d00993-c034-48c5-a893-2541133588a2
# ╠═82ba9dc3-5e6e-4bb2-b4f7-62fbe20902d1
# ╠═f3be9398-2a02-409c-aa36-37ecbead3afa
# ╟─60f190f9-c7cb-48ba-825d-6e462c7549f4
# ╠═52dc53d2-a00d-4eaa-ab49-4dbfd3bf8862
# ╠═6d0d6718-bf25-4848-8b2a-ed6ad0041004
# ╠═35e8c118-ae1e-47dd-b04e-191a58f39cc3
# ╠═707eb952-b15b-43a7-91c9-e7a4375e3321
# ╟─ce7e7219-b9d3-48e1-9ed7-f088bbb21da4
# ╠═4765078b-12f2-4f5e-9b7d-2f41a30b29b7
# ╠═699a4c41-4691-4dfd-b236-fcd065678109
# ╠═cc54d146-9677-423e-bbe6-80a3aa6323c9
# ╟─a1918ef2-53a2-48cf-869f-c3517ff6bdff
# ╠═4413a2bd-0da4-43df-bf7a-668470dfd80d
# ╟─4bfba080-fba3-4a9e-bf4f-82eabe2f4dde
# ╠═a8c82b8f-ca08-4d2d-9be2-dfbcf98695bb
# ╟─e0c36bcc-47c2-42e7-a03b-9d60a6c43ba4
# ╠═06680523-2986-483c-b293-e55ef043f187
# ╟─f229cda3-d687-4d50-8c5f-ba1b9683767c
# ╠═7eace80d-9298-47da-8eb2-58164d03f478
# ╠═948e528a-1ce5-4fb6-8220-48c64974c3a9
# ╠═7b7542ae-ac37-49c3-8567-4d83538bb2f1
# ╟─f7470e51-acd3-4acc-b1ac-f662a4eaa12e
# ╠═2c27725d-50f1-4e9f-ab01-175c9d134ac6
# ╟─5e9f7974-9885-4ed9-b642-739f1c5d901b
# ╠═f8968daa-1da1-4b52-aa57-8a2c585d6d37
# ╠═89e49629-8741-463c-99f4-81684af4feb4
# ╠═16119af6-736e-4199-aa61-281739d49517
# ╟─44a79e5d-af50-46ed-a468-c3dd90a7b5ce
# ╠═d2e3a20d-c3d7-4d93-b6b6-c5085905d7c0
# ╠═699ee8a1-71dc-4256-877f-7327d073632e
# ╟─76451183-8d3d-4740-a0ac-92bb8e870166
# ╠═604fc6df-ee0b-4967-914d-ad6d04d517bf
# ╟─f0a7536d-ac19-4f36-a6ef-0b2b7844939c
# ╠═0a92b60b-16f0-4d03-a3ad-ab226f4fc065
# ╟─21b40f7f-3e5d-449e-8a60-1f138bd17b3a
# ╠═4596c67c-621e-4c8b-9be6-be1e23111713
# ╟─0acad766-290a-4b81-ae5a-7c9a53a4656b
# ╠═be1935ad-41e4-4f89-86ed-3ba0e31fa977
# ╟─c8bdd75d-47da-4d14-8ce0-e6dc290d6c80
# ╠═c69ca114-c6e2-497d-8e6c-b8355f96528e
# ╠═acdc5de3-6428-4508-8b29-8c333d2bcfd5
# ╠═1f02a4b2-c012-48b5-853d-96073aa4b87f
# ╠═46c74468-5228-4f92-9a1c-8b38d89da6d7
# ╠═c6fe6b28-53f1-41a1-8740-8a3573c93e8e
# ╟─fadda453-e03e-435e-9afb-a88a4fb1c691
# ╠═dbffd95e-aec9-4f7a-8fb3-59885500aa1a
# ╟─ddffe6ad-1f1f-43a1-9ab8-efd56adadeee
# ╠═87cddc7d-22a1-4e11-88ac-2901af536523
# ╠═bc4996a7-0c02-413a-b7ed-75cd2d6d297e
# ╟─65038d1e-8a0a-4ef8-86aa-1f1f7b2c3a18
