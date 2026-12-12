### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7ac6aebb-877d-4e4c-a4c6-b079b80899bf
using Pkg

# ╔═╡ 3c55329d-b5ff-4f2b-b148-2e140cc61516
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 32dcf30f-f658-458b-bc8f-4ec803b8f37b
begin
	# Specific to this notebook
	using GLM

	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 717180c6-bb27-48ee-8ccf-e57ee809799f
md"## See chapter 13 in Regression and Other Stories.

###### This notebook covers sections 13.1 to 13.6. Notebook 13.02 covers section 13.7."

# ╔═╡ ce2d72b5-838f-440f-9401-59d3921646a2
md" ###### Widen the notebook."

# ╔═╡ 45596e97-67f1-4127-98ab-b17715a62db2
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

# ╔═╡ e469e12f-61c6-4e64-9ac7-91593f46dc6a
md" ###### All fits use one Stan model for logistic regression with rstanarm's default weakly informative priors (normal(0, 2.5) for the intercept at the means of the predictors, normal(0, 2.5/sd(xₖ)) for the coefficients), unless other priors are given. `fit_logit` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ 99cd7b63-7dcf-4457-a957-3fb07bbd61ca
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

# ╔═╡ 29bf93cf-cf1e-4481-9fd0-7a4e7f0de499
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ 3c9373af-09c7-44c9-bbc1-463f89f8812a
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

# ╔═╡ a6949e45-4f0e-4457-9c1f-82fa218ad8db
logit(p) = log(p / (1 - p))

# ╔═╡ 379c812f-f532-4f33-82df-19aa63b8ba4b
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ 405dd346-a31e-40ca-a883-12488d11ff42
jitter_binary(y; jitt=0.05) = [v == 0 ? rand(Uniform(0, jitt)) : rand(Uniform(1 - jitt, 1)) for v in y]

# ╔═╡ 45465278-7cb3-4864-b01b-75d4687adbd4
md" ### 13.1 Logistic regression with a single predictor.

###### Figure 13.1: (a) the inverse logit function; (b) the curve logit⁻¹(−1.40 + 0.33x), which reaches 0.5 at x = 1.40/0.33 = 4.2."

# ╔═╡ 978a2211-a990-4ce4-8d24-0a237f8a80ad
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="y = logit⁻¹(x)", xlabel="x", ylabel="y")
	x = LinRange(-6, 6, 200)
	lines!(ax1, x, invlogit.(x); color=:black, linewidth=2)
	vlines!(ax1, [0]; color=:grey, linestyle=:dot)
	ax2 = Axis(f[1, 2]; title="y = logit⁻¹(−1.40 + 0.33x)", xlabel="x", ylabel="y")
	x = LinRange(-15, 25, 200)
	lines!(ax2, x, invlogit.(-1.40 .+ 0.33 .* x); color=:black, linewidth=2)
	vlines!(ax2, [1.40 / 0.33]; color=:grey, linestyle=:dot)
	f
end

# ╔═╡ 9804bebb-3d98-4d2e-bcaf-70e6e8b2e29e
md" ###### Presidential preference and income (1 = poor to 5 = rich) in the 1992 National Election Study: rvote = 1 for Bush and 0 for Clinton supporters; other respondents are left out."

# ╔═╡ e71fff13-e8d9-4bd7-88af-e232f6357d46
nes = CSV.read(ros_datadir("NES", "nes.csv"), DataFrame; missingstring="NA");

# ╔═╡ 1f84236a-d693-44c5-89a8-68e372561859
function two_party(df, yr)
	d = dropmissing(df[df.year .== yr, [:income, :rvote, :dvote]])
	d = d[d.rvote .+ d.dvote .== 1, :]
	DataFrame(income = Float64.(d.income), rvote = Int.(d.rvote))
end

# ╔═╡ d8e920d7-b942-41ad-9377-bdd8afc56334
nes92 = two_party(nes, 1992);

# ╔═╡ 87247bba-e255-4e02-928f-febd8e60de9b
(n = nrow(nes92), bush = sum(nes92.rvote), clinton = nrow(nes92) - sum(nes92.rvote))

# ╔═╡ f412a81d-fbca-4902-8eab-2eb33654feee
fit_1 = fit_logit(nes92, :rvote, [:income]);

# ╔═╡ 0d9b389e-ee8c-4fbb-a43f-d1a57c2ace91
fit_1.ms

# ╔═╡ bb6e889c-95cb-4503-9372-90ebb7b3b479
md" ###### Maximum likelihood with GLM gives almost the same estimates:"

# ╔═╡ f94874e7-43da-4673-9886-2b4a745b1b73
coeftable(glm(@formula(rvote ~ income), nes92, Binomial(), LogitLink()))

# ╔═╡ 576b97ef-e83a-4356-ab92-3fefd8f8f9db
md" ###### Figure 13.2: (a) the fitted curve, thick in the range of the data; (b) the fit with 20 posterior draws."

# ╔═╡ de97026d-b75c-41c9-afb4-3d517f24a132
let
	p = fit_1.post
	a, b = median(p.Intercept), median(p.income)
	xj = nes92.income .+ rand(Uniform(-0.15, 0.15), nrow(nes92))
	yj = jitter_binary(nes92.rvote)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Income", ylabel="Pr (Republican vote)", xticks=1:5)
	x = LinRange(-2, 8, 100)
	lines!(ax1, x, invlogit.(a .+ b .* x); color=:black, linewidth=1)
	x = LinRange(1, 5, 50)
	lines!(ax1, x, invlogit.(a .+ b .* x); color=:black, linewidth=3)
	scatter!(ax1, xj, yj; markersize=2, color=:black)
	ax2 = Axis(f[1, 2]; xlabel="Income", ylabel="Pr (Republican vote)", xticks=1:5)
	for s in rand(1:nrow(p), 20)
		lines!(ax2, x, invlogit.(p.Intercept[s] .+ p.income[s] .* x); color=:grey70, linewidth=1)
	end
	lines!(ax2, x, invlogit.(a .+ b .* x); color=:black, linewidth=2)
	scatter!(ax2, xj, yj; markersize=2, color=:black)
	f
end

# ╔═╡ 0ca5c7fe-de06-4f68-aeac-8c6440499990
md" ### 13.2 Interpreting logistic regression coefficients and the divide-by-4 rule.

###### The curve is steepest where it crosses 0.5, and there its slope is β/4. So a difference of 1 in x corresponds to at most about a β/4 difference in probability. Exponentiated coefficients are odds ratios: a difference of 1 in x multiplies the odds by exp(β)."

# ╔═╡ 1a896f08-41ac-4948-91de-92fa75c3d496
let
	a, b = [summary_value(fit_1.ms, p, :median) for p in ["Intercept", "income"]]
	se = summary_value(fit_1.ms, "income", :mad_sd)
	x̄ = mean(nes92.income)
	(divide_by_4 = b / 4, slope_at_mean_income = b * invlogit(a + b * x̄) * (1 - invlogit(a + b * x̄)),
		difference_income_2_vs_3 = invlogit(a + 3b) - invlogit(a + 2b), odds_ratio = exp(b),
		interval_2se = (b - 2se, b + 2se))
end

# ╔═╡ d79d2181-685d-4079-a1a7-dd6584090fb9
md" ###### Figure 13.4: the income coefficient (±1 standard error) in separate logistic regressions for each presidential election year."

# ╔═╡ 57399241-bc1e-4ca9-a33d-b337943ff3b5
income_by_year = let
	rows = []
	for yr in 1952:4:2000
		d = two_party(nes, yr)
		nrow(d) == 0 && continue
		ms = fit_logit(d, :rvote, [:income]).ms
		push!(rows, (year = yr, n = nrow(d), coef = summary_value(ms, "income", :median), se = summary_value(ms, "income", :mad_sd)))
	end
	DataFrame(rows)
end

# ╔═╡ c933f233-1f22-472f-adcb-98fcbd095944
let
	d = income_by_year
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Year", ylabel="Coefficient of income")
	hlines!(ax, [0]; color=:grey, linestyle=:dash)
	rangebars!(ax, d.year, d.coef .- d.se, d.coef .+ d.se; color=:black)
	scatter!(ax, d.year, d.coef; color=:black)
	f
end

# ╔═╡ 5b016655-d440-48ed-8997-bfa7693b9483
md" ### 13.3 Predictions and comparisons.

###### For a new person with income level 5: the point prediction, the linear predictor, the predicted probability (`posterior_epred` in R) and a predicted vote (`posterior_predict`)."

# ╔═╡ 105f618d-b582-4a18-b0a6-55f4592de6a1
let
	(; Intercept, income) = fit_1.post
	linpred = Intercept .+ income .* 5
	epred = invlogit.(linpred)
	postpred = rand.(Bernoulli.(epred))
	(point = invlogit(median(Intercept) + median(income) * 5), linpred_median = median(linpred),
		epred_mean = mean(epred), epred_sd = std(epred), postpred_mean = mean(postpred))
end

# ╔═╡ 9472118c-25b6-4523-a5d4-ac04baa42154
md" ###### Five new people with incomes 1 to 5: the probability that Bush is more popular at income 5 than at 4, a 95% interval for that difference, and the probability that at least three of the five support Bush."

# ╔═╡ c7717b8d-693e-4e8f-bff4-5b4d7c05ca51
let
	(; Intercept, income) = fit_1.post
	epred = invlogit.(Intercept .+ income .* (1:5)')
	postpred = rand.(Bernoulli.(epred))
	total = vec(sum(postpred; dims=2))
	(prob_5_above_4 = mean(epred[:, 5] .> epred[:, 4]), interval_5_minus_4 = quantile(epred[:, 5] .- epred[:, 4], [0.025, 0.975]),
		prob_at_least_3 = mean(total .>= 3))
end

# ╔═╡ df57ade1-4a24-46eb-a523-158cf02a9fd1
md" ###### Logistic regression with only an intercept estimates a proportion. 10 of 50 people test positive (classical estimate 0.20 ± 0.06):"

# ╔═╡ 252a7b35-0b0d-4f3f-aec8-31c82881ceb3
simple_1 = fit_logit(DataFrame(y = [zeros(Int, 40); ones(Int, 10)]), :y, Symbol[]);

# ╔═╡ af79dcdd-c121-4231-9774-4c1aa1da87fa
let
	p = invlogit.(simple_1.post.Intercept)
	(intercept = summary_value(simple_1.ms, "Intercept", :median), se = summary_value(simple_1.ms, "Intercept", :mad_sd),
		epred_mean = mean(p), epred_sd = std(p))
end

# ╔═╡ 095e2b3b-df84-4587-825c-b7b345b58efc
md" ###### Data on the boundary: 0 of 50 test positive. The interval logit⁻¹(a ± 2 se) is close to the classical (0, 0.09):"

# ╔═╡ d816bb3b-e4e9-48e8-bcd6-4fb5bf380af8
simple_2 = fit_logit(DataFrame(y = zeros(Int, 50)), :y, Symbol[]);

# ╔═╡ 66dc1a5b-2547-4b04-b913-b93b84fc28e1
let
	a, se = summary_value(simple_2.ms, "Intercept", :median), summary_value(simple_2.ms, "Intercept", :mad_sd)
	p̂ = 2 / 54
	(intercept = a, se = se, interval = invlogit.([a - 2se, a + 2se]), classical = (max(0, p̂ - 2sqrt(p̂ * (1 - p̂) / 54)), p̂ + 2sqrt(p̂ * (1 - p̂) / 54)))
end

# ╔═╡ 12a0d775-20a1-4431-a5c3-ad46cf49d420
md" ###### A single binary predictor compares two proportions: 10 of 50 in population A and 20 of 60 in population B (classical difference 0.13 ± 0.08)."

# ╔═╡ 76235017-5853-46e6-a29b-a06baaf40de3
simple_3 = fit_logit(DataFrame(x = [zeros(50); ones(60)], y = [zeros(Int, 40); ones(Int, 10); zeros(Int, 40); ones(Int, 20)]), :y, [:x]);

# ╔═╡ 5ca24a37-3ec6-4b21-8f39-18df6e5a0495
simple_3.ms

# ╔═╡ e12770a6-f064-4bb7-bf3f-35df3e07fd83
let
	(; Intercept, x) = simple_3.post
	diff = invlogit.(Intercept .+ x) .- invlogit.(Intercept)
	(diff_mean = mean(diff), diff_sd = std(diff))
end

# ╔═╡ 76b31f6c-6f09-44cc-8c1d-0448fb00c8ac
md" ### 13.4 Latent-data formulation.

###### yᵢ = 1 if zᵢ > 0, where zᵢ = Xᵢβ + εᵢ and ε has the logistic distribution. Figure 13.5: the logistic density, whose maximum 0.25 is the maximum slope of the inverse logit. Figure 13.6: the latent zᵢ for income level 1, with linear predictor −1.40 + 0.33 = −1.07; the shaded area is Pr(yᵢ = 1) = logit⁻¹(−1.07) = 0.26."

# ╔═╡ 871ad359-456f-4216-abea-a5616c4ecf20
let
	x = LinRange(-6, 6, 300)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="Logistic probability density function")
	lines!(ax1, x, pdf.(Logistic(), x); color=:black, linewidth=2)
	ax2 = Axis(f[1, 2]; title="Latent variable formulation of logit")
	μ = -1.40 + 0.33
	xs = x[x .> 0]
	band!(ax2, xs, zeros(length(xs)), pdf.(Logistic(μ), xs); color=:grey80)
	lines!(ax2, x, pdf.(Logistic(μ), x); color=:black, linewidth=2)
	vlines!(ax2, [0]; color=:black)
	f
end

# ╔═╡ 5329c3da-05dd-461b-9741-916802911238
(pr_y1 = 1 - cdf(Logistic(-1.07), 0),)

# ╔═╡ aeaaf779-d450-4f01-9a6e-c1545b0d5593
md" ###### The logistic distribution is close to a normal with sd 1.6, which is why a latent normal model with σ fixed at 1.6 (probit regression, rescaled) gives almost the same fit. σ itself cannot be estimated from binary data: multiplying β and σ by the same constant leaves Pr(y = 1) unchanged."

# ╔═╡ 6cd7f7d1-fe09-43a7-9887-6d4f4c874e94
md" ### 13.5 Maximum likelihood and Bayesian inference for logistic regression.

###### A simulation study with a = −2, b = 0.8 and x uniform on (−1, 1): maximum likelihood (GLM) against a Bayes fit with the prior b ~ normal(0.5, 0.5), for n = 10, 100 and 1000. With little data the Bayes estimate stays near the prior; with much data both agree. Each run gives different numbers, as in the book."

# ╔═╡ 19741dc0-5e9d-4c34-a598-7e4c2cd95a11
function bayes_sim(n; a=-2, b=0.8, seed=nothing)
	rng = isnothing(seed) ? Random.default_rng() : MersenneTwister(seed)
	x = rand(rng, Uniform(-1, 1), n)
	z = a .+ b .* x .+ rand(rng, Logistic(), n)
	fake = DataFrame(x = x, y = Int.(z .> 0))
	ml = coeftable(glm(@formula(y ~ x), fake, Binomial(), LogitLink()))
	ms = fit_logit(fake, :y, [:x]; beta_mu=0.5, beta_sd=0.5).ms
	(n = n, glm_a = ml.cols[1][1], glm_a_se = ml.cols[2][1], glm_b = ml.cols[1][2], glm_b_se = ml.cols[2][2],
		bayes_a = summary_value(ms, "Intercept", :median), bayes_a_sd = summary_value(ms, "Intercept", :mad_sd),
		bayes_b = summary_value(ms, "x", :median), bayes_b_sd = summary_value(ms, "x", :mad_sd))
end

# ╔═╡ 0e9ef12b-4b47-4354-a41a-feca3b8634d2
DataFrame([bayes_sim(n; seed=n) for n in [10, 100, 1000]])

# ╔═╡ 07ca8d40-d44b-4384-abe2-9d526dceb220
md" ### 13.6 Cross validation and log score for logistic regression.

###### The log score is the sum of log Pr(yᵢ) under the model. For the 1992 survey: a coin-flip model, a constant probability (an intercept-only logistic regression), and the model with income."

# ╔═╡ 68f68834-93fd-43fa-92df-0869a9b74dbe
fit_1a = fit_logit(nes92, :rvote, Symbol[]);

# ╔═╡ 388c0ec7-e1e2-4d4a-9d80-bb42bded955c
logscore(eta, y) = sum(y .* log.(invlogit.(eta)) .+ (1 .- y) .* log.(1 .- invlogit.(eta)))

# ╔═╡ 6bbcc0ba-7a90-4f9d-9fcf-25e745b8536a
let
	y = nes92.rvote
	a = median(fit_1a.post.Intercept)
	eta_1 = vec(median(fit_1.eta; dims=1))
	(null_model = nrow(nes92) * log(0.5), intercept = a, constant_probability = invlogit(a),
		logscore_1a = logscore(fill(a, length(y)), y), logscore_1 = logscore(eta_1, y))
end

# ╔═╡ 14899b05-4fc2-4298-98db-08d80dcfd196
md" ###### PSIS-LOO for the model with income; elpd_loo is about 2 lower than the within-sample log score, as the model has 2 parameters:"

# ╔═╡ dcf6170d-11e9-47f5-8e50-12131c0ed0e9
let
	elpd, loos, ks = psisloo(fit_1.log_lik)
	n = length(loos)
	(elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = sum(lppd(fit_1.log_lik)) - elpd, looic = -2elpd, pareto_k = pk_qualify(ks))
end

# ╔═╡ Cell order:
# ╠═7ac6aebb-877d-4e4c-a4c6-b079b80899bf
# ╠═3c55329d-b5ff-4f2b-b148-2e140cc61516
# ╠═32dcf30f-f658-458b-bc8f-4ec803b8f37b
# ╟─717180c6-bb27-48ee-8ccf-e57ee809799f
# ╟─ce2d72b5-838f-440f-9401-59d3921646a2
# ╟─45596e97-67f1-4127-98ab-b17715a62db2
# ╟─e469e12f-61c6-4e64-9ac7-91593f46dc6a
# ╠═99cd7b63-7dcf-4457-a957-3fb07bbd61ca
# ╠═29bf93cf-cf1e-4481-9fd0-7a4e7f0de499
# ╠═3c9373af-09c7-44c9-bbc1-463f89f8812a
# ╠═a6949e45-4f0e-4457-9c1f-82fa218ad8db
# ╠═379c812f-f532-4f33-82df-19aa63b8ba4b
# ╠═405dd346-a31e-40ca-a883-12488d11ff42
# ╟─45465278-7cb3-4864-b01b-75d4687adbd4
# ╠═978a2211-a990-4ce4-8d24-0a237f8a80ad
# ╟─9804bebb-3d98-4d2e-bcaf-70e6e8b2e29e
# ╠═e71fff13-e8d9-4bd7-88af-e232f6357d46
# ╠═1f84236a-d693-44c5-89a8-68e372561859
# ╠═d8e920d7-b942-41ad-9377-bdd8afc56334
# ╠═87247bba-e255-4e02-928f-febd8e60de9b
# ╠═f412a81d-fbca-4902-8eab-2eb33654feee
# ╠═0d9b389e-ee8c-4fbb-a43f-d1a57c2ace91
# ╟─bb6e889c-95cb-4503-9372-90ebb7b3b479
# ╠═f94874e7-43da-4673-9886-2b4a745b1b73
# ╟─576b97ef-e83a-4356-ab92-3fefd8f8f9db
# ╠═de97026d-b75c-41c9-afb4-3d517f24a132
# ╟─0ca5c7fe-de06-4f68-aeac-8c6440499990
# ╠═1a896f08-41ac-4948-91de-92fa75c3d496
# ╟─d79d2181-685d-4079-a1a7-dd6584090fb9
# ╠═57399241-bc1e-4ca9-a33d-b337943ff3b5
# ╠═c933f233-1f22-472f-adcb-98fcbd095944
# ╟─5b016655-d440-48ed-8997-bfa7693b9483
# ╠═105f618d-b582-4a18-b0a6-55f4592de6a1
# ╟─9472118c-25b6-4523-a5d4-ac04baa42154
# ╠═c7717b8d-693e-4e8f-bff4-5b4d7c05ca51
# ╟─df57ade1-4a24-46eb-a523-158cf02a9fd1
# ╠═252a7b35-0b0d-4f3f-aec8-31c82881ceb3
# ╠═af79dcdd-c121-4231-9774-4c1aa1da87fa
# ╟─095e2b3b-df84-4587-825c-b7b345b58efc
# ╠═d816bb3b-e4e9-48e8-bcd6-4fb5bf380af8
# ╠═66dc1a5b-2547-4b04-b913-b93b84fc28e1
# ╟─12a0d775-20a1-4431-a5c3-ad46cf49d420
# ╠═76235017-5853-46e6-a29b-a06baaf40de3
# ╠═5ca24a37-3ec6-4b21-8f39-18df6e5a0495
# ╠═e12770a6-f064-4bb7-bf3f-35df3e07fd83
# ╟─76b31f6c-6f09-44cc-8c1d-0448fb00c8ac
# ╠═871ad359-456f-4216-abea-a5616c4ecf20
# ╠═5329c3da-05dd-461b-9741-916802911238
# ╟─aeaaf779-d450-4f01-9a6e-c1545b0d5593
# ╟─6cd7f7d1-fe09-43a7-9887-6d4f4c874e94
# ╠═19741dc0-5e9d-4c34-a598-7e4c2cd95a11
# ╠═0e9ef12b-4b47-4354-a41a-feca3b8634d2
# ╟─07ca8d40-d44b-4384-abe2-9d526dceb220
# ╠═68f68834-93fd-43fa-92df-0869a9b74dbe
# ╠═388c0ec7-e1e2-4d4a-9d80-bb42bded955c
# ╠═6bbcc0ba-7a90-4f9d-9fcf-25e745b8536a
# ╟─14899b05-4fc2-4298-98db-08d80dcfd196
# ╠═dcf6170d-11e9-47f5-8e50-12131c0ed0e9
