### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 48e9def0-97b4-419d-8a6a-b1c4865b34ea
using Pkg

# ╔═╡ 30b8fcf0-6d35-470b-b186-5c7d6b077840
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ d416205e-ffcb-4f4b-826a-354d2abe2c86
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

# ╔═╡ a67f64de-95d4-41a1-b72f-860784843dec
md"## See chapter 15 in Regression and Other Stories.

###### This notebook covers sections 15.7 and 15.8. Notebook 15.01 covers sections 15.1 to 15.3, notebook 15.02 sections 15.4 to 15.6."

# ╔═╡ 47bebc17-48fc-41c3-928a-5312cfa81042
md" ###### Widen the notebook."

# ╔═╡ 8d3026b9-6c65-45b7-9552-19c0272e0657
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

# ╔═╡ df5aeaea-7f70-468d-9015-aea386559ac6
md" ###### Stan models used here: logistic regression (as in chapters 13 and 14), linear regression (as in chapters 11 and 12) and probit regression, all with rstanarm's default priors, the count model of notebook 15.01, and a zero-inflated negative binomial model."

# ╔═╡ 3c2c539d-176d-471b-87dd-38f5ff28dc86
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

# ╔═╡ f713ba94-4434-4b8b-bcd2-af58ae9a45fa
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ c5514410-16ae-4b75-afbf-e0fa0d456b2b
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

# ╔═╡ 7019e3ec-781e-4252-8667-a9c4e91c82cd
stan11_lm = "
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
}
generated quantities {
	vector[N] log_lik;
	for (n in 1:N)
		log_lik[n] = normal_lpdf(y[n] | alpha + X[n] * beta, sigma);
}";

# ╔═╡ c6d036e5-7c8b-469f-a44b-84f45c53676a
m11_lm = StanModel("m11_lm", stan11_lm);

# ╔═╡ ac09e4fe-0783-4841-be8b-0526f11cf5b2
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m11_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	# draws × observations: the linear predictor and the log likelihood
	mu = post.Intercept .+ (isempty(xs) ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	(post = post[:, pars], ms = model_summary(post, pars), mu = mu, log_lik = Matrix(post[:, r"^log_lik"]))
end

# ╔═╡ 9ac0d2c6-7cf0-4c18-91f7-0480bd16bb5d
logit(p) = log(p / (1 - p))

# ╔═╡ 4a457992-9c75-44c5-8196-ef92b63d219f
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ 86f51003-1d91-4022-adf1-360b6e2075ce
jitter_binary(y; jitt=0.05) = [v == 0 ? rand(Uniform(0, jitt)) : rand(Uniform(1 - jitt, 1)) for v in y]

# ╔═╡ 9675fcbe-8a31-45a8-b858-11e1dd41d76a
function loo_summary(fit)
	elpd, loos, ks = psisloo(fit.log_lik)
	n = length(loos)
	(elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = sum(lppd(fit.log_lik)) - elpd, pareto_k = pk_qualify(ks), loos = loos)
end

# ╔═╡ 12483637-dd7b-440e-a36e-2be3a96eb229
md" ###### `compare_loos(a, b)`: the difference in elpd_loo of model b over model a, with its standard error (positive favours b)."

# ╔═╡ 9ffcd347-6cfb-4fc4-b9c0-fb843b8e7ceb
compare_loos(a, b) = (elpd_diff = sum(b.loos .- a.loos), se = sqrt(length(a.loos) * var(b.loos .- a.loos)))

# ╔═╡ 7a203b5d-ce5b-4a3a-8377-dd2c69962f35
md" ### 15.7 Constructive choice models.

###### Switching on distance, with logit and probit links:"

# ╔═╡ 39c79b98-54d0-4bcb-90f3-556ecfecb1f9
wells = CSV.read(ros_datadir("Arsenic", "wells.csv"), DataFrame);

# ╔═╡ d88eca56-9345-4dd3-8852-7dfb98ee8755
fit_logit_1 = fit_logit(wells, :switch, [:dist100]; seed=1);

# ╔═╡ a88a1af4-9d73-4127-b951-4c8128b81a30
fit_logit_1.ms

# ╔═╡ 66033037-9028-43d1-af9d-a25bb1b4b686
stan15_probit = "
data {
	int<lower=1> N;
	vector[N] x;
	array[N] int<lower=0, upper=1> y;
}
parameters {
	real alpha;
	real beta;
}
model {
	target += normal_lpdf(alpha + mean(x) * beta | 0, 2.5);
	beta ~ normal(0, 2.5 / sd(x));
	y ~ bernoulli(Phi(alpha + beta * x));
}";

# ╔═╡ e6b9f627-4d2c-4b90-a934-1738ccc5262a
fit_probit_1 = let
	m = StanModel("m15_probit1", stan15_probit)
	post = posterior_df(stan(m, Sample(); data=(N=nrow(wells), x=wells.dist100, y=wells.switch), seed=2))
	(post = post, ms = model_summary(post, ["alpha", "beta"]))
end;

# ╔═╡ 7ec6caef-dc8a-403d-b784-f0bb16088d28
fit_probit_1.ms

# ╔═╡ 1c81af13-295f-4c88-b389-96729416cad2
md" ###### If dᵢ = (aᵢ − bᵢ)/cᵢ, the net benefit of switching divided by the cost per distance, has a logistic(μ, σ) distribution, then Pr(switch) = logit⁻¹(μ/σ − x/σ). With a normal(μ, σ) distribution the same holds with Φ. Solving for μ and σ:"

# ╔═╡ 231e4190-6554-490e-a2df-357531eb1b4d
choice = let
	a, b = median(fit_logit_1.post.Intercept), median(fit_logit_1.post.dist100)
	ap, bp = median(fit_probit_1.post.alpha), median(fit_probit_1.post.beta)
	(logit = (mu = -a / b, sigma = -1 / b), probit = (mu = -ap / bp, sigma = -1 / bp))
end

# ╔═╡ dfa11a40-46a6-4099-8424-63a0ab71180d
md" ###### Figures 15.8 and 15.9: (a) the population distribution of d; (b) Pr(d > x) as a function of distance x (in 100 meters), dark over the range of the data. Top: logistic, bottom: normal."

# ╔═╡ fda1d2e9-7738-44aa-b3e2-7831c056dc76
let
	f = Figure(; size=(1100, 700))
	d = LinRange(-10, 10, 300)
	x = LinRange(-10, 10, 300)
	xr = LinRange(0, maximum(wells.dist100), 100)
	for (i, (dist, name)) in enumerate(((Logistic(choice.logit.mu, choice.logit.sigma), "Logistic"),
			(Normal(choice.probit.mu, choice.probit.sigma), "N(0, $(round(choice.probit.sigma; digits=1))²)")))
		ax1 = Axis(f[i, 1]; xlabel="d", title="$name population distribution for d", yticksvisible=false, yticklabelsvisible=false)
		lines!(ax1, d, pdf.(dist, d); color=:black)
		ax2 = Axis(f[i, 2]; xlabel="x", title="$(i == 1 ? "Logistic" : "Probit") Pr(d > x) as a function of x")
		lines!(ax2, x, ccdf.(dist, x); color=:grey)
		lines!(ax2, xr, ccdf.(dist, xr); color=:black, linewidth=3)
	end
	f
end

# ╔═╡ 0151aedc-66e3-4326-85cb-3d6f11e86459
md" ###### Figure 15.10: with benefit aᵢ·Asᵢ and cost bᵢ + cᵢxᵢ, household i switches when its arsenic level is above the line Asᵢ = (bᵢ + cᵢxᵢ)/aᵢ (here with a = 1, b = 0.5, c = 1)."

# ╔═╡ b89ed3f6-2d25-4385-98d0-6e46d01cf6fa
let
	a, b, c = 1, 0.5, 1
	f = Figure(; size=(600, 450))
	ax = Axis(f[1, 1]; xlabel="distance xᵢ to nearest safe well", ylabel="current arsenic level, Asᵢ",
		xticksvisible=false, xticklabelsvisible=false, yticksvisible=false, yticklabelsvisible=false)
	x = [0, 3]
	lines!(ax, x, (b .+ c .* x) ./ a; color=:black)
	text!(ax, 0.6, 2.5; text="Switch")
	text!(ax, 2.0, 0.8; text="Don't switch")
	text!(ax, 1.6, 2.0; text="slope = cᵢ/aᵢ", fontsize=11)
	limits!(ax, 0, 3, 0, 3.5)
	f
end

# ╔═╡ 3886676a-024b-4dc0-838f-29f1043d69ca
md" ### 15.8 Going beyond generalized linear models.

###### Earnings in two parts: first a logistic regression for Pr(earnings > 0), then a linear regression of log(earnings) for the positive earnings."

# ╔═╡ 17afc123-a796-42c8-a54e-36f5e18228fb
earnings = let
	e = CSV.read(ros_datadir("Earnings", "earnings.csv"), DataFrame)
	e.positive = Int.(e.earn .> 0)
	e
end;

# ╔═╡ d6c3fb39-341f-43a0-b273-95f2fe610606
fit_1a = fit_logit(earnings, :positive, [:height, :male]; seed=3);

# ╔═╡ 0a9e17de-09a5-4935-b28b-dc8228f3cad3
fit_1a.ms

# ╔═╡ 01d1e26e-ce2e-45b4-8809-a3e890c9041e
earnings_pos = let
	e = earnings[earnings.earn .> 0, :]
	e.log_earn = log.(e.earn)
	e
end;

# ╔═╡ 6c13d53c-87a9-4958-9233-1dd8175519d4
fit_1b = fit_lm(earnings_pos, :log_earn, [:height, :male]; seed=4);

# ╔═╡ d0f9d30a-74b8-4322-8e7a-6add3470205c
fit_1b.ms

# ╔═╡ 52c8f3ae-ad7d-4312-9b9a-21e42eb962f2
md" ###### For a 66-inch tall woman: the probability of positive earnings and, if positive, the predicted earnings. The book rounds the coefficients first, giving 0.84 and 10 800."

# ╔═╡ f6fba437-5808-4a1c-b84a-e6b72b51af08
let
	a = (median(fit_1a.post[:, p]) for p in ["Intercept", "height", "male"])
	b = [median(fit_1b.post[:, p]) for p in ["Intercept", "height", "male"]]
	a = collect(a)
	(pr_positive = invlogit(a[1] + a[2] * 66), earnings_if_positive = exp(b[1] + b[2] * 66),
		book_rounded = (invlogit(-2.97 + 0.07 * 66), exp(7.97 + 0.02 * 66)))
end

# ╔═╡ d96dd31d-b906-48eb-acad-96580e5b0447
md" ###### The predictive distribution of the earnings of a 68-inch tall woman, simulated in two steps for each draw: positive or not, then log earnings from the normal model:"

# ╔═╡ f87f4205-9709-490e-b2e0-0ea777f6ff57
pred_68 = let
	rng = StableRNG(158)
	p = invlogit.(fit_1a.post.Intercept .+ fit_1a.post.height .* 68)
	positive = rand(rng, length(p)) .< p
	log_earn = fit_1b.post.Intercept .+ fit_1b.post.height .* 68 .+ fit_1b.post.sigma .* randn(rng, length(p))
	ifelse.(positive, exp.(log_earn), 0.0)
end;

# ╔═╡ dc69bba2-9e18-4b6f-8add-09d07cf72db6
(zero = mean(pred_68 .== 0), median_if_positive = median(pred_68[pred_68 .> 0]), quantiles = quantile(pred_68, [0.1, 0.5, 0.9]))

# ╔═╡ b28440c1-7fb1-48c1-9275-5dff8d515253
md" ###### The book also mentions heteroscedastic models, models with asymptotes other than 0 and 1, and Tobit models, without fitting them.

###### The roaches: the negative binomial model of section 15.2, and a zero-inflated negative binomial model, in which an apartment has no roaches at all with a probability given by a second logistic regression."

# ╔═╡ 1fb15c45-0347-47a8-b001-3a1e826d51e2
md" ###### Count models use one Stan model for Poisson and negative binomial regression with rstanarm's default priors: normal(0, 2.5) for the intercept at the means of the predictors, normal(0, 2.5/sd(xₖ)) for the coefficients and exponential(1) for the reciprocal dispersion φ. `fit_count` returns the draws, a summary, the linear predictor and log likelihood (draws × observations), and `dist(η, s)`, the outcome distribution for draw s."

# ╔═╡ fba32726-d57b-41c9-8a00-8919c1071614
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

# ╔═╡ cd2289dc-d6c4-4bed-b08e-4ff44a333aeb
m15_count = StanModel("m15_count", stan15_count);

# ╔═╡ 9296985f-7e47-42e7-8db3-0e34011b06c8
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

# ╔═╡ ca096dc7-e1db-4274-88ca-20c0b6d2852e
function predict_counts(fit; rng=StableRNG(1))
	# one replicated dataset per draw (rows: draws, columns: observations)
	[rand(rng, fit.dist(fit.eta[s, i], s)) for s in axes(fit.eta, 1), i in axes(fit.eta, 2)]
end

# ╔═╡ cc977e34-b1dd-44b4-86cf-7e7839283fe2
roaches = let
	r = CSV.read(ros_datadir("Roaches", "roaches.csv"), DataFrame)
	r.roach100 = r.roach1 ./ 100
	r.logp1_roach1 = log.(r.roach1 .+ 1)
	r
end;

# ╔═╡ 81ed5924-aab3-4863-8409-5e69059e55cc
roach_nb = fit_count(roaches, :y, [:roach100, :treatment, :senior]; offset=log.(roaches.exposure2), nb=true, seed=5);

# ╔═╡ 75aa2bb4-9020-4d99-9970-331e61a977c3
md" ###### The zero-inflated model follows the book's `brm` call: log(roach1 + 1), treatment and senior in both parts, the offset in both parts, normal(0, 1) priors for the coefficients, and brms's default priors for the intercepts and the shape φ."

# ╔═╡ f35c20d1-b415-4a30-8398-f5681af85630
stan15_zinb = "
data {
	int<lower=1> N;
	int<lower=0> K;
	matrix[N, K] X;
	array[N] int<lower=0> y;
	vector[N] log_exposure;
}
parameters {
	real alpha;                      // count part
	vector[K] beta;
	real alpha_zi;                   // zero-inflation part: logit of Pr(no roaches at all)
	vector[K] gamma;
	real<lower=0> phi;
}
model {
	vector[N] eta = log_exposure + alpha + X * beta;
	vector[N] zi = log_exposure + alpha_zi + X * gamma;
	alpha ~ student_t(3, 0, 2.5);
	alpha_zi ~ logistic(0, 1);
	beta ~ normal(0, 1);
	gamma ~ normal(0, 1);
	phi ~ gamma(0.01, 0.01);
	for (n in 1:N) {
		if (y[n] == 0)
			target += log_sum_exp(log_inv_logit(zi[n]), log1m_inv_logit(zi[n]) + neg_binomial_2_log_lpmf(0 | eta[n], phi));
		else
			target += log1m_inv_logit(zi[n]) + neg_binomial_2_log_lpmf(y[n] | eta[n], phi);
	}
}
generated quantities {
	vector[N] log_lik;
	array[N] int yrep;
	{
		vector[N] eta = log_exposure + alpha + X * beta;
		vector[N] zi = log_exposure + alpha_zi + X * gamma;
		for (n in 1:N) {
			if (y[n] == 0)
				log_lik[n] = log_sum_exp(log_inv_logit(zi[n]), log1m_inv_logit(zi[n]) + neg_binomial_2_log_lpmf(0 | eta[n], phi));
			else
				log_lik[n] = log1m_inv_logit(zi[n]) + neg_binomial_2_log_lpmf(y[n] | eta[n], phi);
			// cap the linear predictor so that the simulation stays within integer range
			yrep[n] = bernoulli_logit_rng(zi[n]) ? 0 : neg_binomial_2_log_rng(fmin(eta[n], 20), phi);
		}
	}
}";

# ╔═╡ e0bd7612-9bd4-4147-a88f-9d067949ed08
roach_zinb = let
	m = StanModel("m15_zinb", stan15_zinb)
	xs = [:logp1_roach1, :treatment, :senior]
	data = (N=nrow(roaches), K=3, X=Matrix{Float64}(roaches[:, xs]), y=roaches.y, log_exposure=log.(roaches.exposure2))
	post = posterior_df(stan(m, Sample(); data, seed=6))
	pars = ["alpha"; "beta." .* string.(1:3); "alpha_zi"; "gamma." .* string.(1:3); "phi"]
	(post = post, ms = model_summary(post, pars), log_lik = Matrix(post[:, r"^log_lik"]), yrep = Matrix(post[:, r"^yrep"]))
end;

# ╔═╡ 5545bf4c-a34a-4d6f-80ce-704753cac121
md" ###### beta: log(roach1 + 1), treatment and senior in the count part; gamma: the same in the zero-inflation part."

# ╔═╡ fd2cc3d5-1029-498d-9f12-7b71f5b3c4e0
roach_zinb.ms

# ╔═╡ 3ce55677-e7a2-4d06-aa0c-5fda39d87aff
md" ###### LOO comparison with the negative binomial model (positive favours the zero-inflated model):"

# ╔═╡ 57d40d54-fc7a-45cf-9b72-50447c38cf7b
loo_nb, loo_zinb = loo_summary(roach_nb), loo_summary(roach_zinb);

# ╔═╡ 1f4033b6-333b-46f8-83c0-0e6b0a0c995f
(elpd_loo_nb = loo_nb.elpd_loo, elpd_loo_zinb = loo_zinb.elpd_loo, compare = compare_loos(loo_nb, loo_zinb), pareto_k_zinb = loo_zinb.pareto_k)

# ╔═╡ 418ae948-ca3b-4f2a-aeda-d0f3c32e11cf
function ppc_density!(ax, y, yrep; nrep=100, rng=StableRNG(3))
	for s in rand(rng, axes(yrep, 1), nrep)
		k = kde(log10.(yrep[s, :] .+ 1))
		lines!(ax, k.x, k.density; color=(:grey, 0.3), linewidth=0.5)
	end
	k = kde(log10.(y .+ 1))
	lines!(ax, k.x, k.density; color=:black, linewidth=2)
end

# ╔═╡ 8d457955-fe0a-40f7-be89-10c5a84927cd
md" ###### Figure 15.11: the data (black) against 100 replications from the zero-inflated negative binomial model (grey). Compare with figure 15.3 in notebook 15.01."

# ╔═╡ 4c294e04-42e8-4925-ac89-dbf3b9129a0b
let
	f = Figure(; size=(700, 450))
	ax = Axis(f[1, 1]; xlabel="log10(y+1)", title="zero-inflated negative-binomial")
	ppc_density!(ax, roaches.y, roach_zinb.yrep)
	xlims!(ax, -0.5, 4)
	f
end

# ╔═╡ 5fa39c5f-4a95-4014-84fc-e1b5a62185b2
md" ###### The proportion of zeros and the largest count in the replications:"

# ╔═╡ 2a5298ff-a814-4bc7-b13d-cabbe39f21e3
(observed_zeros = mean(roaches.y .== 0), replicated_zeros = mean(roach_zinb.yrep .== 0), max_count_replications = maximum(roach_zinb.yrep))

# ╔═╡ Cell order:
# ╠═48e9def0-97b4-419d-8a6a-b1c4865b34ea
# ╠═30b8fcf0-6d35-470b-b186-5c7d6b077840
# ╠═d416205e-ffcb-4f4b-826a-354d2abe2c86
# ╟─a67f64de-95d4-41a1-b72f-860784843dec
# ╟─47bebc17-48fc-41c3-928a-5312cfa81042
# ╟─8d3026b9-6c65-45b7-9552-19c0272e0657
# ╟─df5aeaea-7f70-468d-9015-aea386559ac6
# ╠═3c2c539d-176d-471b-87dd-38f5ff28dc86
# ╠═f713ba94-4434-4b8b-bcd2-af58ae9a45fa
# ╠═c5514410-16ae-4b75-afbf-e0fa0d456b2b
# ╠═7019e3ec-781e-4252-8667-a9c4e91c82cd
# ╠═c6d036e5-7c8b-469f-a44b-84f45c53676a
# ╠═ac09e4fe-0783-4841-be8b-0526f11cf5b2
# ╠═9ac0d2c6-7cf0-4c18-91f7-0480bd16bb5d
# ╠═4a457992-9c75-44c5-8196-ef92b63d219f
# ╠═86f51003-1d91-4022-adf1-360b6e2075ce
# ╠═9675fcbe-8a31-45a8-b858-11e1dd41d76a
# ╟─12483637-dd7b-440e-a36e-2be3a96eb229
# ╠═9ffcd347-6cfb-4fc4-b9c0-fb843b8e7ceb
# ╟─7a203b5d-ce5b-4a3a-8377-dd2c69962f35
# ╠═39c79b98-54d0-4bcb-90f3-556ecfecb1f9
# ╠═d88eca56-9345-4dd3-8852-7dfb98ee8755
# ╠═a88a1af4-9d73-4127-b951-4c8128b81a30
# ╠═66033037-9028-43d1-af9d-a25bb1b4b686
# ╠═e6b9f627-4d2c-4b90-a934-1738ccc5262a
# ╠═7ec6caef-dc8a-403d-b784-f0bb16088d28
# ╟─1c81af13-295f-4c88-b389-96729416cad2
# ╠═231e4190-6554-490e-a2df-357531eb1b4d
# ╟─dfa11a40-46a6-4099-8424-63a0ab71180d
# ╠═fda1d2e9-7738-44aa-b3e2-7831c056dc76
# ╟─0151aedc-66e3-4326-85cb-3d6f11e86459
# ╠═b89ed3f6-2d25-4385-98d0-6e46d01cf6fa
# ╟─3886676a-024b-4dc0-838f-29f1043d69ca
# ╠═17afc123-a796-42c8-a54e-36f5e18228fb
# ╠═d6c3fb39-341f-43a0-b273-95f2fe610606
# ╠═0a9e17de-09a5-4935-b28b-dc8228f3cad3
# ╠═01d1e26e-ce2e-45b4-8809-a3e890c9041e
# ╠═6c13d53c-87a9-4958-9233-1dd8175519d4
# ╠═d0f9d30a-74b8-4322-8e7a-6add3470205c
# ╟─52c8f3ae-ad7d-4312-9b9a-21e42eb962f2
# ╠═f6fba437-5808-4a1c-b84a-e6b72b51af08
# ╟─d96dd31d-b906-48eb-acad-96580e5b0447
# ╠═f87f4205-9709-490e-b2e0-0ea777f6ff57
# ╠═dc69bba2-9e18-4b6f-8add-09d07cf72db6
# ╟─b28440c1-7fb1-48c1-9275-5dff8d515253
# ╟─1fb15c45-0347-47a8-b001-3a1e826d51e2
# ╠═fba32726-d57b-41c9-8a00-8919c1071614
# ╠═cd2289dc-d6c4-4bed-b08e-4ff44a333aeb
# ╠═9296985f-7e47-42e7-8db3-0e34011b06c8
# ╠═ca096dc7-e1db-4274-88ca-20c0b6d2852e
# ╠═cc977e34-b1dd-44b4-86cf-7e7839283fe2
# ╠═81ed5924-aab3-4863-8409-5e69059e55cc
# ╟─75aa2bb4-9020-4d99-9970-331e61a977c3
# ╠═f35c20d1-b415-4a30-8398-f5681af85630
# ╠═e0bd7612-9bd4-4147-a88f-9d067949ed08
# ╟─5545bf4c-a34a-4d6f-80ce-704753cac121
# ╠═fd2cc3d5-1029-498d-9f12-7b71f5b3c4e0
# ╟─3ce55677-e7a2-4d06-aa0c-5fda39d87aff
# ╠═57d40d54-fc7a-45cf-9b72-50447c38cf7b
# ╠═1f4033b6-333b-46f8-83c0-0e6b0a0c995f
# ╠═418ae948-ca3b-4f2a-aeda-d0f3c32e11cf
# ╟─8d457955-fe0a-40f7-be89-10c5a84927cd
# ╠═4c294e04-42e8-4925-ac89-dbf3b9129a0b
# ╟─5fa39c5f-4a95-4014-84fc-e1b5a62185b2
# ╠═2a5298ff-a814-4bc7-b13d-cabbe39f21e3
