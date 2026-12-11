### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b18ca575-6ab7-46db-80a8-e901c2f4da99
using Pkg

# ╔═╡ 9b46bb88-f171-44c2-b355-fb785c188ad7
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 42dd5bdf-3548-4f82-9455-c7048c05b89b
begin
	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 8ee80674-3d10-4f38-8fb8-efa7cb3480c1
md"## See chapter 11 in Regression and Other Stories.

###### This notebook covers sections 11.6 to 11.8. Notebook 11.01 covers sections 11.1 to 11.5."

# ╔═╡ 01b2d5e8-af9b-4436-a383-479f77865c59
md" ###### Widen the notebook."

# ╔═╡ 20b60339-6f77-4a87-b6d4-6163416eb116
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

# ╔═╡ 08860b3f-1667-4a87-8a9d-75cde49a9a3f
md" ###### All fits use one Stan model for linear regression with rstanarm's default weakly informative priors, so the results can be compared with the book's `stan_glm` output. `fit_lm` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ 25dde4c5-f2f2-47e5-b952-83d628560ef3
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

# ╔═╡ 615fb08d-cc7a-45bf-835d-90f1cc14dc15
m11_lm = StanModel("m11_lm", stan11_lm);

# ╔═╡ 63710ace-ba64-4fff-bb99-db84ba1b1952
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m11_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	# draws × observations: the linear predictor and the log likelihood
	mu = post.Intercept .+ (isempty(xs) ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	(post = post[:, pars], ms = model_summary(post, pars), mu = mu, log_lik = Matrix(post[:, r"^log_lik"]))
end

# ╔═╡ 725c74a3-7c2e-4865-94dc-8ea569e5b76b
md" ### 11.6 Residual standard deviation σ and explained variance R²."

# ╔═╡ f045cbc2-4fca-44b7-9063-1279cf6cd7ad
kidiq = CSV.read(ros_datadir("KidIQ", "kidiq.csv"), DataFrame);

# ╔═╡ f634b311-f918-4136-bf03-9462e487731c
kid_fit_3 = fit_lm(kidiq, :kid_score, [:mom_hs, :mom_iq]);

# ╔═╡ 3cb545f5-3353-4981-9185-c40acbbbed14
kid_fit_3.ms

# ╔═╡ 6a69bd14-4230-4ae3-b2a6-95267d59ff34
md" ###### The classical R² = 1 − σ̂²/s²ᵧ for this model:"

# ╔═╡ b910a9ae-75cd-40ee-b7b4-e19c21d7b293
1 - summary_value(kid_fit_3.ms, "sigma", :median)^2 / var(kidiq.kid_score)

# ╔═╡ 813ee485-d5fe-4261-bdb8-fdbccc5a348f
md" ###### Figures 11.15 and 11.16 use a survey of adults that is not in ROS-Examples. The plots below make the same points with the height and weight data of the earnings survey (least squares fits)."

# ╔═╡ 8f8d4fc1-adbd-4e04-b56f-e1c22cd3886d
hw = let
	df = CSV.read(ros_datadir("Earnings", "earnings.csv"), DataFrame; missingstring="NA")
	dropmissing(df[:, [:height, :weight]])
end;

# ╔═╡ 328a0691-65bc-4c6c-92ff-608418c00e21
function ls_fit(x, y)
	X = [ones(length(x)) x]
	β = X \ y
	(a = β[1], b = β[2], sigma = sqrt(sum((y .- X * β) .^ 2) / (length(y) - 2)))
end

# ╔═╡ d7e6b90b-a576-4b98-ab24-35303cd0e77a
let
	rng = MersenneTwister(15)
	(; a, b, sigma) = ls_fit(hw.height, hw.weight)
	y_hat = a .+ b .* hw.height
	# Doubling the residuals keeps the least squares line and doubles σ
	f = Figure(; size=default_figure_resolution)
	for (i, y) in enumerate([hw.weight, y_hat .+ 2 .* (hw.weight .- y_hat)])
		fit = ls_fit(hw.height, y)
		r2 = 1 - fit.sigma^2 / var(y)
		ax = Axis(f[1, i]; title="σ = $(round(fit.sigma; digits=1)), R² = $(round(r2; digits=2))",
			xlabel="Height (inches)", ylabel="Weight (pounds)")
		scatter!(ax, hw.height .+ rand(rng, Uniform(-0.3, 0.3), nrow(hw)), y; markersize=3, color=:black)
		ablines!(ax, fit.a, fit.b; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 8578603d-d6e4-4202-8adb-bef166af0ed7
let
	rng = MersenneTwister(16)
	(; a, b, sigma) = ls_fit(hw.height, hw.weight)
	f = Figure(; size=default_figure_resolution)
	for (i, rows) in enumerate([trues(nrow(hw)), 65 .<= hw.height .<= 70])
		y = hw.weight[rows]
		# The same line and the same σ, but a smaller spread of y in the subset
		r2 = 1 - sigma^2 / var(y)
		ax = Axis(f[1, i]; title="σ = $(round(sigma; digits=1)), R² = $(round(r2; digits=2))",
			xlabel="Height (inches)", ylabel="Weight (pounds)")
		limits!(ax, extrema(hw.height) .+ (-1, 1), extrema(hw.weight) .+ (-10, 10))
		scatter!(ax, hw.height[rows] .+ rand(rng, Uniform(-0.3, 0.3), count(rows)), y; markersize=3, color=:black)
		ablines!(ax, a, b; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 76663abe-dc84-48de-b31e-94691c7302b8
md" ###### Bayesian R². A small example (figure 11.17) where the classical R² fails for a Bayes fit with strong priors: β₀ ~ normal(0, 0.2), β₁ ~ normal(1, 0.2) and a flat prior on σ."

# ╔═╡ 4612c713-080a-4356-bd2f-962fa39229fc
xy = DataFrame(x = (1:5) .- 3.0, y = [1.7, 2.6, 2.5, 4.4, 3.8] .- 3);

# ╔═╡ 17c8e9c8-a1fb-4ce9-8eb4-9fa46e6586e8
let
	(; a, b) = ls_fit(xy.x, xy.y)
	y_hat = a .+ b .* xy.x
	(ls_a = a, ls_b = b, r2_ls = var(y_hat) / var(xy.y))
end

# ╔═╡ ce1d0d5e-a62e-4250-8121-bb74a48b43a5
stan11_r2 = "
data {
	int<lower=1> N;
	vector[N] x;
	vector[N] y;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	a ~ normal(0, 0.2);
	b ~ normal(1, 0.2);
	y ~ normal(a + b * x, sigma);
}";

# ╔═╡ cecc6337-f0e5-458b-8cc6-a58a6804b577
post_r2 = posterior_df(stan(StanModel("m11_r2", stan11_r2), Sample(); data=(N=5, x=xy.x, y=xy.y), seed=1800));

# ╔═╡ 4d44cc8d-f11b-4302-be36-372ae06062c5
md" ###### Bayesian R² for each draw is var(ŷ)/(var(ŷ) + σ²), equation 11.5:"

# ╔═╡ 22c6f0ce-8788-4b1f-b9a9-2fe67e48e7df
bayes_R2(mu, sigma) = [var(r) / (var(r) + s^2) for (r, s) in zip(eachrow(mu), sigma)]

# ╔═╡ 80e5e7f9-77da-4967-b9d6-f01e9d3c9c2e
let
	mu = post_r2.a .+ post_r2.b .* xy.x'
	y_bayes = mean(post_r2.a) .+ mean(post_r2.b) .* xy.x
	r2 = bayes_R2(mu, post_r2.sigma)
	(sd_fitted = std(y_bayes), sd_data = std(xy.y), bayes_r2_median = median(r2), bayes_r2_mean = mean(r2), bayes_r2_sd = std(r2))
end

# ╔═╡ 7e2f8a30-25c1-4a17-8141-4f8cca105bc8
let
	(; a, b) = ls_fit(xy.x, xy.y)
	ma, mb = mean(post_r2.a), mean(post_r2.b)
	x = LinRange(-2.2, 2.2, 10)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="Least squares and Bayes fits", xlabel="x", ylabel="y")
	scatter!(ax1, xy.x, xy.y; color=:black)
	lines!(ax1, x, a .+ b .* x; color=:black, label="Least-squares fit")
	lines!(ax1, x, ma .+ mb .* x; color=:darkred, label="Posterior mean fit")
	lines!(ax1, x, x; color=:grey, linestyle=:dash, label="Prior regression line")
	scatter!(ax1, xy.x, ma .+ mb .* xy.x; color=:white, strokecolor=:darkred, strokewidth=1)
	axislegend(ax1; position=:lt)
	ax2 = Axis(f[1, 2]; title="Bayes posterior simulations", xlabel="x", ylabel="y")
	for s in rand(1:nrow(post_r2), 20)
		lines!(ax2, x, post_r2.a[s] .+ post_r2.b[s] .* x; color=:grey70, linewidth=1)
	end
	lines!(ax2, x, ma .+ mb .* x; color=:darkred, linewidth=2)
	scatter!(ax2, xy.x, xy.y; color=:black)
	f
end

# ╔═╡ 321716f0-5595-4509-9ab5-c0924a9b0c11
md" ###### Figure 11.18: the posterior distribution of Bayesian R² for the child test score model with both predictors."

# ╔═╡ 8cf928f5-693e-4e4e-af55-2b653f663cfb
kid_R2 = bayes_R2(kid_fit_3.mu, kid_fit_3.post.sigma);

# ╔═╡ 5cfb47a0-94ce-45c5-844a-8fbe7cd87e9c
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Bayesian R² (median $(round(median(kid_R2); digits=2)))", xlabel="Bayesian R²")
	hist!(ax, kid_R2; bins=40, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	f
end

# ╔═╡ d227dd00-b388-4458-a21e-dc59f4a30a4b
md" ### 11.7 External validation: checking a fitted model on new data.

###### The book fits the child test score model to children born before 1987 and predicts the younger children. ROS-Examples does not include the birth years, so this example is not reproduced here. The checks are the same as in section 11.3: plot actual against predicted values, and residuals against predicted values with ±σ̂ lines."

# ╔═╡ 2c342b75-e4c7-43a4-a955-906a4f63814e
md" ### 11.8 Cross validation.

###### Leave-one-out (LOO) cross validation on simulated data (y = 0.2 + 0.3x + error, σ = 1, n = 20). The data differ from the book's, which used R's random number generator."

# ╔═╡ 3280419a-46c1-41eb-9705-4adf7fb874db
cv = let
	rng = MersenneTwister(2141)
	x = 1.0:20.0
	DataFrame(x = x, y = 0.2 .+ 0.3 .* x .+ randn(rng, 20))
end;

# ╔═╡ 709c033b-c92f-424e-9653-9ff4a9d7ff8a
cv_fit = fit_lm(cv, :y, [:x]);

# ╔═╡ 1fd74a31-dbec-414b-a9fa-96b71d2cb133
md" ###### The point with the largest residual is held out (the book holds out its 18th point):"

# ╔═╡ 42cd0394-b95f-4e18-aeca-9823d1234e5b
i_out = argmax(abs.(cv.y .- vec(mean(cv_fit.mu; dims=1))))

# ╔═╡ 9fe1f826-8d23-43af-9b41-161d472abe32
cv_fit_minus = fit_lm(cv[setdiff(1:20, [i_out]), :], :y, [:x]);

# ╔═╡ 55c41d32-2ea9-4935-9311-a0a2f5b1639b
md" ###### Exact LOO: refit the model 20 times, each time without one point, and predict the held-out point."

# ╔═╡ a0e66981-42cc-4318-8127-1d60de93cb18
loo_mean = [mean(fit_lm(cv[setdiff(1:20, [i]), :], :y, [:x]).post |> p -> p.Intercept .+ p.x .* cv.x[i]) for i in 1:20];

# ╔═╡ 24198b7b-abc6-4cf1-bb41-ac0ca640f8c8
md" ###### Figure 11.20: (a) the fits with (solid) and without (dashed) the held-out point, and the posterior predictive distributions for that point; (b) posterior residuals (filled) and LOO residuals (open)."

# ╔═╡ 2b73a519-c1ce-4196-9a09-e1605ea618c0
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="x", ylabel="y")
	scatter!(ax, cv.x, cv.y; color=:black)
	ygrid = LinRange(minimum(cv.y) - 2, maximum(cv.y) + 2, 200)
	for (fit, ls, col) in [(cv_fit, :solid, :darkred), (cv_fit_minus, :dash, :grey40)]
		p = fit.post
		lines!(ax, [0, 21], mean(p.Intercept) .+ mean(p.x) .* [0, 21]; color=col, linestyle=ls)
		μ = p.Intercept .+ p.x .* cv.x[i_out]
		dens = [mean(pdf.(Normal.(μ, p.sigma), yv)) for yv in ygrid]
		lines!(ax, cv.x[i_out] .+ 3 .* dens, ygrid; color=col, linestyle=ls)
		scatter!(ax, [cv.x[i_out]], [mean(μ)]; color=:white, strokecolor=col, strokewidth=1)
	end
	r_post = cv.y .- vec(mean(cv_fit.mu; dims=1))
	r_loo = cv.y .- loo_mean
	ax2 = Axis(f[1, 2]; xlabel="x", ylabel="residual")
	hlines!(ax2, [0]; color=:grey)
	scatter!(ax2, cv.x, r_post; color=:black)
	scatter!(ax2, cv.x, r_loo; color=:white, strokecolor=:black, strokewidth=1)
	f
end

# ╔═╡ e963e1d8-4163-4996-8669-70c77f5dc3bd
let
	r_post = cv.y .- vec(mean(cv_fit.mu; dims=1))
	r_loo = cv.y .- loo_mean
	(sd_posterior_residuals = std(r_post), sd_loo_residuals = std(r_loo),
		R2 = 1 - var(r_post) / var(cv.y), LOO_R2 = 1 - var(r_loo) / var(cv.y))
end

# ╔═╡ f7a1d3af-cd69-48dc-9500-0714d8f28454
md" ###### Fast LOO with Pareto-smoothed importance sampling (`psisloo`, from the support package) needs only the one fit. Figure 11.21: pointwise log predictive densities from the fit to all the data (filled) and LOO log predictive densities (open)."

# ╔═╡ 42586387-2140-45d9-816c-e20e22becebb
let
	lpd = lppd(cv_fit.log_lik)
	elpd, loos, ks = psisloo(cv_fit.log_lik)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="x", ylabel="log predictive density")
	scatter!(ax, cv.x, lpd; color=:black)
	scatter!(ax, cv.x, loos; color=:white, strokecolor=:black, strokewidth=1)
	f
end

# ╔═╡ 91cce0a7-5436-4f6b-808c-b4c5f03bd087
md" ###### A LOO summary like the one `loo` prints in R. The LOO R² uses the importance weights 1/p(yᵢ|θ) to estimate each LOO prediction; it is close to, but not the same as, rstanarm's `loo_R2`."

# ╔═╡ caa671ae-2d1c-4458-abc7-a3122b0712ee
function loo_summary(fit, y)
	ll = fit.log_lik
	elpd, loos, ks = psisloo(ll)
	lpd = sum(lppd(ll))
	n = length(loos)
	# Self-normalized importance weights for the LOO predictions
	w = exp.(-ll .- maximum(-ll; dims=1))
	loo_mu = vec(sum(w .* fit.mu; dims=1) ./ sum(w; dims=1))
	summary = (lppd = lpd, elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = lpd - elpd, looic = -2elpd,
		R2 = median(bayes_R2(fit.mu, fit.post.sigma)), LOO_R2 = 1 - var(y .- loo_mu) / var(y),
		pareto_k = pk_qualify(ks))
	(summary = summary, loos = loos)
end

# ╔═╡ daea393c-e43d-4476-9862-9e0d4de34ec5
loo_compare(a, b) = (elpd_diff = sum(b.loos .- a.loos), se = sqrt(length(a.loos) * var(b.loos .- a.loos)))

# ╔═╡ adcec67f-97a1-4fad-8c8e-c16dc8acb6f8
md" ###### Adding five pure noise predictors to the child test score model:"

# ╔═╡ e475e5dd-62fd-4927-9c53-92286ed8145f
kidiqr = let
	rng = MersenneTwister(1507)
	df = copy(kidiq)
	for k in 1:5
		df[!, "noise$k"] = randn(rng, nrow(df))
	end
	df
end;

# ╔═╡ be37fb0d-6be6-4b4e-8458-dd73490a68c7
kid_fit_3n = fit_lm(kidiqr, :kid_score, [:mom_hs, :mom_iq, Symbol.("noise", 1:5)...]);

# ╔═╡ 24a009cd-f548-45bf-b183-04e0c082ed94
kid_fit_3n.ms

# ╔═╡ 1c522471-1787-4fef-aa54-90dda98e89b9
loo_3 = loo_summary(kid_fit_3, kidiq.kid_score);

# ╔═╡ 6a74ba66-32bd-4a98-905a-768d1cb9e2b6
loo_3n = loo_summary(kid_fit_3n, kidiqr.kid_score);

# ╔═╡ aaf1d6d3-69ba-416c-9c48-c7e97b48d682
md" ###### The noise predictors raise R² and the within-sample log score (lppd), but lower the LOO log score (elpd_loo) and the LOO R²:"

# ╔═╡ 8c74b653-9d62-4b44-81f1-935dda4c7ae2
DataFrame([(model = m, (round.(Float64.(values(l.summary)[1:7]); digits=3) |> v -> NamedTuple{keys(l.summary)[1:7]}(v))...)
	for (m, l) in [("mom_hs + mom_iq", loo_3), ("+ 5 noise predictors", loo_3n)]])

# ╔═╡ 8f777884-0495-45ec-9389-3e9f2ad143de
(lppd_minus_k_3 = loo_3.summary.lppd - 4, lppd_minus_k_3n = loo_3n.summary.lppd - 9)

# ╔═╡ aac82ba0-e780-46b6-a589-67a269e5bed1
md" ###### Comparing models: only the mother's high school indicator, and the model with an interaction."

# ╔═╡ a87784a7-8292-407a-8047-6566c54f2720
kid_fit_1 = fit_lm(kidiq, :kid_score, [:mom_hs]);

# ╔═╡ 0a704331-484a-496e-8935-2c8980a174cf
loo_1 = loo_summary(kid_fit_1, kidiq.kid_score);

# ╔═╡ 5c00845b-3bda-4595-aaf3-7475613a4d5c
kidiq_int = transform(kidiq, [:mom_hs, :mom_iq] => ByRow(*) => :mom_hs_mom_iq);

# ╔═╡ 6fe2a21e-a6f3-4e60-b153-1d160211178a
kid_fit_4 = fit_lm(kidiq_int, :kid_score, [:mom_hs, :mom_iq, :mom_hs_mom_iq]);

# ╔═╡ d0faba37-353c-4c5d-a3f0-05636c2b709a
loo_4 = loo_summary(kid_fit_4, kidiq.kid_score);

# ╔═╡ c137328e-6a79-45f9-ab6a-72c63c3d5994
DataFrame([(model = m, (round.(Float64.(values(l.summary)[1:7]); digits=3) |> v -> NamedTuple{keys(l.summary)[1:7]}(v))...)
	for (m, l) in [("mom_hs", loo_1), ("mom_hs + mom_iq", loo_3), ("with interaction", loo_4)]])

# ╔═╡ 38fd55cc-0816-4172-99ad-d5826ea544c8
md" ###### A negative difference favours the first model, as with `loo_compare` in R:"

# ╔═╡ 6265fff4-1571-4d23-a1f8-6733a0edf724
(fit_3_vs_fit_1 = loo_compare(loo_3, loo_1), fit_3_vs_fit_4 = loo_compare(loo_3, loo_4))

# ╔═╡ 7a905e06-d840-4a6b-a583-14b051279ce8
md" ###### K-fold cross validation, for when LOO is unstable. Simulated data: n = 60, 30 predictors drawn from a multivariate normal with correlations 0.8, coefficients (−1, 1, 2, 0, ..., 0) and σ = 2."

# ╔═╡ 49a7af71-9e0a-4b26-9788-6c271614692d
kcv = let
	rng = MersenneTwister(1754)
	n, k, ρ = 60, 30, 0.8
	Σ = ρ .* ones(k, k) .+ (1 - ρ) .* I(k)
	X = Matrix(rand(rng, MvNormal(zeros(k), Σ), n)')
	b = [-1; 1; 2; zeros(k - 3)]
	(X = X, y = X * b .+ 2 .* randn(rng, n))
end;

# ╔═╡ 2541689c-e418-476f-b247-815287a5de7c
md" ###### Two Stan models, each with a held-out test set: (1) weak normal(0, 10) priors on the coefficients; (2) the regularized horseshoe prior (rstanarm's `hs()` with its defaults), which says that only a few predictors are likely to matter."

# ╔═╡ b1a9d904-1d8a-4ad1-91bd-8b3ae2e19476
stan11_weak = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	vector[N] y;
	int<lower=1> N_test;
	matrix[N_test, K] X_test;
	vector[N_test] y_test;
}
transformed data {
	real my = mean(y);
	real sy = sd(y);
	vector[K] mx;
	for (k in 1:K) mx[k] = mean(col(X, k));
}
parameters {
	real alpha;
	vector[K] beta;
	real<lower=0> sigma;
}
model {
	target += normal_lpdf(alpha + dot_product(mx, beta) | my, 2.5 * sy);
	beta ~ normal(0, 10);
	sigma ~ exponential(1 / sy);
	y ~ normal(alpha + X * beta, sigma);
}
generated quantities {
	vector[N_test] log_lik_test;
	for (n in 1:N_test)
		log_lik_test[n] = normal_lpdf(y_test[n] | alpha + X_test[n] * beta, sigma);
}";

# ╔═╡ e90e682f-43fc-46a7-a9a3-37ea6ac60dbc
stan11_hs = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	vector[N] y;
	int<lower=1> N_test;
	matrix[N_test, K] X_test;
	vector[N_test] y_test;
}
transformed data {
	real my = mean(y);
	real sy = sd(y);
	vector[K] mx;
	for (k in 1:K) mx[k] = mean(col(X, k));
	// rstanarm hs() defaults
	real global_scale = 0.01;
	real slab_scale = 2.5;
	real slab_df = 4;
}
parameters {
	real alpha;
	vector[K] z;
	vector<lower=0>[K] lambda;
	real<lower=0> tau;
	real<lower=0> caux;
	real<lower=0> sigma;
}
transformed parameters {
	real c = slab_scale * sqrt(caux);
	vector[K] lambda_tilde = sqrt(c^2 * square(lambda) ./ (c^2 + tau^2 * square(lambda)));
	vector[K] beta = z .* lambda_tilde * tau;
}
model {
	target += normal_lpdf(alpha + dot_product(mx, beta) | my, 2.5 * sy);
	z ~ std_normal();
	lambda ~ student_t(1, 0, 1);
	tau ~ student_t(1, 0, global_scale * sigma);
	caux ~ inv_gamma(0.5 * slab_df, 0.5 * slab_df);
	sigma ~ exponential(1 / sy);
	y ~ normal(alpha + X * beta, sigma);
}
generated quantities {
	vector[N_test] log_lik_test;
	for (n in 1:N_test)
		log_lik_test[n] = normal_lpdf(y_test[n] | alpha + X_test[n] * beta, sigma);
}";

# ╔═╡ 8e23cead-b655-4570-bb8f-71bd41885fc5
m11_weak = StanModel("m11_weak", stan11_weak);

# ╔═╡ 46bbc5d2-0f64-4ec9-a22f-363ba9b390fb
m11_hs = StanModel("m11_hs", stan11_hs);

# ╔═╡ 847aed98-a8d8-450d-82f2-a7046e1b790c
function fit_test(model, X, y, train, test; seed=nothing)
	data = (N=count(train), K=size(X, 2), X=X[train, :], y=y[train], N_test=count(test), X_test=X[test, :], y_test=y[test])
	Matrix(posterior_df(stan(model, Sample(delta=0.95); data, seed))[:, r"^log_lik_test"])
end

# ╔═╡ 43b75d69-73f4-4001-b2a5-7ef414d582c7
md" ###### PSIS-LOO for the weak-prior model warns about many large Pareto k values (k > 0.7):"

# ╔═╡ a8bf8905-65c0-489c-9c18-89b7933c68ca
let
	all = trues(length(kcv.y))
	elpd, loos, ks = psisloo(fit_test(m11_weak, kcv.X, kcv.y, all, all; seed=1))
	(elpd_loo = elpd, pareto_k = pk_qualify(ks))
end

# ╔═╡ fef0d42f-dc30-4f68-8c87-938ac92db7c7
md" ###### So use 10-fold cross validation: fit each model 10 times, each time to 9/10 of the data, and score the held-out tenth."

# ╔═╡ 5c9cb100-c90b-4df7-b254-08eaed227128
function kfold(model, X, y; K=10, seed=1)
	n = length(y)
	folds = shuffle(MersenneTwister(seed), repeat(1:K, cld(n, K))[1:n])
	lpd = zeros(n)
	for k in 1:K
		test = folds .== k
		ll = fit_test(model, X, y, .!test, test; seed=k)
		m = maximum(ll; dims=1)
		lpd[test] = vec(m .+ log.(mean(exp.(ll .- m); dims=1)))
	end
	(elpd_kfold = sum(lpd), se = sqrt(n * var(lpd)), lpd = lpd)
end

# ╔═╡ 4ab3da02-9283-430c-ab89-bf3dfc44100f
kfold_1 = kfold(m11_weak, kcv.X, kcv.y);

# ╔═╡ bdf56e4d-b531-41be-b1cd-1d42ce7b8ed5
kfold_2 = kfold(m11_hs, kcv.X, kcv.y);

# ╔═╡ a468a072-e4aa-434e-963a-6f663b637fb3
(weak_prior = (elpd_kfold = kfold_1.elpd_kfold, se = kfold_1.se),
	horseshoe = (elpd_kfold = kfold_2.elpd_kfold, se = kfold_2.se),
	elpd_diff = kfold_2.elpd_kfold - kfold_1.elpd_kfold,
	se_diff = sqrt(length(kcv.y) * var(kfold_2.lpd .- kfold_1.lpd)))

# ╔═╡ 7aa72fff-c1db-40df-b11c-adbae9beb7d6
md" ###### A positive difference favours the horseshoe prior, as in the book."

# ╔═╡ Cell order:
# ╠═b18ca575-6ab7-46db-80a8-e901c2f4da99
# ╠═9b46bb88-f171-44c2-b355-fb785c188ad7
# ╠═42dd5bdf-3548-4f82-9455-c7048c05b89b
# ╟─8ee80674-3d10-4f38-8fb8-efa7cb3480c1
# ╟─01b2d5e8-af9b-4436-a383-479f77865c59
# ╟─20b60339-6f77-4a87-b6d4-6163416eb116
# ╟─08860b3f-1667-4a87-8a9d-75cde49a9a3f
# ╠═25dde4c5-f2f2-47e5-b952-83d628560ef3
# ╠═615fb08d-cc7a-45bf-835d-90f1cc14dc15
# ╠═63710ace-ba64-4fff-bb99-db84ba1b1952
# ╟─725c74a3-7c2e-4865-94dc-8ea569e5b76b
# ╠═f045cbc2-4fca-44b7-9063-1279cf6cd7ad
# ╠═f634b311-f918-4136-bf03-9462e487731c
# ╠═3cb545f5-3353-4981-9185-c40acbbbed14
# ╟─6a69bd14-4230-4ae3-b2a6-95267d59ff34
# ╠═b910a9ae-75cd-40ee-b7b4-e19c21d7b293
# ╟─813ee485-d5fe-4261-bdb8-fdbccc5a348f
# ╠═8f8d4fc1-adbd-4e04-b56f-e1c22cd3886d
# ╠═328a0691-65bc-4c6c-92ff-608418c00e21
# ╠═d7e6b90b-a576-4b98-ab24-35303cd0e77a
# ╠═8578603d-d6e4-4202-8adb-bef166af0ed7
# ╟─76663abe-dc84-48de-b31e-94691c7302b8
# ╠═4612c713-080a-4356-bd2f-962fa39229fc
# ╠═17c8e9c8-a1fb-4ce9-8eb4-9fa46e6586e8
# ╠═ce1d0d5e-a62e-4250-8121-bb74a48b43a5
# ╠═cecc6337-f0e5-458b-8cc6-a58a6804b577
# ╟─4d44cc8d-f11b-4302-be36-372ae06062c5
# ╠═22c6f0ce-8788-4b1f-b9a9-2fe67e48e7df
# ╠═80e5e7f9-77da-4967-b9d6-f01e9d3c9c2e
# ╠═7e2f8a30-25c1-4a17-8141-4f8cca105bc8
# ╟─321716f0-5595-4509-9ab5-c0924a9b0c11
# ╠═8cf928f5-693e-4e4e-af55-2b653f663cfb
# ╠═5cfb47a0-94ce-45c5-844a-8fbe7cd87e9c
# ╟─d227dd00-b388-4458-a21e-dc59f4a30a4b
# ╟─2c342b75-e4c7-43a4-a955-906a4f63814e
# ╠═3280419a-46c1-41eb-9705-4adf7fb874db
# ╠═709c033b-c92f-424e-9653-9ff4a9d7ff8a
# ╟─1fd74a31-dbec-414b-a9fa-96b71d2cb133
# ╠═42cd0394-b95f-4e18-aeca-9823d1234e5b
# ╠═9fe1f826-8d23-43af-9b41-161d472abe32
# ╟─55c41d32-2ea9-4935-9311-a0a2f5b1639b
# ╠═a0e66981-42cc-4318-8127-1d60de93cb18
# ╟─24198b7b-abc6-4cf1-bb41-ac0ca640f8c8
# ╠═2b73a519-c1ce-4196-9a09-e1605ea618c0
# ╠═e963e1d8-4163-4996-8669-70c77f5dc3bd
# ╟─f7a1d3af-cd69-48dc-9500-0714d8f28454
# ╠═42586387-2140-45d9-816c-e20e22becebb
# ╟─91cce0a7-5436-4f6b-808c-b4c5f03bd087
# ╠═caa671ae-2d1c-4458-abc7-a3122b0712ee
# ╠═daea393c-e43d-4476-9862-9e0d4de34ec5
# ╟─adcec67f-97a1-4fad-8c8e-c16dc8acb6f8
# ╠═e475e5dd-62fd-4927-9c53-92286ed8145f
# ╠═be37fb0d-6be6-4b4e-8458-dd73490a68c7
# ╠═24a009cd-f548-45bf-b183-04e0c082ed94
# ╠═1c522471-1787-4fef-aa54-90dda98e89b9
# ╠═6a74ba66-32bd-4a98-905a-768d1cb9e2b6
# ╟─aaf1d6d3-69ba-416c-9c48-c7e97b48d682
# ╠═8c74b653-9d62-4b44-81f1-935dda4c7ae2
# ╠═8f777884-0495-45ec-9389-3e9f2ad143de
# ╟─aac82ba0-e780-46b6-a589-67a269e5bed1
# ╠═a87784a7-8292-407a-8047-6566c54f2720
# ╠═0a704331-484a-496e-8935-2c8980a174cf
# ╠═5c00845b-3bda-4595-aaf3-7475613a4d5c
# ╠═6fe2a21e-a6f3-4e60-b153-1d160211178a
# ╠═d0faba37-353c-4c5d-a3f0-05636c2b709a
# ╠═c137328e-6a79-45f9-ab6a-72c63c3d5994
# ╟─38fd55cc-0816-4172-99ad-d5826ea544c8
# ╠═6265fff4-1571-4d23-a1f8-6733a0edf724
# ╟─7a905e06-d840-4a6b-a583-14b051279ce8
# ╠═49a7af71-9e0a-4b26-9788-6c271614692d
# ╟─2541689c-e418-476f-b247-815287a5de7c
# ╠═b1a9d904-1d8a-4ad1-91bd-8b3ae2e19476
# ╠═e90e682f-43fc-46a7-a9a3-37ea6ac60dbc
# ╠═8e23cead-b655-4570-bb8f-71bd41885fc5
# ╠═46bbc5d2-0f64-4ec9-a22f-363ba9b390fb
# ╠═847aed98-a8d8-450d-82f2-a7046e1b790c
# ╟─43b75d69-73f4-4001-b2a5-7ef414d582c7
# ╠═a8bf8905-65c0-489c-9c18-89b7933c68ca
# ╟─fef0d42f-dc30-4f68-8c87-938ac92db7c7
# ╠═5c9cb100-c90b-4df7-b254-08eaed227128
# ╠═4ab3da02-9283-430c-ab89-bf3dfc44100f
# ╠═bdf56e4d-b531-41be-b1cd-1d42ce7b8ed5
# ╠═a468a072-e4aa-434e-963a-6f663b637fb3
# ╟─7aa72fff-c1db-40df-b11c-adbae9beb7d6
