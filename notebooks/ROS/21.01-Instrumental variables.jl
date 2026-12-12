### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c8567f4b-3440-49eb-89a9-09495dce4cc2
using Pkg

# ╔═╡ 6f4aca6e-8569-4578-83b2-66d65ac73553
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 310bc66c-2090-484e-84ba-56e3e8eef077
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

# ╔═╡ aa91336b-a29b-48cd-b77d-3b86ab5a1389
md"## See chapter 21 in Regression and Other Stories.

###### This notebook covers sections 21.1 and 21.2, instrumental variables. Notebook 21.02 covers sections 21.3 to 21.5."

# ╔═╡ 6b19a642-b3db-489f-ae56-73c0dea2d494
md" ###### Widen the notebook."

# ╔═╡ 33d2b52b-0e82-49eb-9f8d-1303205ab984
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

# ╔═╡ 07e4abc0-6eb6-43be-9799-2fd2f3d980d1
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ 4e21c586-0942-40f4-b2cf-68a095033360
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

# ╔═╡ 40307d8b-907d-4f3e-8a0f-87d1ea9d1972
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ bc3b32b9-92ea-4a7d-8a3c-bed05574bc35
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ 0e6b46bf-7775-44bf-9b21-502825ce6531
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ e5204e77-17eb-4123-8361-abe9c8d706ee
md" ###### The joint instrumental variables model, a Stan version of the book's brms model: the first stage regresses the treatment on the instrument, the second the outcome on the treatment, with correlated errors. The priors are weakly informative."

# ╔═╡ 1101749c-9e1b-488f-b42a-a4fdeba8c652
stan21_iv = "
// Instrumental variables as two regressions with correlated errors, as brms fits them:
// the treatment T on the instrument (and covariates), and the outcome y on T (and covariates).
data {
	int<lower=1> N;
	int<lower=1> K1;          // first stage: instrument and covariates
	int<lower=1> K2;          // second stage: treatment (first column) and covariates
	matrix[N, K1] X1;
	matrix[N, K2] X2;
	vector[N] T;
	vector[N] y;
}
transformed data {
	array[N] vector[2] Ty;
	for (n in 1:N) Ty[n] = [T[n], y[n]]';
	real sT = sd(T);
	real sy = sd(y);
}
parameters {
	real a1;
	vector[K1] b1;
	real a2;
	vector[K2] b2;
	vector<lower=0>[2] sigma;
	cholesky_factor_corr[2] L;
}
model {
	array[N] vector[2] mu;
	vector[N] m1 = a1 + X1 * b1;
	vector[N] m2 = a2 + X2 * b2;
	for (n in 1:N) mu[n] = [m1[n], m2[n]]';
	a1 ~ normal(mean(T), 2.5 * sT);
	a2 ~ normal(mean(y), 10 * sy);
	b1 ~ normal(0, 10 * sT);
	b2 ~ normal(0, 10 * sy);
	sigma[1] ~ exponential(1 / sT);
	sigma[2] ~ exponential(1 / sy);
	L ~ lkj_corr_cholesky(1);
	Ty ~ multi_normal_cholesky(mu, diag_pre_multiply(sigma, L));
}
generated quantities {
	real rho = multiply_lower_tri_self_transpose(L)[1, 2];
}";

# ╔═╡ 8c284108-8c4c-4f11-837c-e65f7ce6bcf2
m21_iv = StanModel("m21_iv", stan21_iv);

# ╔═╡ 6d08b955-9f68-42aa-86b1-6209709bc022
# instrumental variables fit: treatment t, outcome y, instrument z and covariates in both stages
function fit_iv(df, t::Symbol, y::Symbol, z::Symbol, covs::Vector{Symbol}=Symbol[]; seed=nothing)
	X1 = Matrix{Float64}(df[:, [z; covs]])
	X2 = Matrix{Float64}(df[:, [t; covs]])
	data = (N = nrow(df), K1 = size(X1, 2), K2 = size(X2, 2), X1 = X1, X2 = X2, T = Float64.(df[:, t]), y = Float64.(df[:, y]))
	post = posterior_df(stan(m21_iv, Sample(); data, seed))
	rename!(post, "b1.1" => "first_stage", "b2.1" => "effect")
	(post = post, ms = model_summary(post, ["first_stage", "effect", "sigma.1", "sigma.2", "rho"]))
end

# ╔═╡ 686dcd04-1f9c-47d8-b619-8487173fe8d7
md" ### 21.1 Estimating causal effects indirectly using instrumental variables.

###### Watching Sesame Street could not be randomized, but encouragement to watch could. Figure 21.1: hypothetical complete data for 20 children, with potential viewing T⁰, T¹ and potential test outcomes y⁰, y¹ under no encouragement and encouragement. By the exclusion restriction, encouragement does not change the outcomes of never-takers and always-takers."

# ╔═╡ 3b313e6a-a1f8-41a2-ac5f-89daa3e720fe
fig_21_1 = DataFrame(
	unit = 1:20,
	T0 = repeat([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], 2), T1 = repeat([1, 1, 1, 1, 0, 0, 1, 1, 1, 1], 2),
	type = repeat([fill("complier", 4); fill("never-taker", 2); fill("always-taker", 4)], 2),
	z = [zeros(Int, 10); ones(Int, 10)],
	y0 = repeat([67, 72, 74, 68, 68, 70, 76, 74, 80, 82], 2), y1 = repeat([76, 80, 81, 78, 68, 70, 76, 74, 80, 82], 2))

# ╔═╡ f5fae23d-2614-4e2c-b0d2-eed3eb08a18f
md" ###### The intent-to-treat effect averages the encouragement effects, which are zero except for the compliers. Dividing by the proportion of compliers gives the complier average causal effect (CACE, 3.4 / 0.4 = 8.5):"

# ╔═╡ 0e111a65-a742-4e5b-a7d4-61754796d6db
let
	d = fig_21_1
	itt = mean(d.y1 .- d.y0)
	p_compliers = mean(d.type .== "complier")
	(ITT = itt, proportion_compliers = p_compliers, CACE = itt / p_compliers, CACE_direct = mean((d.y1 .- d.y0)[d.type .== "complier"]))
end

# ╔═╡ 0c878692-c51d-4065-bf37-c1b4d9ab0c62
md" ###### The assumptions: ignorability of the instrument, monotonicity (no defiers), a nonzero effect of the instrument on the treatment, and the exclusion restriction. If encouragement had an effect α on the never-takers, the estimate would be off by α Pr(never-taker) / Pr(complier)."

# ╔═╡ 053c3607-de2d-4779-8bcf-e055658429f1
md" ###### The Sesame Street data: `encouraged` is the randomized instrument, `watched` the indicator for regular watching, and `postlet` the letter recognition score after the experiment. The rarely-watched category is treated as never watched."

# ╔═╡ 7d74cd13-ef37-421e-b157-f6df3678ca16
sesame = CSV.read(ros_datadir("Sesame", "sesame.csv"), DataFrame);

# ╔═╡ a8d22199-c384-47c2-add1-486a7d6a507b
combine(groupby(sesame, :encouraged), nrow => :n, :watched => mean => :watched, :postlet => mean => :postlet)

# ╔═╡ f67cae06-817b-4338-8c13-2c80d860c669
md" ###### The effect of encouragement on watching (the proportion of compliers; book 0.36), the intent-to-treat effect on letter recognition (book 2.9), and their ratio, the Wald estimate (book 8):"

# ╔═╡ 27f143b6-e4c4-450a-bbb6-18d32d20a75d
itt_zt = fit_lm(sesame, :watched, [:encouraged]; seed=1);

# ╔═╡ 40e7ce3e-6457-4e4f-9ded-a5bba0f02ec7
itt_zy = fit_lm(sesame, :postlet, [:encouraged]; seed=2);

# ╔═╡ ce440b8d-1fab-431b-9e60-d6b6d07e9a00
let
	γ, δ = median(itt_zt.post.encouraged), median(itt_zy.post.encouraged)
	(compliers = γ, ITT = δ, wald = δ / γ)
end

# ╔═╡ b44e4dc7-f2d1-4e32-a8b4-3483111dc9ca
md" ### 21.2 Instrumental variables in a regression framework.

###### If y = β₀ + β₁ T + β₂ z + error and T = γ₀ + γ₁ z + error, the regression of y on z has slope δ₁ = β₁ γ₁ + β₂. Under the exclusion restriction β₂ = 0, so β₁ = δ₁ / γ₁.

###### Two-stage least squares: regress watching on encouragement, then the outcome on the predicted watching (book: 20.7, 7.8 with se 4.9, σ 13.4):"

# ╔═╡ 3de53b81-a1a8-4bd0-9c32-e4fce4fd2d20
fit_2b = let
	d = copy(sesame)
	d.watched_hat = vec(median(linpred(itt_zt, d); dims=1))
	fit_lm(d, :postlet, [:watched_hat]; seed=3)
end;

# ╔═╡ 9fe14e17-dd6b-4ee5-b8fd-f8fccb58bf89
fit_2b.ms

# ╔═╡ 870564c8-98d2-4c65-9669-a0eee31ef224
md" ###### Adjusting for the pre-test, site and setting (the randomization was within site and setting) in both stages (book: 14.1 with se 3.9, prelet 0.7, σ 9.7):"

# ╔═╡ c6b37c64-c5c1-420f-9ae9-be38a17555e7
begin
	for s in 2:5; sesame[!, "site$s"] = Int.(sesame.site .== s); end
	covs = [:prelet, :site2, :site3, :site4, :site5, :setting]
end;

# ╔═╡ 37bdaf1e-313c-45d9-b936-41c1d03cf9ab
fit_3a = fit_lm(sesame, :watched, [:encouraged; covs]; seed=4);

# ╔═╡ 46514df5-36c2-4d5b-a08d-72c8fc531801
fit_3b = let
	d = copy(sesame)
	d.watched_hat_3 = vec(median(linpred(fit_3a, d); dims=1))
	fit_lm(d, :postlet, [:watched_hat_3; covs]; seed=5)
end;

# ╔═╡ 6bc88fca-52e1-48d7-8a6b-a860466b5fae
fit_3b.ms

# ╔═╡ dd43a4ca-37b4-4f68-84ec-fb73a6fa8600
md" ###### The standard error of the second stage alone is not right: the residuals should use the observed treatment, not its prediction. Scaling the standard error by the ratio of the two residual standard deviations (book: 3.89 against 4.04 unadjusted):"

# ╔═╡ 5947159c-569f-46a5-ae6c-06126fa6d688
let
	d = copy(sesame)
	d.watched_hat_3 = vec(median(linpred(fit_3a, d); dims=1))
	β = [median(fit_3b.post[:, c]) for c in ["Intercept"; string.(fit_3b.xs)]]
	X = [ones(nrow(d)) Matrix{Float64}(d[:, fit_3b.xs])]
	X_adj = copy(X); X_adj[:, 2] = d.watched
	n, p = size(X)
	rmse1 = sqrt(sum((d.postlet .- X * β) .^ 2) / (n - p))
	rmse2 = sqrt(sum((d.postlet .- X_adj * β) .^ 2) / (n - p))
	se = mad(fit_3b.post.watched_hat_3)
	(se_unadjusted = se, se_adjusted = se * rmse2 / rmse1)
end

# ╔═╡ e415e0c3-1ac2-447b-a26e-dcbd59688f48
md" ###### The joint model fits both stages at once and gives the right uncertainty directly (book, with brms: 8.0 with se 4.7, and 14.1 with se 4.0 adjusting for covariates):"

# ╔═╡ fb469df5-ec63-4175-9fc6-30e20029d70b
iv_a = fit_iv(sesame, :watched, :postlet, :encouraged; seed=6);

# ╔═╡ 3f6dacb4-147f-4271-8297-40019feb3899
iv_a.ms

# ╔═╡ e7a59e58-9b7f-4ecc-82b5-461e21b1d864
iv_b = fit_iv(sesame, :watched, :postlet, :encouraged, covs; seed=7);

# ╔═╡ c8f5009e-f572-45d8-81af-7b24a741c9dc
iv_b.ms

# ╔═╡ 3b3eb864-5f3a-4bd2-9eed-7aa3ec78e254
md" ###### One instrument identifies one treatment effect; a binary instrument cannot identify a dose-response curve without further assumptions. Instruments in natural experiments trade ignorability of the treatment for ignorability of the instrument, plus the exclusion restriction. Weak instruments magnify any violation and can bias two-stage least squares even when the assumptions hold."

# ╔═╡ Cell order:
# ╠═c8567f4b-3440-49eb-89a9-09495dce4cc2
# ╠═6f4aca6e-8569-4578-83b2-66d65ac73553
# ╠═310bc66c-2090-484e-84ba-56e3e8eef077
# ╟─aa91336b-a29b-48cd-b77d-3b86ab5a1389
# ╟─6b19a642-b3db-489f-ae56-73c0dea2d494
# ╟─33d2b52b-0e82-49eb-9f8d-1303205ab984
# ╟─07e4abc0-6eb6-43be-9799-2fd2f3d980d1
# ╠═4e21c586-0942-40f4-b2cf-68a095033360
# ╠═40307d8b-907d-4f3e-8a0f-87d1ea9d1972
# ╠═bc3b32b9-92ea-4a7d-8a3c-bed05574bc35
# ╠═0e6b46bf-7775-44bf-9b21-502825ce6531
# ╟─e5204e77-17eb-4123-8361-abe9c8d706ee
# ╠═1101749c-9e1b-488f-b42a-a4fdeba8c652
# ╠═8c284108-8c4c-4f11-837c-e65f7ce6bcf2
# ╠═6d08b955-9f68-42aa-86b1-6209709bc022
# ╟─686dcd04-1f9c-47d8-b619-8487173fe8d7
# ╠═3b313e6a-a1f8-41a2-ac5f-89daa3e720fe
# ╟─f5fae23d-2614-4e2c-b0d2-eed3eb08a18f
# ╠═0e111a65-a742-4e5b-a7d4-61754796d6db
# ╟─0c878692-c51d-4065-bf37-c1b4d9ab0c62
# ╟─053c3607-de2d-4779-8bcf-e055658429f1
# ╠═7d74cd13-ef37-421e-b157-f6df3678ca16
# ╠═a8d22199-c384-47c2-add1-486a7d6a507b
# ╟─f67cae06-817b-4338-8c13-2c80d860c669
# ╠═27f143b6-e4c4-450a-bbb6-18d32d20a75d
# ╠═40e7ce3e-6457-4e4f-9ded-a5bba0f02ec7
# ╠═ce440b8d-1fab-431b-9e60-d6b6d07e9a00
# ╟─b44e4dc7-f2d1-4e32-a8b4-3483111dc9ca
# ╠═3de53b81-a1a8-4bd0-9c32-e4fce4fd2d20
# ╠═9fe14e17-dd6b-4ee5-b8fd-f8fccb58bf89
# ╟─870564c8-98d2-4c65-9669-a0eee31ef224
# ╠═c6b37c64-c5c1-420f-9ae9-be38a17555e7
# ╠═37bdaf1e-313c-45d9-b936-41c1d03cf9ab
# ╠═46514df5-36c2-4d5b-a08d-72c8fc531801
# ╠═6bc88fca-52e1-48d7-8a6b-a860466b5fae
# ╟─dd43a4ca-37b4-4f68-84ec-fb73a6fa8600
# ╠═5947159c-569f-46a5-ae6c-06126fa6d688
# ╟─e415e0c3-1ac2-447b-a26e-dcbd59688f48
# ╠═fb469df5-ec63-4175-9fc6-30e20029d70b
# ╠═3f6dacb4-147f-4271-8297-40019feb3899
# ╠═e7a59e58-9b7f-4ecc-82b5-461e21b1d864
# ╠═c8f5009e-f572-45d8-81af-7b24a741c9dc
# ╟─3b3eb864-5f3a-4bd2-9eed-7aa3ec78e254
