### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 710153ee-ab03-4085-8059-3660db1d8991
using Pkg

# ╔═╡ d8ffa73e-62de-4814-b929-f6b95a79e575
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ f10829ad-2b2f-4a16-89e8-06bb5f9cf05a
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

# ╔═╡ 89ec0b04-2ca0-44f3-94d4-95832ff70558
md"## See chapter 21 in Regression and Other Stories.

###### This notebook covers sections 21.3 to 21.5: regression discontinuity, comparisons within groups, and causes of effects. Notebook 21.01 covers instrumental variables."

# ╔═╡ 2a921bea-b5d9-4677-b3f9-962021735ad0
md" ###### Widen the notebook."

# ╔═╡ 296896e6-302c-450b-bb8e-0d13b2792d92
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

# ╔═╡ a2219f35-2794-4b4d-8078-f56fe41947e9
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ 3b743c25-a8b3-4bd1-b2bd-1937a80356bd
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

# ╔═╡ 01a20e99-709e-4e0d-8e30-c723446b5d22
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ d01cae69-1fe8-471a-a90a-bd58a5e725cb
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ 821cbe14-c3ab-4ed8-b7d2-07b7f15e6409
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ 40ba378c-287f-403d-8fef-9ece34cfd67e
md" ###### The joint instrumental variables model, a Stan version of the book's brms model: the first stage regresses the treatment on the instrument, the second the outcome on the treatment, with correlated errors. The priors are weakly informative."

# ╔═╡ d91bef8a-c560-475b-bb61-a7410839f074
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

# ╔═╡ 6dbcae33-2190-4ae8-8c7a-8d2e27b325c2
m21_iv = StanModel("m21_iv", stan21_iv);

# ╔═╡ 2bb0f00e-eee1-4693-82a2-44252a34139a
# instrumental variables fit: treatment t, outcome y, instrument z and covariates in both stages
function fit_iv(df, t::Symbol, y::Symbol, z::Symbol, covs::Vector{Symbol}=Symbol[]; seed=nothing)
	X1 = Matrix{Float64}(df[:, [z; covs]])
	X2 = Matrix{Float64}(df[:, [t; covs]])
	data = (N = nrow(df), K1 = size(X1, 2), K2 = size(X2, 2), X1 = X1, X2 = X2, T = Float64.(df[:, t]), y = Float64.(df[:, y]))
	post = posterior_df(stan(m21_iv, Sample(); data, seed))
	rename!(post, "b1.1" => "first_stage", "b2.1" => "effect")
	(post = post, ms = model_summary(post, ["first_stage", "effect", "sigma.1", "sigma.2", "rho"]))
end

# ╔═╡ a143cf79-08df-4f7e-842f-bfb6b09181df
md" ### 21.3 Regression discontinuity: known assignment mechanism but no overlap.

###### Chile's P-900 program (from 1990) gave resources to public schools whose average fourth-grade test scores were below a regional cutoff. The assignment variable `rule2` is a school's average score minus its region's cutoff, so schools with `rule2 < 0` are `eligible`; `p90` records whether a school actually took part. The outcome is the school's average reading score in 1992; `read88` and `math88` are pre-test scores. The data are the large urban schools."

# ╔═╡ 5db5d60a-4857-469c-9bdf-3e7c89f428bd
chile = CSV.read(ros_datadir("ChileSchools", "chile.csv"), DataFrame);

# ╔═╡ 0871b378-aff2-41be-8d3b-8573244f5f3a
(schools = nrow(chile), near_cutoff = sum(abs.(chile.rule2) .< 5))

# ╔═╡ 527d531e-3ee1-42f6-a377-1c9ccbba5de4
md" ###### The assignment rule was not strictly followed, a fuzzy discontinuity. Participation by eligibility (book, near the cutoff: 5% of ineligible schools took part, 61% of eligible ones):"

# ╔═╡ 1af65c1b-b50b-4280-86de-6f57b4aa5029
let
	near = abs.(chile.rule2) .< 5
	(all_ineligible = mean(chile.p90[chile.eligible .== 0]), all_eligible = mean(chile.p90[chile.eligible .== 1]),
		near_ineligible = mean(chile.p90[near .& (chile.eligible .== 0)]), near_eligible = mean(chile.p90[near .& (chile.eligible .== 1)]))
end

# ╔═╡ ebf07c88-b35a-4edb-983e-fd1890ad9a5b
md" ###### The analysis estimates the intent-to-treat effect of eligibility. Fits to all the data and to schools within 5 points of the cutoff (book, near the cutoff: 59.8, 2.2 with se 1.0, 0.9, σ 7.2):"

# ╔═╡ 26cbbc89-b0e1-4ad8-8ed6-bbbc57bc70b5
chile_near = chile[abs.(chile.rule2) .< 5, :];

# ╔═╡ 8f6afb27-4330-446e-8726-7439cf6463c5
fit_1a = fit_lm(chile, :read92, [:eligible, :rule2]; seed=1);

# ╔═╡ 9c8b54e1-4d32-4fb0-bb37-c11193a5139f
fit_1b = fit_lm(chile_near, :read92, [:eligible, :rule2]; seed=2);

# ╔═╡ 7643fd4a-522d-4bb2-ba4a-a7ebb3275f91
fit_1b.ms

# ╔═╡ fe9f3e91-52f8-42cd-b40b-11c04cbc4a31
md" ###### Figure 21.2: reading scores in 1992 against the assignment variable, (a) all the data, (b) near the cutoff; eligible schools in black, others in grey, with the fitted lines and their jump at the cutoff."

# ╔═╡ 4363a813-7a66-4cf6-8dd9-b0fbb5389f87
function rd_plot!(ax, x, y, eligible, a, τ, b; xlims, markersize=4)
	scatter!(ax, x[eligible .== 0], y[eligible .== 0]; color=:grey60, markersize)
	scatter!(ax, x[eligible .== 1], y[eligible .== 1]; color=:black, markersize)
	lines!(ax, [xlims[1], 0], a + τ .+ b .* [xlims[1], 0]; color=:black, linewidth=2)
	lines!(ax, [0, xlims[2]], a .+ b .* [0, xlims[2]]; color=:grey40, linewidth=2)
	vlines!(ax, [0]; color=:black, linestyle=:dot)
	xlims!(ax, xlims...)
end

# ╔═╡ 8ee55971-16f4-4f44-8488-cee0fee32446
let
	f = Figure(; size=(1000, 400))
	med(fit, c) = median(fit.post[:, c])
	ax = Axis(f[1, 1]; title="All the data", xlabel="Assignment variable", ylabel="Post-test")
	rd_plot!(ax, chile.rule2, chile.read92, chile.eligible, med(fit_1a, "Intercept"), med(fit_1a, "eligible"), med(fit_1a, "rule2"); xlims=extrema(chile.rule2))
	ax = Axis(f[1, 2]; title="Restricting to data near the cutoff", xlabel="Assignment variable", ylabel="Post-test")
	rd_plot!(ax, chile_near.rule2, chile_near.read92, chile_near.eligible, med(fit_1b, "Intercept"), med(fit_1b, "eligible"), med(fit_1b, "rule2"); xlims=(-5, 5))
	f
end

# ╔═╡ d624b191-c38d-4986-a794-5cb912a81687
md" ###### Adjusting also for the 1988 reading and math scores (book: 23.4, 2.1 with se 0.9, 0.1, 0.6, 0.2, σ 6.9):"

# ╔═╡ 86f8122f-64d8-4980-a5d4-d88dec549442
fit_3b = fit_lm(chile_near, :read92, [:eligible, :rule2, :read88, :math88]; seed=3);

# ╔═╡ 4fbb55e5-b9a9-4285-9b3e-a7c4b12108e9
fit_3b.ms

# ╔═╡ 78bffe25-1b72-44b1-99f6-e6aaaca758b8
md" ###### Figure 21.3: the outcome adjusted for the pre-tests, y − β₂ (read88 − mean) − β₃ (math88 − mean), (a) for each school and (b) as averages in 20 bins, with the same fitted lines."

# ╔═╡ b5608c1d-1c7d-4ba0-b970-0c2a50d0d594
let
	p = fit_3b.post
	β = Dict(c => median(p[:, c]) for c in names(p))
	d = chile_near
	y_adj = d.read92 .- β["read88"] .* (d.read88 .- mean(chile.read88)) .- β["math88"] .* (d.math88 .- mean(chile.math88))
	a = β["Intercept"] + β["read88"] * mean(chile.read88) + β["math88"] * mean(chile.math88)
	f = Figure(; size=(1000, 400))
	ax = Axis(f[1, 1]; title="Adjusting for pre-test scores", xlabel="Assignment variable", ylabel="Adjusted outcome")
	rd_plot!(ax, d.rule2, y_adj, d.eligible, a, β["eligible"], β["rule2"]; xlims=(-5, 5))
	cuts = range(-5, 5; length=21)
	xb = [mean(d.rule2[(d.rule2 .> cuts[i]) .& (d.rule2 .<= cuts[i+1])]) for i in 1:20]
	yb = [mean(y_adj[(d.rule2 .> cuts[i]) .& (d.rule2 .<= cuts[i+1])]) for i in 1:20]
	ax = Axis(f[1, 2]; title="Binned averages with same regression lines", xlabel="Assignment variable", ylabel="Adjusted outcome")
	rd_plot!(ax, xb, yb, Int.(xb .< 0), a, β["eligible"], β["rule2"]; xlims=(-5, 5), markersize=12)
	f
end

# ╔═╡ 6d443997-bb7d-434e-bd46-9e2a6e341edd
md" ###### With an interaction of eligibility and the standardized reading pre-test, which the data are too noisy to estimate (book: 65.6, 1.5, 0.1, 6.3, 1.4, −0.6 with se 1.4):"

# ╔═╡ 044eb7db-2db7-4bbd-98eb-54c554df3c9f
fit_5b = let
	d = copy(chile)
	d.z_read88 = (d.read88 .- mean(d.read88)) ./ std(d.read88)
	d.z_math88 = (d.math88 .- mean(d.math88)) ./ std(d.math88)
	d.eligible_z_read88 = d.eligible .* d.z_read88
	fit_lm(d[abs.(d.rule2) .< 5, :], :read92, [:eligible, :rule2, :z_read88, :z_math88, :eligible_z_read88]; seed=5)
end;

# ╔═╡ afbab715-5c8a-44a1-9d92-993bc12db4dd
fit_5b.ms

# ╔═╡ 56a1a963-30c3-45dc-92cd-6af24bba1033
md" ###### The same model as `fit_3b` fit to all the data is more precise but relies on extrapolation far from the cutoff (book: 21.6, 1.9 with se 0.4, 0.0, 0.7, 0.1, σ 6.7):"

# ╔═╡ 43f701fb-dc62-4ebb-8700-25cb7b0635d9
fit_3a = fit_lm(chile, :read92, [:eligible, :rule2, :read88, :math88]; seed=6);

# ╔═╡ f372aefd-ed9b-469e-86a8-d1f04477d844
fit_3a.ms

# ╔═╡ 37806e3b-8232-4011-a3c4-6b9173160b95
md" ###### Fuzzy regression discontinuity as instrumental variables: near the cutoff, eligibility is the instrument for participation in P-900. With the gain score from 1988 to 1992 as the outcome (the book's code reports 5.1 with se 0.9; the text says about 5 points):"

# ╔═╡ e878bf77-03bd-4325-88c6-553bd0c904b3
iv_rd = let
	d = copy(chile_near)
	d.diff_read92 = d.read92 .- d.read88
	fit_iv(d, :p90, :diff_read92, :eligible; seed=7)
end;

# ╔═╡ cc426a56-ac74-43b6-82c1-660453fb795c
iv_rd.ms

# ╔═╡ 0ed50ed9-affb-4c66-89e0-8c006d52aa4a
md" ###### This estimate applies to the schools near the cutoff that would take part only if eligible, and it requires the exclusion restriction: being eligible affects scores only through taking part."

# ╔═╡ a60a814e-6673-4d7b-ab34-be580b4599a7
md" ### 21.4 Identification using variation within or between groups.

###### Comparing within groups (for example twins) adjusts for everything the members of a group share, measured or not. A simulation: pairs of twins share an unmeasured family factor that lowers birth weight and the outcome; birth weight affects the outcome with slope 1. The regression across children is confounded; the regression of the within-pair differences is not."

# ╔═╡ dc10e6d9-e6b9-46dc-b84b-03b19d66809f
twins = let
	rng = StableRNG(214)
	n = 500
	u = randn(rng, n)                                  # shared family factor
	bw = repeat(-0.8 .* u; inner=2) .+ randn(rng, 2n)  # birth weight (standardized)
	y = 1.0 .* bw .+ repeat(3 .* u; inner=2) .+ randn(rng, 2n)
	DataFrame(pair = repeat(1:n; inner=2), bw = bw, y = y)
end;

# ╔═╡ 93d0b4c1-bcdf-4daf-b6f1-daf1c8466bbc
let
	d = twins
	across = coef(lm(@formula(y ~ bw), d))[2]
	dy = d.y[2:2:end] .- d.y[1:2:end]
	dbw = d.bw[2:2:end] .- d.bw[1:2:end]
	within = coef(lm(@formula(dy ~ 0 + dbw), DataFrame(dy = dy, dbw = dbw)))[1]
	(true_effect = 1.0, across_children = across, within_pairs = within)
end

# ╔═╡ 0537b595-4ab6-4561-a373-b67fbea9059d
md" ###### The within-pair comparison only works where the treatment varies within groups. Other designs in this section: within-person controls, which risk adjusting for post-treatment variables, and difference-in-differences, which compares the change over time in a treated group with that in a control group and assumes parallel trends without the treatment.

### 21.5 Causes of effects and effects of causes.

###### The book distinguishes forward causal questions (what is the effect of a treatment?) from reverse ones (what caused an observed pattern?), and argues that reverse questions are best treated as prompts for new hypotheses and models, which are then studied as forward questions."

# ╔═╡ Cell order:
# ╠═710153ee-ab03-4085-8059-3660db1d8991
# ╠═d8ffa73e-62de-4814-b929-f6b95a79e575
# ╠═f10829ad-2b2f-4a16-89e8-06bb5f9cf05a
# ╟─89ec0b04-2ca0-44f3-94d4-95832ff70558
# ╟─2a921bea-b5d9-4677-b3f9-962021735ad0
# ╟─296896e6-302c-450b-bb8e-0d13b2792d92
# ╟─a2219f35-2794-4b4d-8078-f56fe41947e9
# ╠═3b743c25-a8b3-4bd1-b2bd-1937a80356bd
# ╠═01a20e99-709e-4e0d-8e30-c723446b5d22
# ╠═d01cae69-1fe8-471a-a90a-bd58a5e725cb
# ╠═821cbe14-c3ab-4ed8-b7d2-07b7f15e6409
# ╟─40ba378c-287f-403d-8fef-9ece34cfd67e
# ╠═d91bef8a-c560-475b-bb61-a7410839f074
# ╠═6dbcae33-2190-4ae8-8c7a-8d2e27b325c2
# ╠═2bb0f00e-eee1-4693-82a2-44252a34139a
# ╟─a143cf79-08df-4f7e-842f-bfb6b09181df
# ╠═5db5d60a-4857-469c-9bdf-3e7c89f428bd
# ╠═0871b378-aff2-41be-8d3b-8573244f5f3a
# ╟─527d531e-3ee1-42f6-a377-1c9ccbba5de4
# ╠═1af65c1b-b50b-4280-86de-6f57b4aa5029
# ╟─ebf07c88-b35a-4edb-983e-fd1890ad9a5b
# ╠═26cbbc89-b0e1-4ad8-8ed6-bbbc57bc70b5
# ╠═8f6afb27-4330-446e-8726-7439cf6463c5
# ╠═9c8b54e1-4d32-4fb0-bb37-c11193a5139f
# ╠═7643fd4a-522d-4bb2-ba4a-a7ebb3275f91
# ╟─fe9f3e91-52f8-42cd-b40b-11c04cbc4a31
# ╠═4363a813-7a66-4cf6-8dd9-b0fbb5389f87
# ╠═8ee55971-16f4-4f44-8488-cee0fee32446
# ╟─d624b191-c38d-4986-a794-5cb912a81687
# ╠═86f8122f-64d8-4980-a5d4-d88dec549442
# ╠═4fbb55e5-b9a9-4285-9b3e-a7c4b12108e9
# ╟─78bffe25-1b72-44b1-99f6-e6aaaca758b8
# ╠═b5608c1d-1c7d-4ba0-b970-0c2a50d0d594
# ╟─6d443997-bb7d-434e-bd46-9e2a6e341edd
# ╠═044eb7db-2db7-4bbd-98eb-54c554df3c9f
# ╠═afbab715-5c8a-44a1-9d92-993bc12db4dd
# ╟─56a1a963-30c3-45dc-92cd-6af24bba1033
# ╠═43f701fb-dc62-4ebb-8700-25cb7b0635d9
# ╠═f372aefd-ed9b-469e-86a8-d1f04477d844
# ╟─37806e3b-8232-4011-a3c4-6b9173160b95
# ╠═e878bf77-03bd-4325-88c6-553bd0c904b3
# ╠═cc426a56-ac74-43b6-82c1-660453fb795c
# ╟─0ed50ed9-affb-4c66-89e0-8c006d52aa4a
# ╟─a60a814e-6673-4d7b-ab34-be580b4599a7
# ╠═dc10e6d9-e6b9-46dc-b84b-03b19d66809f
# ╠═93d0b4c1-bcdf-4daf-b6f1-daf1c8466bbc
# ╟─0537b595-4ab6-4561-a373-b67fbea9059d
