### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b6cee0f1-105f-492f-8eeb-5a0168bc47a7
using Pkg

# ╔═╡ d89ae762-4deb-4a2c-a9c2-e614aabab68e
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 08f7d5a0-dc73-4ac5-b244-298ca29eec43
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

# ╔═╡ 83beaee7-6e8a-4617-9af7-8c9d9e567b50
md"## See chapter 16 in Regression and Other Stories.

###### This notebook covers sections 16.4 to 16.6. Notebook 16.01 covers sections 16.1 to 16.3."

# ╔═╡ 4c28a277-f1ba-4531-a47e-735109e85940
md" ###### Widen the notebook."

# ╔═╡ 32fecf2e-1dc6-4c6c-aafe-09f29b8938fa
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

# ╔═╡ 711f6f07-5415-412a-807a-79c1c3bcc077
md" ###### All fits use one Stan model for linear regression with rstanarm's default weakly informative priors, so the results can be compared with the book's `stan_glm` output. `fit_lm` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ c40d98c4-01c6-46f0-b328-dba6eb73a68e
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

# ╔═╡ 45f5f4dc-5820-4bbd-8a45-f4f9f958064c
m11_lm = StanModel("m11_lm", stan11_lm);

# ╔═╡ 4653bcb7-3d51-44b6-bc4d-5f7177716a47
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m11_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	# draws × observations: the linear predictor and the log likelihood
	mu = post.Intercept .+ (isempty(xs) ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	(post = post[:, pars], ms = model_summary(post, pars), mu = mu, log_lik = Matrix(post[:, r"^log_lik"]))
end

# ╔═╡ fe924c85-e580-4a53-8e10-8bcb90060daa
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ 8fff6892-f0f8-41c6-babb-e0801046881d
md" ### 16.4 Interactions are harder to estimate than main effects.

###### With 80% power for the main effect (z-score 2.8), an interaction of the same size has twice the standard error, so its z-score is 1.4. Its power, and the average z-score of the \"significant\" estimates from a million simulated experiments. The book reads this average, 2.6, as the factor of overestimation; relative to the true z-score of 1.4 it is a factor of about 1.9."

# ╔═╡ cca38c13-5785-4f06-afe1-c4ecef81e59a
let
	rng = StableRNG(164)
	raw = rand(rng, Normal(1.4, 1), 10^6)
	(power_main = ccdf(Normal(2.8, 1), 1.96), power_interaction = ccdf(Normal(1.4, 1), 1.96),
		mean_significant = mean(raw[raw .> 1.96]), exaggeration = mean(raw[raw .> 1.96]) / 1.4)
end

# ╔═╡ 7058b2e0-fa34-464d-89a5-abe25b48c462
md" ###### An interaction half the size of the main effect has a z-score of 0.7, so it needs 16 times the sample size to be estimated with the same relative precision:"

# ╔═╡ 20de3c35-0329-4f1b-9dea-9866d7c12345
(z_half_size = 2.8 / 4, sample_size_factor = (2 * 2)^2)

# ╔═╡ ef5da191-7e18-4929-b531-d522853b14b4
md" ###### Simulated regressions: 1000 points of pure noise (σ = 10) and two binary predictors, coded as −0.5/0.5, 0/1 and −1/1. Only the standard errors matter: 2σ/√n = 0.63 for main effects and 4σ/√n = 1.26 for the interaction with the −0.5/0.5 coding."

# ╔═╡ 1bc782cd-7448-4496-881c-e93f2b367414
fake_x = let
	rng = StableRNG(1641)
	n = 1000
	y = rand(rng, Normal(0, 10), n)
	u1, u2 = rand(rng, Bool, n), rand(rng, Bool, n)
	df = DataFrame(y = y)
	for (name, lo, hi) in (("c", -0.5, 0.5), ("b", 0, 1), ("w", -1, 1))
		df[!, "x1_$name"] = ifelse.(u1, hi, lo)
		df[!, "x2_$name"] = ifelse.(u2, hi, lo)
		df[!, "x12_$name"] = df[:, "x1_$name"] .* df[:, "x2_$name"]
	end
	df
end;

# ╔═╡ dd16cbf8-c2f5-464a-9c25-614864196fab
coding_fits = map((centered = "c", zero_one = "b", minus_one_one = "w")) do c
	fit = fit_lm(fake_x, :y, Symbol.(["x1_$c", "x2_$c", "x12_$c"]); seed=1)
	mad_sd = [round(mad(fit.post[:, p]); digits=2) for p in names(fit.post)]
	(; zip(Symbol.(["Intercept", "x1", "x2", "x1_x2", "sigma"]), mad_sd)...)
end

# ╔═╡ aa1cd763-b5d0-4d97-9ee5-33afa15e7468
md" ###### With 0/1 coding the main effects are comparisons at the other predictor's zero, using half the data, so their standard errors grow by √2; with −1/1 coding the main effects' standard errors are halved and the interaction's divided by 4."

# ╔═╡ a45e7b9c-d047-4c21-a502-d932900a0e8c
(two_sigma_sqrt_n = 2 * 10 / sqrt(1000), four_sigma_sqrt_n = 4 * 10 / sqrt(1000), zero_one_main = 2 * sqrt(2) * 10 / sqrt(1000))

# ╔═╡ 05a99453-35e9-447c-9e8f-4d94efb10446
md" ### 16.5 Design calculations after the data have been collected.

###### The beauty and sex ratio study: a difference of 8% with standard error 3%. Any true difference is probably below 0.5%. For true differences of 0, 0.2% and 0.5%: the probabilities of a significant estimate in the right and in the wrong direction, and the type S error rate:"

# ╔═╡ f2a0d5ee-fe07-4ce7-b4ad-984b7280ff56
let
	se = 3
	DataFrame(map([0, 0.2, 0.5]) do θ
		pos, neg = ccdf(Normal(θ, se), 2se), cdf(Normal(θ, se), -2se)
		(true_difference = θ, significant_positive = round(pos; digits=3), significant_negative = round(neg; digits=3),
			type_s = round(neg / (pos + neg); digits=2), exaggeration_at_least = θ == 0 ? Inf : round(2se / θ; digits=0))
	end)
end

# ╔═╡ 1e3a80f5-ea04-49d6-a387-37d96ca106a5
md" ### 16.6 Design analysis using fake-data simulation.

###### A randomized experiment on 100 students in which the intervention adds 5 points to each final exam score:"

# ╔═╡ 0ad472cf-6aee-4746-bcd9-a306349f486e
function fake_experiment(rng; n=100)
	y_if_control = rand(rng, Normal(60, 20), n)
	y_if_treated = y_if_control .+ 5
	z = shuffle(rng, repeat([0, 1], n ÷ 2))
	DataFrame(y = ifelse.(z .== 1, y_if_treated, y_if_control), z = z)
end

# ╔═╡ d97683ce-3598-4a11-88e1-b3e32e76dec3
fake_1 = fake_experiment(StableRNG(166));

# ╔═╡ fb669b58-1a65-4169-b0c5-abbe7a0098cf
md" ###### The difference in means and its standard error, which the regression on z reproduces:"

# ╔═╡ 159c9a54-3798-429f-b5d9-f5eed59e9ea2
(diff = mean(fake_1.y[fake_1.z .== 1]) - mean(fake_1.y[fake_1.z .== 0]), se_diff = sqrt(var(fake_1.y[fake_1.z .== 0]) / 50 + var(fake_1.y[fake_1.z .== 1]) / 50))

# ╔═╡ c3ad6028-ea52-46a0-82b8-a840480a8376
fit_1a = fit_lm(fake_1, :y, [:z]; seed=1);

# ╔═╡ a805a4d5-b97b-4985-bb2c-39fef9ed05f9
fit_1a.ms

# ╔═╡ 8f608312-1394-4371-841d-b439e32ed0d7
md" ###### Focus on the standard error of about 4, not on the noisy estimate: a second batch of 100 students gives a quite different estimate with a similar standard error."

# ╔═╡ 7b8def18-9779-4e74-9a56-2ffc4184c38a
fit_1a_again = fit_lm(fake_experiment(StableRNG(1662)), :y, [:z]; seed=2);

# ╔═╡ f56a26e1-ffea-4ea9-8d17-6b954e1a8b05
fit_1a_again.ms

# ╔═╡ c7085a04-1673-44f6-9dc1-464ff5661246
md" ###### Halving the standard error needs four times the students, about 400. A pre-test simulated independently of the outcomes does not help:"

# ╔═╡ aa729b95-b994-4323-9603-eb2f57aec503
fake_1x = let
	d = copy(fake_1)
	d.x = rand(StableRNG(1663), Normal(50, 20), nrow(d))
	d
end;

# ╔═╡ af343f8d-f431-4cd6-83dd-022afc5307e1
fit_1b = fit_lm(fake_1x, :y, [:z, :x]; seed=3);

# ╔═╡ 4ea6b20e-91d4-42c8-8812-838bbb3ade29
fit_1b.ms

# ╔═╡ 783ae895-c20c-472a-ac86-2c4d6470e04a
md" ###### A pre-test that shares a true ability (mean 50, sd 16) with the final exam, each with its own noise (sd 12); the final exam adds 10 points, or 15 with the treatment:"

# ╔═╡ 2d31c462-2fec-496f-b999-a87b650b3227
function fake_world(rng; n=100)
	true_ability = rand(rng, Normal(50, 16), n)
	x = true_ability .+ rand(rng, Normal(0, 12), n)
	y_if_control = true_ability .+ rand(rng, Normal(0, 12), n) .+ 10
	(x = x, y_if_control = y_if_control, y_if_treated = y_if_control .+ 5)
end

# ╔═╡ b84f4ec4-77c2-4c59-9d00-2de34ef943b1
fake_2 = let
	rng = StableRNG(1664)
	w = fake_world(rng)
	z = shuffle(rng, repeat([0, 1], 50))
	DataFrame(x = w.x, y = ifelse.(z .== 1, w.y_if_treated, w.y_if_control), z = z)
end;

# ╔═╡ 86016f7b-78e1-4744-94a1-26878a840c53
fit_2a = fit_lm(fake_2, :y, [:z]; seed=4);

# ╔═╡ 906272e1-2c35-4554-81ef-001e66648ceb
fit_2a.ms

# ╔═╡ 9118dda6-a647-4040-8595-0015f2ac986c
fit_2b = fit_lm(fake_2, :y, [:z, :x]; seed=5);

# ╔═╡ ba89d5cf-fe9c-490f-9147-47aa7649d9ff
fit_2b.ms

# ╔═╡ 3127b9fb-26fa-4b55-a9c3-2b321ca8de84
md" ###### Adjusting for the pre-test reduces the residual sd by about a third:"

# ╔═╡ 16a73951-b33d-4416-82c0-8468700fb399
1 - median(fit_2b.post.sigma) / median(fit_2a.post.sigma)

# ╔═╡ d7c32db4-dc27-48cd-8503-f958631ba988
md" ###### Selection bias: students with lower pre-test scores are more likely to be treated, Pr(z = 1) = logit⁻¹(−(x − 50)/20)."

# ╔═╡ 1fadf1c5-123e-4469-820c-b42bed4871b8
fake_3 = let
	rng = StableRNG(1665)
	w = fake_world(rng)
	z = [rand(rng) < invlogit(-(xᵢ - 50) / 20) ? 1 : 0 for xᵢ in w.x]
	DataFrame(x = w.x, y = ifelse.(z .== 1, w.y_if_treated, w.y_if_control), z = z)
end;

# ╔═╡ b9bd2f18-be5e-4391-8d44-2fcf39e79d42
md" ###### Figure 16.5: the assignment probability and the simulated assignments."

# ╔═╡ 8dd96589-12f7-426c-94c9-c35e3b96534f
let
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; xlabel="Pre-test score", ylabel="Pr (z=1)")
	x = LinRange(0, 100, 200)
	lines!(ax, x, invlogit.(-(x .- 50) ./ 20); color=:black)
	scatter!(ax, fake_3.x, fake_3.z; color=:black, markersize=6)
	text!(ax, 60, 0.92; text="(assigned to treatment group, z=1)", fontsize=11)
	text!(ax, 5, 0.05; text="(assigned to control group, z=0)", fontsize=11)
	f
end

# ╔═╡ 3bf9c302-f264-4bb4-8ae6-d130fd310951
md" ###### 50 simulated experiments with this assignment rule: the average estimate and standard error of the simple comparison and of the regression adjusted for the pre-test. The true effect is 5. To keep this fast the 100 regressions are least squares fits (GLM), which agree closely with Stan fits with weak priors here."

# ╔═╡ 650ce462-def4-4e95-a1d0-95f60b66b347
experiments = let
	rng = StableRNG(1666)
	rows = map(1:50) do _
		w = fake_world(rng)
		z = [rand(rng) < invlogit(-(xᵢ - 50) / 20) ? 1 : 0 for xᵢ in w.x]
		d = DataFrame(x = w.x, y = ifelse.(z .== 1, w.y_if_treated, w.y_if_control), z = z)
		a, b = lm(@formula(y ~ z), d), lm(@formula(y ~ z + x), d)
		(simple = coef(a)[2], simple_se = stderror(a)[2], adjusted = coef(b)[2], adjusted_se = stderror(b)[2])
	end
	DataFrame(rows)
end;

# ╔═╡ 7968febf-b06b-4e23-b443-b857e1e8b83a
DataFrame(method = ["Simple", "Adjusted"], estimate = round.([mean(experiments.simple), mean(experiments.adjusted)]; digits=1),
	se = round.([mean(experiments.simple_se), mean(experiments.adjusted_se)]; digits=1))

# ╔═╡ 5bd671fb-30e5-4bfe-883a-8e795509bb78
md" ###### The simple comparison is badly biased; the adjusted estimate is close to 5. With a nonlinear relation between pre-test and outcome, or selection on an unobserved variable, the adjusted estimate could be biased too."

# ╔═╡ Cell order:
# ╠═b6cee0f1-105f-492f-8eeb-5a0168bc47a7
# ╠═d89ae762-4deb-4a2c-a9c2-e614aabab68e
# ╠═08f7d5a0-dc73-4ac5-b244-298ca29eec43
# ╟─83beaee7-6e8a-4617-9af7-8c9d9e567b50
# ╟─4c28a277-f1ba-4531-a47e-735109e85940
# ╟─32fecf2e-1dc6-4c6c-aafe-09f29b8938fa
# ╟─711f6f07-5415-412a-807a-79c1c3bcc077
# ╠═c40d98c4-01c6-46f0-b328-dba6eb73a68e
# ╠═45f5f4dc-5820-4bbd-8a45-f4f9f958064c
# ╠═4653bcb7-3d51-44b6-bc4d-5f7177716a47
# ╠═fe924c85-e580-4a53-8e10-8bcb90060daa
# ╟─8fff6892-f0f8-41c6-babb-e0801046881d
# ╠═cca38c13-5785-4f06-afe1-c4ecef81e59a
# ╟─7058b2e0-fa34-464d-89a5-abe25b48c462
# ╠═20de3c35-0329-4f1b-9dea-9866d7c12345
# ╟─ef5da191-7e18-4929-b531-d522853b14b4
# ╠═1bc782cd-7448-4496-881c-e93f2b367414
# ╠═dd16cbf8-c2f5-464a-9c25-614864196fab
# ╟─aa1cd763-b5d0-4d97-9ee5-33afa15e7468
# ╠═a45e7b9c-d047-4c21-a502-d932900a0e8c
# ╟─05a99453-35e9-447c-9e8f-4d94efb10446
# ╠═f2a0d5ee-fe07-4ce7-b4ad-984b7280ff56
# ╟─1e3a80f5-ea04-49d6-a387-37d96ca106a5
# ╠═0ad472cf-6aee-4746-bcd9-a306349f486e
# ╠═d97683ce-3598-4a11-88e1-b3e32e76dec3
# ╟─fb669b58-1a65-4169-b0c5-abbe7a0098cf
# ╠═159c9a54-3798-429f-b5d9-f5eed59e9ea2
# ╠═c3ad6028-ea52-46a0-82b8-a840480a8376
# ╠═a805a4d5-b97b-4985-bb2c-39fef9ed05f9
# ╟─8f608312-1394-4371-841d-b439e32ed0d7
# ╠═7b8def18-9779-4e74-9a56-2ffc4184c38a
# ╠═f56a26e1-ffea-4ea9-8d17-6b954e1a8b05
# ╟─c7085a04-1673-44f6-9dc1-464ff5661246
# ╠═aa729b95-b994-4323-9603-eb2f57aec503
# ╠═af343f8d-f431-4cd6-83dd-022afc5307e1
# ╠═4ea6b20e-91d4-42c8-8812-838bbb3ade29
# ╟─783ae895-c20c-472a-ac86-2c4d6470e04a
# ╠═2d31c462-2fec-496f-b999-a87b650b3227
# ╠═b84f4ec4-77c2-4c59-9d00-2de34ef943b1
# ╠═86016f7b-78e1-4744-94a1-26878a840c53
# ╠═906272e1-2c35-4554-81ef-001e66648ceb
# ╠═9118dda6-a647-4040-8595-0015f2ac986c
# ╠═ba89d5cf-fe9c-490f-9147-47aa7649d9ff
# ╟─3127b9fb-26fa-4b55-a9c3-2b321ca8de84
# ╠═16a73951-b33d-4416-82c0-8468700fb399
# ╟─d7c32db4-dc27-48cd-8503-f958631ba988
# ╠═1fadf1c5-123e-4469-820c-b42bed4871b8
# ╟─b9bd2f18-be5e-4391-8d44-2fcf39e79d42
# ╠═8dd96589-12f7-426c-94c9-c35e3b96534f
# ╟─3bf9c302-f264-4bb4-8ae6-d130fd310951
# ╠═650ce462-def4-4e95-a1d0-95f60b66b347
# ╠═7968febf-b06b-4e23-b443-b857e1e8b83a
# ╟─5bd671fb-30e5-4bfe-883a-8e795509bb78
