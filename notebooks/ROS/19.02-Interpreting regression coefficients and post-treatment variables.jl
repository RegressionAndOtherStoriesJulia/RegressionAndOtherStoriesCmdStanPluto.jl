### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c3c973ae-d9a3-4b3e-bfa4-8e5c46497b1a
using Pkg

# ╔═╡ 4d5541d7-49a6-4fac-83b3-2919c36456ea
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ c1bd5ccf-6b1c-40a5-8513-f4be3ecb0943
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

# ╔═╡ a31a399b-2f8e-409b-9a29-65bde18612bd
md"## See chapter 19 in Regression and Other Stories.

###### This notebook covers sections 19.5 to 19.7. Notebook 19.01 covers sections 19.1 to 19.4."

# ╔═╡ 051e951b-b68f-4c0d-b232-67cb0c899be2
md" ###### Widen the notebook."

# ╔═╡ a5ccd32d-6fd8-4f4c-99d2-a435c4a9edc0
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

# ╔═╡ fa0982f1-f3d0-4533-82a7-7394692b2abf
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ 27028ede-2e3c-4b6d-af7d-139d128914a7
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

# ╔═╡ a24de41e-ea7f-42bc-95fc-a8daf184f8de
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ 157608c9-e7d1-43b4-8b0e-8aa3c88b5842
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ 28fc38cd-bc87-4eb6-b9e3-eb199133d7ae
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ a79b7dbc-8ec8-4e37-9bef-64f7b9b889c5
md" ### 19.5 Challenges of interpreting regression coefficients as treatment effects.

###### A meta-analysis of 39 randomized survey experiments on incentives, with 101 conditions. Each of the 62 rows compares an incentive condition with the baseline of its survey: `rr_diff` is the difference in response rate (percentage points), `value` the difference in incentive value (1999 dollars), and indicators for prepaid incentives, gifts (rather than cash) and high-burden surveys."

# ╔═╡ a8a47f5a-12ef-4110-bfd5-e0f228f584da
incentives = CSV.read(ros_datadir("Incentives", "incentives.csv"), DataFrame);

# ╔═╡ 6003ae69-048a-4a76-81aa-74347e4663b6
first(incentives, 5)

# ╔═╡ 3c4b26df-ea1c-4251-bfbc-6126368e5ed7
md" ###### Figure 19.8 (book: 1.6 ± 1.8, 0.12 ± 0.05, 4.0 ± 2.1, −5.4 ± 2.2, 2.9 ± 1.6):"

# ╔═╡ ad08bd10-72da-4ab0-9942-c0daaa64807c
fit_incentives = fit_lm(incentives, :rr_diff, [:value, :prepay, :gift, :burden]; seed=1);

# ╔═╡ 55525984-21a9-48cb-ad50-1ce4fe7acf50
fit_incentives.ms

# ╔═╡ 8487a574-249b-4d80-88c6-702e5be89838
md" ###### The conditions were randomized within each survey, but which kinds of incentives were tried was not randomized between surveys, so these coefficients compare surveys and are not causal effects. Taken literally, a postpaid mug worth $3 in a low-burden survey would reduce the response rate:"

# ╔═╡ 8505f349-e65e-4d60-aba4-0a04a1509455
let
	p = fit_incentives.post
	median(p.Intercept .+ 3 .* p.value .+ p.gift)
end

# ╔═╡ dfbc2376-a1e8-4110-830b-40a87952936a
md" ### 19.6 Do not adjust for post-treatment variables.

###### A hypothetical randomized program of social services. Its effect on the child's IQ score y is wanted; q is a parenting quality score measured after the treatment and x a standardized pre-treatment variable. Following equation (19.3), the treatment raises q by 0.2. Figure 19.9: two families with the same observed q = 0.5 and x = 0, one control and one treated, have different potential parenting qualities:"

# ╔═╡ c7e0a816-731d-4d0a-9932-88e5ee69383a
DataFrame(unit = [1, 2], x = [0, 0], z = [0, 1], q = [0.5, 0.5], q0 = [0.5, 0.3], q1 = [0.7, 0.5])

# ╔═╡ 43596d13-08f3-4549-8820-3ba3a223e7c4
md" ###### A simulation makes the bias visible. Each family has an underlying parenting skill u; q0 = 0.3 + 0.1 x + u and q1 = q0 + 0.2, and y depends on u and x, with a treatment effect of 5 IQ points. Adjusting for the observed q compares treated families with lower skill to control families with higher skill:"

# ╔═╡ cc461513-79d1-4857-8f99-1165121956b6
post_treatment = let
	rng = StableRNG(196)
	n = 1000
	x = randn(rng, n)
	u = 0.1 .* randn(rng, n)
	z = shuffle(rng, repeat([0, 1], n ÷ 2))
	q = 0.3 .+ 0.2 .* z .+ 0.1 .* x .+ u
	y = 100 .+ 5 .* z .+ 3 .* x .+ 60 .* u .+ 3 .* randn(rng, n)
	DataFrame(x = x, z = z, q = q, y = y)
end;

# ╔═╡ 5ae1960d-2eed-412b-abe3-62487d407d86
fit_post_1 = fit_lm(post_treatment, :y, [:z, :x]; seed=2);

# ╔═╡ 905d4606-0227-4cc2-9d07-441ce0113ca1
fit_post_1.ms

# ╔═╡ e689310d-08ac-4642-bd0e-464738c2c272
fit_post_2 = fit_lm(post_treatment, :y, [:z, :x, :q]; seed=3);

# ╔═╡ 8eda75cc-13bf-4b39-93ef-0ea74648c030
fit_post_2.ms

# ╔═╡ c3220bf6-c2ba-417f-86dc-6d83cf4f1c18
md" ###### The first regression estimates the effect of 5, up to sampling error; the second, adjusting for the intermediate outcome q, fits better but its coefficient of z is far from any causal effect."

# ╔═╡ 5862edeb-3acf-4292-b480-c8652835005a
md" ### 19.7 Intermediate outcomes and causal paths.

###### Figure 19.10: three kinds of parents, by their potential parenting quality under control and treatment, with the children's potential IQ scores and the proportions of the sample."

# ╔═╡ f7fb8b38-58a5-40bb-b06a-21a5c2bc7023
strata = DataFrame(
	stratum = ["Poor parenting either way", "Good parenting if treated", "Good parenting either way"],
	parenting_control = ["Poor", "Poor", "Good"], parenting_treat = ["Poor", "Good", "Good"],
	iq_control = [60, 65, 90], iq_treat = [70, 80, 100], proportion = [0.1, 0.7, 0.2])

# ╔═╡ b8f750df-db27-467c-b831-d816446c9006
md" ###### The effect is 10 points in the strata where parenting does not change, 15 where it improves; the average treatment effect is:"

# ╔═╡ d57a5b05-9ae9-473f-81eb-8cff1ffcca6b
sum(strata.proportion .* (strata.iq_treat .- strata.iq_control))

# ╔═╡ 063364c3-204b-4b40-81c9-bcd7e7206292
md" ###### Half of each stratum randomly assigned to treatment, and a regression of IQ on treatment and observed parenting (a weighted least squares fit over the six combinations of stratum and treatment). The coefficient of treatment is negative, though the treatment helps every child (−1.5 in the book):"

# ╔═╡ 6536e544-86dd-492a-9268-e710d11ae792
let
	z = repeat([0, 1], 3)
	good = [strata.parenting_control[1] == "Good", strata.parenting_treat[1] == "Good",
		strata.parenting_control[2] == "Good", strata.parenting_treat[2] == "Good",
		strata.parenting_control[3] == "Good", strata.parenting_treat[3] == "Good"]
	y = vec(permutedims([strata.iq_control strata.iq_treat]))
	w = repeat(strata.proportion; inner=2) ./ 2
	X = [ones(6) z good]
	β = (X' * (w .* X)) \ (X' * (w .* y))
	(intercept = β[1], treatment = β[2], good_parenting = β[3])
end

# ╔═╡ 8fc588f8-0352-4239-9fc9-542c4930a2de
md" ###### Within the observed poor-parenting group, the controls include parents who would have improved with the treatment, whose children score higher; within the good-parenting group, the controls are only the parents who are good either way. Both comparisons are of unlike groups. The principal strata (the rows of the table) are the groups within which effects are well defined, but they are not observed."

# ╔═╡ Cell order:
# ╠═c3c973ae-d9a3-4b3e-bfa4-8e5c46497b1a
# ╠═4d5541d7-49a6-4fac-83b3-2919c36456ea
# ╠═c1bd5ccf-6b1c-40a5-8513-f4be3ecb0943
# ╟─a31a399b-2f8e-409b-9a29-65bde18612bd
# ╟─051e951b-b68f-4c0d-b232-67cb0c899be2
# ╟─a5ccd32d-6fd8-4f4c-99d2-a435c4a9edc0
# ╟─fa0982f1-f3d0-4533-82a7-7394692b2abf
# ╠═27028ede-2e3c-4b6d-af7d-139d128914a7
# ╠═a24de41e-ea7f-42bc-95fc-a8daf184f8de
# ╠═157608c9-e7d1-43b4-8b0e-8aa3c88b5842
# ╠═28fc38cd-bc87-4eb6-b9e3-eb199133d7ae
# ╟─a79b7dbc-8ec8-4e37-9bef-64f7b9b889c5
# ╠═a8a47f5a-12ef-4110-bfd5-e0f228f584da
# ╠═6003ae69-048a-4a76-81aa-74347e4663b6
# ╟─3c4b26df-ea1c-4251-bfbc-6126368e5ed7
# ╠═ad08bd10-72da-4ab0-9942-c0daaa64807c
# ╠═55525984-21a9-48cb-ad50-1ce4fe7acf50
# ╟─8487a574-249b-4d80-88c6-702e5be89838
# ╠═8505f349-e65e-4d60-aba4-0a04a1509455
# ╟─dfbc2376-a1e8-4110-830b-40a87952936a
# ╠═c7e0a816-731d-4d0a-9932-88e5ee69383a
# ╟─43596d13-08f3-4549-8820-3ba3a223e7c4
# ╠═cc461513-79d1-4857-8f99-1165121956b6
# ╠═5ae1960d-2eed-412b-abe3-62487d407d86
# ╠═905d4606-0227-4cc2-9d07-441ce0113ca1
# ╠═e689310d-08ac-4642-bd0e-464738c2c272
# ╠═8eda75cc-13bf-4b39-93ef-0ea74648c030
# ╟─c3220bf6-c2ba-417f-86dc-6d83cf4f1c18
# ╟─5862edeb-3acf-4292-b480-c8652835005a
# ╠═f7fb8b38-58a5-40bb-b06a-21a5c2bc7023
# ╟─b8f750df-db27-467c-b831-d816446c9006
# ╠═d57a5b05-9ae9-473f-81eb-8cff1ffcca6b
# ╟─063364c3-204b-4b40-81c9-bcd7e7206292
# ╠═6536e544-86dd-492a-9268-e710d11ae792
# ╟─8fc588f8-0352-4239-9fc9-542c4930a2de
