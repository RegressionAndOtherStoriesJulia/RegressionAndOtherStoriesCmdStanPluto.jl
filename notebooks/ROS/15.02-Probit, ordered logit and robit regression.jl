### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 15974f32-353e-4fd7-ac9d-5216bfbb99a2
using Pkg

# ╔═╡ 939a93d9-6ab1-4978-bb15-bccc66b08871
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 744fa833-88eb-4dd6-a7f3-115f880d2b8a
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

# ╔═╡ 79e9260d-216c-4827-9e9a-b921784363ee
md"## See chapter 15 in Regression and Other Stories.

###### This notebook covers sections 15.4 to 15.6. Notebook 15.01 covers sections 15.1 to 15.3, notebook 15.03 sections 15.7 and 15.8."

# ╔═╡ d117c6f0-1fe8-4429-b09c-0c95404c168b
md" ###### Widen the notebook."

# ╔═╡ d3dcc3a9-4c31-47e9-9e42-5d48d755114c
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

# ╔═╡ 63987791-a35f-4c50-89f4-f0f9e6c15b30
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ f4e57731-549f-424c-b098-270df20c3aeb
md" ### 15.4 Probit regression: normally distributed latent data.

###### Pr(y = 1) = Φ(Xβ), with rstanarm's default priors as for logistic regression:"

# ╔═╡ d104f814-2b14-42e9-8195-3b63a5a2aed6
stan15_probit = "
data {
	int<lower=1> N;
	int<lower=0> K;
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
}
transformed data {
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
}
model {
	target += normal_lpdf(alpha + dot_product(mx, beta) | 0, 2.5);
	beta ~ normal(0, 2.5 ./ sx);
	y ~ bernoulli(Phi(alpha + X * beta));
}";

# ╔═╡ 08470703-1d50-4776-bc57-f63889d3d290
wells = CSV.read(ros_datadir("Arsenic", "wells.csv"), DataFrame);

# ╔═╡ e741617a-d1de-4925-89f0-6fa32943fd0d
fit_probit = let
	m = StanModel("m15_probit", stan15_probit)
	data = (N=nrow(wells), K=1, X=reshape(wells.dist100, :, 1), y=wells.switch)
	post = posterior_df(stan(m, Sample(); data, seed=1))
	rename!(post, "alpha" => "Intercept", "beta.1" => "dist100")
	(post = post, ms = model_summary(post, ["Intercept", "dist100"]))
end;

# ╔═╡ d474a41e-3ec4-401d-a028-b132868490d7
fit_probit.ms

# ╔═╡ 1a869d6c-cb31-4525-866c-3a67bc2624e7
md" ###### Multiplied by 1.6, the probit coefficients are close to the logistic ones of section 13.7 (0.61 and −0.62):"

# ╔═╡ bcf4bdee-729d-4e4f-a81c-9e8476ea19c9
1.6 .* (median(fit_probit.post.Intercept), median(fit_probit.post.dist100))

# ╔═╡ 54c50ed8-6b63-47c6-ade8-09554377a630
md" ###### Figure 15.4: the normal density with sd 1.6 (black) is close to the logistic density of figure 13.5 (grey, dashed)."

# ╔═╡ 72dc4778-d3e4-4ecf-aa51-0fca3451363f
let
	x = LinRange(-6, 6, 200)
	f = Figure(; size=(700, 400))
	ax = Axis(f[1, 1]; title="N(0, 1.6²) probability density function")
	lines!(ax, x, pdf.(Logistic(), x); color=:grey, linestyle=:dash)
	lines!(ax, x, pdf.(Normal(0, 1.6), x); color=:black)
	f
end

# ╔═╡ 6ad18cd1-d665-4451-ad13-e43ca170a9ec
md" ### 15.5 Ordered and unordered categorical regression.

###### Figure 15.5: the latent variable z = Xβ + ε of an ordered logistic model with K = 4 categories and cutpoints 0, 0.8 and 1.8, for three values of Xβ (the book does not give them; here −0.5, 1.2 and 3)."

# ╔═╡ eab52087-8f90-40f3-84fe-3434c5d8c9cf
let
	c = [0, 0.8, 1.8]
	z = LinRange(-6, 8, 300)
	f = Figure(; size=(1200, 350))
	for (j, xb) in enumerate([-0.5, 1.2, 3])
		ax = Axis(f[1, j]; xlabel="z", title="Xβ = $xb", yticksvisible=false, yticklabelsvisible=false)
		lines!(ax, z, pdf.(Logistic(xb), z); color=:black)
		vlines!(ax, c; color=:grey)
		for (k, pos) in enumerate([-1.5, 0.4, 1.3, 3.5])
			text!(ax, pos, 0.27; text="y=$k", align=(:center, :bottom), fontsize=11)
		end
		ylims!(ax, 0, 0.32)
	end
	f
end

# ╔═╡ cd04dd6d-5359-44b3-b6e3-289a74f0df55
md" ###### The storable votes experiment: each player chooses to spend 1, 2 or 3 of 4 votes on the first issue, knowing only its value (1 to 100) for that issue."

# ╔═╡ de012f07-3575-4db8-8fa9-f1eb58744bf3
storable = vcat([CSV.read(ros_datadir("Storable", f), DataFrame)
	for f in ("2playergames.csv", "3playergames.csv", "6playergames.csv")]...);

# ╔═╡ 78372bb1-e1e4-4a53-b729-a47bcd91d11f
(rows = nrow(storable), players = length(unique(storable.person)))

# ╔═╡ fbb167ee-7f31-408c-af6a-8be0b635b723
md" ###### The ordered logistic model in Stan, in parameterization (15.10): Pr(y > k) = logit⁻¹(βx − c_k). The priors approximate those of rstanarm's `stan_polr` with `prior=R2(0.3, \"mean\")`: R² ~ beta(1/2, η) with mean 0.3, giving the prior on β, and a Dirichlet(1) prior on the probabilities of the categories at the mean of x, giving the prior on the cutpoints."

# ╔═╡ aa0c90ce-7eae-446b-9670-1ebe038bce29
stan15_ordered = "
functions {
	// Dirichlet prior on the category probabilities at linear predictor phi, as a prior on the cutpoints
	real induced_dirichlet_lpdf(vector c, vector alpha, real phi) {
		int K = num_elements(c) + 1;
		vector[K - 1] s = inv_logit(phi - c);
		vector[K] p;
		matrix[K, K] J = rep_matrix(0, K, K);
		p[1] = 1 - s[1];
		for (k in 2:(K - 1)) p[k] = s[k - 1] - s[k];
		p[K] = s[K - 1];
		for (k in 1:K) J[k, 1] = 1;
		for (k in 2:K) {
			real rho = s[k - 1] * (1 - s[k - 1]);
			J[k, k] = -rho;
			J[k - 1, k] = rho;
		}
		return dirichlet_lpdf(p | alpha) + log_determinant(J);
	}
}
data {
	int<lower=1> N;
	int<lower=2> K;
	vector[N] x;
	array[N] int<lower=1, upper=K> y;
	real<lower=0, upper=1> r2_mean;
}
transformed data {
	real eta = 0.5 * (1 - r2_mean) / r2_mean;   // R2 ~ beta(1/2, eta) has mean r2_mean
}
parameters {
	real beta;
	ordered[K - 1] c;
}
model {
	real t = beta * sd(x);
	real r2 = square(t) / (1 + square(t));
	// the prior on beta implied by R2 ~ beta(1/2, eta), with beta * sd(x) = ±sqrt(R2 / (1 - R2))
	target += beta_lpdf(r2 | 0.5, eta) + log(abs(t)) - 2 * log1p(square(t));
	c ~ induced_dirichlet(rep_vector(1, K), mean(x) * beta);
	y ~ ordered_logistic(x * beta, c);
}";

# ╔═╡ c5ad1c52-872e-4843-b4d6-5e65c8bdbb6a
m15_ordered = StanModel("m15_ordered", stan15_ordered);

# ╔═╡ 32b2cd93-a834-4bcd-8d26-06234a22b328
function fit_ordered(d; seed=nothing)
	data = (N=nrow(d), K=3, x=Float64.(d.value), y=d.vote, r2_mean=0.3)
	post = posterior_df(stan(m15_ordered, Sample(delta=0.99); data, seed))
	rename!(post, "c.1" => "c1|2", "c.2" => "c2|3")
	# parameterization (15.8): cutpoints on the scale of x, and the scale of the logistic errors
	post.c1_5 = post[:, "c1|2"] ./ post.beta
	post.c2_5 = post[:, "c2|3"] ./ post.beta
	post.sigma = 1 ./ post.beta
	(post = post, ms = model_summary(post, ["beta", "c1|2", "c2|3", "c1_5", "c2_5", "sigma"]))
end

# ╔═╡ 8ed231d3-93ed-4f02-85df-04890c9edea9
md" ###### The data of player 401:"

# ╔═╡ 618a51d9-61fe-4799-8f88-cedfe5083a49
fit_401 = fit_ordered(storable[storable.person .== 401, :]; seed=1);

# ╔═╡ 5f0c4a95-e0c7-479c-8fa7-976c744aea01
fit_401.ms

# ╔═╡ fbd015f9-9fb2-4ccf-9c12-3cb11c9ecf14
md" ###### The book transforms the medians: c1.5 = c1|2/β, c2.5 = c2|3/β and σ = 1/β:"

# ╔═╡ 345ef9cb-244c-4d46-bba6-40c0274e94cc
let
	b, c1, c2 = median(fit_401.post.beta), median(fit_401.post[:, "c1|2"]), median(fit_401.post[:, "c2|3"])
	(c1_5 = c1 / b, c2_5 = c2 / b, sigma = 1 / b)
end

# ╔═╡ a1ee6e36-e368-4151-bca5-93f14f61b862
md" ###### The expected vote (15.11) for value x:"

# ╔═╡ 6720a028-d36f-4e65-a0a4-43615b3a9416
function expected_vote(x, c1_5, c2_5, sigma)
	p1_5 = invlogit((x - c1_5) / sigma)
	p2_5 = invlogit((x - c2_5) / sigma)
	1 * (1 - p1_5) + 2 * (p1_5 - p2_5) + 3 * p2_5
end

# ╔═╡ 3de4a20a-5ad4-411c-8a05-f7c0674eac1c
md" ###### Figure 15.6: six players, with the estimated cutpoints (vertical lines) and expected votes (curves)."

# ╔═╡ 9a94d75f-42e4-4d8c-a2bd-ed2062b918f2
let
	plotted = [101, 303, 409, 405, 504, 112]
	story = ["Perfectly monotonic", "One fuzzy and one sharp cutpoint", "Monotonic with one outlier",
		"Only 1's and 3's", "Almost only 3's", "Erratic"]
	f = Figure(; size=(1200, 700))
	for (i, p) in enumerate(plotted)
		d = storable[storable.person .== p, :]
		post = fit_ordered(d; seed=i).post
		c1, c2, s = median(post.c1_5), median(post.c2_5), median(post.sigma)
		ax = Axis(f[(i - 1) ÷ 3 + 1, (i - 1) % 3 + 1]; xlabel="Value", ylabel="Vote", title=story[i], yticks=1:3)
		scatter!(ax, d.value, d.vote; color=:black, markersize=6)
		lines!(ax, [c1, c1], [1, 2]; color=:grey)
		lines!(ax, [c2, c2], [2, 3]; color=:grey)
		x = LinRange(0, 100, 200)
		lines!(ax, x, expected_vote.(x, c1, c2, s); color=:black)
		xlims!(ax, 0, 100)
	end
	f
end

# ╔═╡ 7a2abf02-6e61-4c43-9fd2-8d8753937bb3
md" ###### For unordered categories, such as the four options of households with unsafe wells (do nothing, switch to a private well, to a community well, or dig a new well), the book suggests separate logistic regressions for each step of the decision.

### 15.6 Robust regression using the t model.

###### The book's Stan models for logistic regression and for robit regression, with t₄ latent errors scaled to sd 1, both with flat priors:"

# ╔═╡ e54315c3-77b9-4ba1-869f-04b80baf9d3c
stan15_logit = "
data {
	int N;
	vector[N] x;
	array[N] int y;
}
parameters {
	real a;
	real b;
}
model {
	y ~ bernoulli_logit(a + b * x);
}";

# ╔═╡ 54120a4e-c5a0-4d41-9e4e-9fb31aef6edc
stan15_robit = "
data {
	int N;
	vector[N] x;
	array[N] int y;
	real df;
}
parameters {
	real a;
	real b;
}
model {
	vector[N] p;
	for (n in 1:N) p[n] = student_t_cdf(a + b * x[n] | df, 0, sqrt((df - 2) / df));
	y ~ bernoulli(p);
}";

# ╔═╡ 4ce86e26-ebb4-44a6-ba8b-e7f0a96640e0
m15_logit, m15_robit = StanModel("m15_logit", stan15_logit), StanModel("m15_robit", stan15_robit);

# ╔═╡ fa60f992-fd99-400f-a9ed-ae095a757731
md" ###### 50 points from Pr(y = 1) = logit⁻¹(0.8x) with x uniform on (−9, 9), and a contaminated copy in which the point with the fourth lowest x is set to 1:"

# ╔═╡ 80256490-50d1-4ed6-89d0-339e0c2fe943
robit_data = let
	rng = StableRNG(26)
	N = 50
	x = rand(rng, Uniform(-9, 9), N)
	y = [rand(rng) < invlogit(0.8xᵢ) ? 1 : 0 for xᵢ in x]
	y_contaminated = copy(y)
	y_contaminated[sortperm(x)[4]] = 1
	(x = x, y = y, y_contaminated = y_contaminated)
end;

# ╔═╡ cec273ce-891b-458d-933e-ce58c20a0c3e
robit_fits = map((contaminated = robit_data.y_contaminated, clean = robit_data.y)) do y
	data = (N=length(y), x=robit_data.x, y=y, df=4)
	l = posterior_df(stan(m15_logit, Sample(); data, seed=1))
	r = posterior_df(stan(m15_robit, Sample(); data, seed=1))
	(logit = (a = median(l.a), b = median(l.b)), robit = (a = median(r.a), b = median(r.b)))
end

# ╔═╡ 231fcfc6-c19c-4f89-bf8c-9245214d580c
md" ###### Figure 15.7: fitted logistic (dashed) and robit (solid) curves for (a) the contaminated and (b) the clean data. The robit curve is steeper, most of all for the contaminated data, as it gives less weight to the aberrant point."

# ╔═╡ caa6ecaf-649c-4028-a6fe-d6c522d42655
let
	tcdf(z) = cdf(TDist(4), z / sqrt(2 / 4))
	f = Figure(; size=default_figure_resolution)
	for (j, (y, fit, title)) in enumerate(((robit_data.y_contaminated, robit_fits.contaminated, "Contaminated data"),
			(robit_data.y, robit_fits.clean, "Data from a logistic regression")))
		ax = Axis(f[1, j]; xlabel="x", ylabel="y", title=title, yticks=[0, 1])
		scatter!(ax, robit_data.x, y; color=:black, markersize=7)
		x = LinRange(-9, 9, 200)
		lines!(ax, x, invlogit.(fit.logit.a .+ fit.logit.b .* x); color=:black, linestyle=:dash, label="fitted logistic regression")
		lines!(ax, x, tcdf.(fit.robit.a .+ fit.robit.b .* x); color=:black, label="fitted robit regression")
		axislegend(ax; position=:rb)
	end
	f
end

# ╔═╡ Cell order:
# ╠═15974f32-353e-4fd7-ac9d-5216bfbb99a2
# ╠═939a93d9-6ab1-4978-bb15-bccc66b08871
# ╠═744fa833-88eb-4dd6-a7f3-115f880d2b8a
# ╟─79e9260d-216c-4827-9e9a-b921784363ee
# ╟─d117c6f0-1fe8-4429-b09c-0c95404c168b
# ╟─d3dcc3a9-4c31-47e9-9e42-5d48d755114c
# ╠═63987791-a35f-4c50-89f4-f0f9e6c15b30
# ╟─f4e57731-549f-424c-b098-270df20c3aeb
# ╠═d104f814-2b14-42e9-8195-3b63a5a2aed6
# ╠═08470703-1d50-4776-bc57-f63889d3d290
# ╠═e741617a-d1de-4925-89f0-6fa32943fd0d
# ╠═d474a41e-3ec4-401d-a028-b132868490d7
# ╟─1a869d6c-cb31-4525-866c-3a67bc2624e7
# ╠═bcf4bdee-729d-4e4f-a81c-9e8476ea19c9
# ╟─54c50ed8-6b63-47c6-ade8-09554377a630
# ╠═72dc4778-d3e4-4ecf-aa51-0fca3451363f
# ╟─6ad18cd1-d665-4451-ad13-e43ca170a9ec
# ╠═eab52087-8f90-40f3-84fe-3434c5d8c9cf
# ╟─cd04dd6d-5359-44b3-b6e3-289a74f0df55
# ╠═de012f07-3575-4db8-8fa9-f1eb58744bf3
# ╠═78372bb1-e1e4-4a53-b729-a47bcd91d11f
# ╟─fbb167ee-7f31-408c-af6a-8be0b635b723
# ╠═aa0c90ce-7eae-446b-9670-1ebe038bce29
# ╠═c5ad1c52-872e-4843-b4d6-5e65c8bdbb6a
# ╠═32b2cd93-a834-4bcd-8d26-06234a22b328
# ╟─8ed231d3-93ed-4f02-85df-04890c9edea9
# ╠═618a51d9-61fe-4799-8f88-cedfe5083a49
# ╠═5f0c4a95-e0c7-479c-8fa7-976c744aea01
# ╟─fbd015f9-9fb2-4ccf-9c12-3cb11c9ecf14
# ╠═345ef9cb-244c-4d46-bba6-40c0274e94cc
# ╟─a1ee6e36-e368-4151-bca5-93f14f61b862
# ╠═6720a028-d36f-4e65-a0a4-43615b3a9416
# ╟─3de4a20a-5ad4-411c-8a05-f7c0674eac1c
# ╠═9a94d75f-42e4-4d8c-a2bd-ed2062b918f2
# ╟─7a2abf02-6e61-4c43-9fd2-8d8753937bb3
# ╠═e54315c3-77b9-4ba1-869f-04b80baf9d3c
# ╠═54120a4e-c5a0-4d41-9e4e-9fb31aef6edc
# ╠═4ce86e26-ebb4-44a6-ba8b-e7f0a96640e0
# ╟─fa60f992-fd99-400f-a9ed-ae095a757731
# ╠═80256490-50d1-4ed6-89d0-339e0c2fe943
# ╠═cec273ce-891b-458d-933e-ce58c20a0c3e
# ╟─231fcfc6-c19c-4f89-bf8c-9245214d580c
# ╠═caa6ecaf-649c-4028-a6fe-d6c522d42655
