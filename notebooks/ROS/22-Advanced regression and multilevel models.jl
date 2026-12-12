### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ bb45a331-1e6e-4e48-ab57-3ba3edb97708
using Pkg

# ╔═╡ a6dd8428-7d58-4ec0-9a07-e4f7528fcac1
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 40c0c94a-9bc0-42e2-a4ce-6b331d0e2ec3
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

# ╔═╡ ae67c0d2-5a62-4f9a-8165-9c99bdcda71c
md"## See chapter 22 in Regression and Other Stories.

###### The last chapter surveys extensions of the models in the book. Sections 22.1 to 22.5 (a common framework for the models so far, incomplete data, correlated errors and multivariate models, regularization for many predictors, multilevel models) are text only. This notebook works through the examples of sections 22.6 to 22.8."

# ╔═╡ 2ea577ee-8dc9-4a39-83f2-3c311ea7ee63
md" ###### Widen the notebook."

# ╔═╡ d5154ef3-b445-43af-93e9-a96e46cc6faa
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

# ╔═╡ 69836890-d5e5-4b17-b30a-cb9fa3772c3f
md" ### 22.6 Nonlinear models, a demonstration using Stan.

###### Putts by professional golfers: at each distance x (feet), n attempts and y successes."

# ╔═╡ 9e312a91-5985-4780-8205-c1d05287a1b2
golf = CSV.read(ros_datadir("Golf", "golf.txt"), DataFrame; header=3, delim=' ', ignorerepeated=true);

# ╔═╡ ac876c08-a996-4c89-b81f-a690977944be
golf

# ╔═╡ a51db9fc-744a-4804-84cd-fd63567befa2
md" ###### Figure 22.1: the success rates, with binomial standard errors √(p̂(1 − p̂)/n)."

# ╔═╡ 7a34d3c5-5567-498a-b676-cd4b1e9b590b
function golf_plot(; title="Data on putts in pro golf")
	f = Figure(; size=(650, 450))
	ax = Axis(f[1, 1]; title, xlabel="Distance from hole (feet)", ylabel="Probability of success")
	p = golf.y ./ golf.n
	se = sqrt.(p .* (1 .- p) ./ golf.n)
	errorbars!(ax, golf.x, p, se; color=:black)
	scatter!(ax, golf.x, p; color=:black, markersize=6)
	text!(ax, golf.x, p .+ se; text=["$(y)/$(n)" for (y, n) in zip(golf.y, golf.n)], fontsize=9, align=(:center, :bottom))
	limits!(ax, 0, 21, 0, 1.05)
	(f, ax)
end

# ╔═╡ 992674be-a557-42a3-90c0-5421c6050d3d
golf_plot()[1]

# ╔═╡ ce2a6d01-113c-4b6b-94e8-e01fd5b65e94
md" ###### Logistic regression, written directly in Stan with flat priors (book: a = 2.23 ± 0.06, b = −0.26 ± 0.01):"

# ╔═╡ 61c325dd-8aec-4d1f-8bd6-7a45bf9703c7
stan22_golf_logistic = "
data {
	int J;
	array[J] int n;
	vector[J] x;
	array[J] int y;
}
parameters {
	real a;
	real b;
}
model {
	y ~ binomial_logit(n, a + b * x);
}";

# ╔═╡ a40e5bdf-e000-4d59-b986-382003107b42
golf_data = (J = nrow(golf), n = golf.n, x = Float64.(golf.x), y = golf.y);

# ╔═╡ beb49f9f-2bab-4d8d-832f-7393e4f790e8
fit_logistic = let
	m = StanModel("golf_logistic", stan22_golf_logistic)
	stan(m, Sample(); data=golf_data, seed=1)
end;

# ╔═╡ 30f19d43-8fb9-4a58-82eb-c2aab80cd4f0
post_logistic = posterior_df(fit_logistic);

# ╔═╡ 39a7c2d0-d1e6-4d3b-81a1-bf2970168395
model_summary(post_logistic, ["a", "b"])

# ╔═╡ d50332f0-287c-4191-8383-eec5eb73fb3b
md" ###### Figure 22.2: the fitted logistic curve."

# ╔═╡ ab1c01c4-6a1c-46c7-af95-74fbfc9ffcd8
let
	f, ax = golf_plot(; title="Fitted logistic regression")
	a, b = median(post_logistic.a), median(post_logistic.b)
	x = range(0, 21; length=100)
	lines!(ax, x, 1 ./ (1 .+ exp.(-(a .+ b .* x))); color=:black)
	text!(ax, 10, 0.8; text="Logistic regression,\na = $(round(a; digits=2)), b = $(round(b; digits=2))")
	f
end

# ╔═╡ 4ab02880-ebce-4975-aead-b1dfe6817968
md" ###### A model from first principles (figure 22.3): the ball (radius r) drops if the angle of the shot is within sin⁻¹((R − r)/x) of the straight line to the hole (radius R), and the golfer's angle error is normal with standard deviation σ. So Pr(success) = 2Φ(sin⁻¹((R − r)/x)/σ) − 1."

# ╔═╡ c1882b64-cd85-4d2a-bb17-0382f9490e85
stan22_golf_trig = "
data {
	int J;
	array[J] int n;
	vector[J] x;
	array[J] int y;
	real r;
	real R;
}
parameters {
	real<lower=0> sigma;
}
model {
	vector[J] p = 2 * Phi(asin((R - r) ./ x) / sigma) - 1;
	y ~ binomial(n, p);
}
generated quantities {
	real sigma_degrees = sigma * 180 / pi();
}";

# ╔═╡ 11adfb99-aa61-4280-8d35-8fe1d1842e7a
fit_trig = let
	m = StanModel("golf_trig", stan22_golf_trig)
	# a golf ball and hole have diameters of 1.68 and 4.25 inches; distances are in feet
	stan(m, Sample(); data=merge(golf_data, (r = (1.68 / 2) / 12, R = (4.25 / 2) / 12)), seed=2)
end;

# ╔═╡ 52758da3-c71c-4e03-a69f-981803e0c377
post_trig = posterior_df(fit_trig);

# ╔═╡ f530b29d-0924-4536-a699-b0cebd26c60c
md" ###### Book: σ = 0.0267 ± 0.0004, that is 1.5 degrees:"

# ╔═╡ 97703b6e-8e17-4311-b870-40c190d6abef
model_summary(post_trig, ["sigma", "sigma_degrees"])

# ╔═╡ 9d0e8cc2-03fd-48f3-ac6a-b28c975829e1
(sigma_mean = round(mean(post_trig.sigma); digits=4), sigma_sd = round(std(post_trig.sigma); digits=4))

# ╔═╡ 5c5c14f8-7d53-40ee-85fa-463ceec92181
md" ###### Figure 22.4: the one-parameter geometry-based model fits better than the two-parameter logistic regression."

# ╔═╡ e645e8fe-6052-4891-b0ce-8859a5586ad5
let
	f, ax = golf_plot(; title="Two models fit to the golf putting data")
	x = range(0.01, 21; length=200)
	a, b = median(post_logistic.a), median(post_logistic.b)
	σ = median(post_trig.sigma)
	r, R = (1.68 / 2) / 12, (4.25 / 2) / 12
	lines!(ax, x, 1 ./ (1 .+ exp.(-(a .+ b .* x))); color=:grey50, label="Logistic regression")
	lines!(ax, x, 2 .* cdf.(Normal(), asin.(min.((R - r) ./ x, 1)) ./ σ) .- 1; color=:black, label="Geometry-based model")
	axislegend(ax; position=:rt)
	f
end

# ╔═╡ c6afea83-8791-446f-9407-6eacd32bbd9e
md" ### 22.7 Nonparametric regression and machine learning.

###### Support for same-sex marriage and knowing someone gay, by age, from the 2004 National Annenberg Election Survey: counts of Yes and No answers at each age."

# ╔═╡ c44faf66-1b10-4098-b28f-4564cc91f25e
gay = let
	support = CSV.read(ros_datadir("Gay", "gay_by_age.csv"), DataFrame)
	know = CSV.read(ros_datadir("Gay", "gay_know_by_age.csv"), DataFrame)
	[(question = "Support for same-sex marriage", age = support.age, y = support.yes, n = support.yes .+ support.no),
	 (question = "Do you know any gay people?", age = know.age, y = know.yes, n = know.yes .+ know.no)]
end;

# ╔═╡ 602f27c7-fe5d-48c0-b273-edad02a00267
md" ###### Figure 22.5: the proportions by age, circle areas proportional to the number of respondents."

# ╔═╡ 000180b5-f244-49eb-9e47-e542b49286cd
function gay_plot!(ax, g; fits=nothing, draws=nothing)
	scatter!(ax, g.age, g.y ./ g.n; markersize=sqrt.(g.n) ./ 1.2, color = isnothing(fits) ? :grey60 : :grey85, strokecolor=:grey40, strokewidth=0.5)
	if !isnothing(draws)
		for s in axes(draws, 1)
			lines!(ax, g.age, draws[s, :]; color=:grey50, linewidth=0.5)
		end
	end
	isnothing(fits) || lines!(ax, g.age, fits; color=:black, linewidth=2)
	ax.ytickformat = v -> ["$(round(Int, 100x))%" for x in v]
	ylims!(ax, 0, 0.65)
end

# ╔═╡ 1d3fedf9-cc07-4a43-bb30-3dd58db67b4d
let
	f = Figure(; size=(1000, 380))
	for j in 1:2
		ax = Axis(f[1, j]; title=gay[j].question, xlabel="Age")
		gay_plot!(ax, gay[j])
	end
	f
end

# ╔═╡ 7d74d1e6-3eb4-456c-8a8b-d0dcf45a5980
md" ###### Loess: at each age a weighted quadratic regression on the nearest 75% of respondents, with tricube weights, as R's `loess` defaults (degree 2, span 0.75). Applied to the counts by age, each age weighted by its number of respondents, this is the same fit as loess on the individual answers."

# ╔═╡ 6576468c-afad-4c48-8c40-b9c19d4f273c
function loess(x, y, w; span=0.75, at=x)
	N = sum(w)
	map(at) do x0
		d = abs.(x .- x0)
		order = sortperm(d)
		k = findfirst(>=(span * N), cumsum(w[order]))
		h = d[order[k]]
		u = d ./ (h * 1.0001)
		tw = w .* ifelse.(u .< 1, (1 .- u .^ 3) .^ 3, 0.0)
		X = [ones(length(x)) (x .- x0) (x .- x0) .^ 2]
		β = (X' * (tw .* X)) \ (X' * (tw .* y))
		β[1]
	end
end

# ╔═╡ 278b4498-96d9-48f0-9516-232dc8b8de52
gay_loess = [loess(Float64.(g.age), g.y ./ g.n, Float64.(g.n)) for g in gay];

# ╔═╡ 3da56872-1115-477c-8272-aeb269849287
md" ###### Splines: a binomial regression on a cubic B-spline basis in age, with a prior penalizing second differences of the spline coefficients, whose scale τ is estimated (a penalized spline). The book used `stan_gamm4` on the proportions; the binomial model accounts for the different numbers of respondents at each age."

# ╔═╡ 10c9152a-a41e-42e4-9e9b-a6ef1267005b
function bspline_basis(x, knots; degree=3)
	t = [fill(knots[1], degree); knots; fill(knots[end], degree)]
	B = [Float64(t[i] <= xx < t[i+1] || (xx == knots[end] && t[i] < t[i+1] == knots[end])) for xx in x, i in 1:length(t)-1]
	for d in 1:degree
		B = [begin
			l = t[i+d] > t[i] ? (xx - t[i]) / (t[i+d] - t[i]) * B[r, i] : 0.0
			rr = t[i+d+1] > t[i+1] ? (t[i+d+1] - xx) / (t[i+d+1] - t[i+1]) * B[r, i+1] : 0.0
			l + rr
		end for (r, xx) in enumerate(x), i in 1:size(B, 2)-1]
	end
	B
end

# ╔═╡ 522542c2-9e2a-4718-affe-a85aa95636d8
stan22_pspline = "
data {
	int<lower=1> N;
	int<lower=3> K;
	matrix[N, K] B;
	array[N] int y;
	array[N] int n;
}
parameters {
	real alpha;
	vector[K] beta_raw;
	real<lower=0> tau;
}
transformed parameters {
	// second-order random walk on the spline coefficients, centered so alpha is the intercept
	vector[K] beta;
	beta[1] = 0;
	beta[2] = beta_raw[2];
	for (k in 3:K) beta[k] = 2 * beta[k-1] - beta[k-2] + tau * beta_raw[k];
	beta = beta - mean(beta);
}
model {
	alpha ~ normal(0, 2.5);
	beta_raw ~ std_normal();
	tau ~ normal(0, 1);
	y ~ binomial_logit(n, alpha + B * beta);
}
generated quantities {
	vector[N] p = inv_logit(alpha + B * beta);
}";

# ╔═╡ 6994917f-c395-40d6-862c-6545644ddc21
m22_pspline = StanModel("m22_pspline", stan22_pspline);

# ╔═╡ 7b6cf440-d513-4a6f-8826-5570740e7dac
gay_spline = map(enumerate(gay)) do (j, g)
	B = bspline_basis(Float64.(g.age), range(18, 91; length=12))
	r = stan(m22_pspline, Sample(; delta=0.95); data=(N = length(g.age), K = size(B, 2), B = B, y = g.y, n = g.n), seed=10 + j)
	post = posterior_df(r)
	Matrix(post[:, ["p.$i" for i in eachindex(g.age)]])
end;

# ╔═╡ 5ba91377-dc63-4556-ba95-57399d7250a1
md" ###### Figure 22.6: loess (top) and spline (bottom) fits; for the splines, 20 posterior draws are shown in grey. The fits differ most at the ends of the age range."

# ╔═╡ 2d78349b-af94-4d5d-80e0-02b7e5f85f96
let
	f = Figure(; size=(1000, 750))
	for j in 1:2
		ax = Axis(f[1, j]; title=gay[j].question, ylabel = j == 1 ? "Loess" : "")
		gay_plot!(ax, gay[j]; fits=gay_loess[j])
		P = gay_spline[j]
		ax = Axis(f[2, j]; xlabel="Age", ylabel = j == 1 ? "Spline" : "")
		gay_plot!(ax, gay[j]; fits=vec(mean(P; dims=1)), draws=P[rand(StableRNG(22 + j), axes(P, 1), 20), :])
	end
	f
end

# ╔═╡ fc1018f8-f9aa-4c3d-97bd-e9785e8633bb
md" ###### Gaussian processes, tree models such as BART and machine learning meta-algorithms (ensembles, deep learning) are described in the text.

### 22.8 Computational efficiency.

###### Convergence diagnostics for the regression of vote share on economic growth (chapter 7): R̂ near 1 and a large effective sample size (ESS) indicate that the four chains have mixed well."

# ╔═╡ d5fce762-146a-4a3d-a516-5ebd86d4d88f
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ 69008005-a9da-469a-b26a-83a0b332dd16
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

# ╔═╡ 5bf0fb20-62ca-4b47-b8c7-0db4d18ed56d
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ 40b43c44-004c-406d-ae8c-e598d3228b70
hibbs_fit = let
	hibbs = CSV.read(ros_datadir("ElectionsEconomy", "hibbs.csv"), DataFrame)
	X = reshape(Float64.(hibbs.growth), :, 1)
	stan(m17_lm, Sample(); data=(N = nrow(hibbs), K = 1, X = X, y = Float64.(hibbs.vote)), seed=3)
end;

# ╔═╡ 11a59df6-b69a-4a9c-806e-4e167900592d
let
	s = DataFrame(stan_summary(hibbs_fit))
	keep = in.(s.name, Ref(["alpha", "beta.1", "beta[1]", "sigma"]))
	DataFrame(parameter = s.name[keep], mean = round.(s.Mean[keep]; digits=2), mcse = round.(s.MCSE[keep]; digits=3),
		R_hat = round.(s.R_hat[keep]; digits=3), ESS_bulk = round.(Int, s.ESS_bulk[keep]), ESS_tail = round.(Int, s.ESS_tail[keep]))
end

# ╔═╡ d6a0b440-bac8-4b2d-b136-edc5a900a936
md" ###### Mode-based approximation: find the posterior mode by optimization and draw from a normal approximation at the mode (CmdStan's `laplace` method, rstanarm's `algorithm=\"optimizing\"`). A fake-data logistic regression with 10,000 observations and 100 predictors, fit by maximum likelihood (GLM), by the normal approximation, and by full sampling:"

# ╔═╡ 2861fcd0-e211-405f-99e9-215754bc8c7f
fake = let
	rng = StableRNG(228)
	n, k = 10_000, 100
	x = randn(rng, n)
	xn = randn(rng, n, k - 1)
	y = Int.(2 .+ 3 .* x .+ randn(rng, n) .> 0)
	(X = [x xn], y = y)
end;

# ╔═╡ e57ebf1b-dde7-4e52-a0f4-15bfcb3e112c
stan22_logit = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
}
parameters {
	real alpha;
	vector[K] beta;
}
model {
	alpha ~ normal(0, 2.5);
	beta ~ normal(0, 2.5);
	y ~ bernoulli_logit_glm(X, alpha, beta);
}";

# ╔═╡ 05612737-e42c-4b6e-9805-6341aadb007c
m22_logit = StanModel("m22_logit", stan22_logit);

# ╔═╡ 211ff5dd-f1c9-4132-b614-6ed6845ad2f1
scalability = let
	data = (N = size(fake.X, 1), K = size(fake.X, 2), X = fake.X, y = fake.y)
	t_glm = @elapsed fit_glm = glm([ones(data.N) fake.X], fake.y, Binomial(), LogitLink())
	t_lap = @elapsed begin
		opt = stan(m22_logit, Optimize(; jacobian=true); data, seed=4)
		lap = posterior_df(stan(m22_logit, CmdStan.Laplace(; mode=opt); data, seed=5))
	end
	t_hmc = @elapsed hmc = posterior_df(stan(m22_logit, Sample(); data, seed=6))
	DataFrame(method = ["maximum likelihood (glm)", "normal approximation at the mode", "full sampling"],
		seconds = round.([t_glm, t_lap, t_hmc]; digits=1),
		intercept = round.([coef(fit_glm)[1], median(lap.alpha), median(hmc.alpha)]; digits=2),
		x = round.([coef(fit_glm)[2], median(lap[:, "beta.1"]), median(hmc[:, "beta.1"])]; digits=2),
		se_x = round.([stderror(fit_glm)[2], std(lap[:, "beta.1"]), std(hmc[:, "beta.1"])]; digits=2))
end

# ╔═╡ e45a5dc3-125d-41bf-8b3d-b8b972317f06
md" ###### The mode-based fits agree closely with maximum likelihood and are fast; full sampling takes longer, and its posterior medians lie a little above the mode (by about one standard error for `x`), as the posterior of a logistic regression with 101 coefficients is not quite symmetric. The times include CmdStan's start-up but not compilation. The normal approximation can be poor for small data sets or more elaborate priors, so full sampling remains the default where it is fast enough."

# ╔═╡ Cell order:
# ╠═bb45a331-1e6e-4e48-ab57-3ba3edb97708
# ╠═a6dd8428-7d58-4ec0-9a07-e4f7528fcac1
# ╠═40c0c94a-9bc0-42e2-a4ce-6b331d0e2ec3
# ╟─ae67c0d2-5a62-4f9a-8165-9c99bdcda71c
# ╟─2ea577ee-8dc9-4a39-83f2-3c311ea7ee63
# ╟─d5154ef3-b445-43af-93e9-a96e46cc6faa
# ╟─69836890-d5e5-4b17-b30a-cb9fa3772c3f
# ╠═9e312a91-5985-4780-8205-c1d05287a1b2
# ╠═ac876c08-a996-4c89-b81f-a690977944be
# ╟─a51db9fc-744a-4804-84cd-fd63567befa2
# ╠═7a34d3c5-5567-498a-b676-cd4b1e9b590b
# ╠═992674be-a557-42a3-90c0-5421c6050d3d
# ╟─ce2a6d01-113c-4b6b-94e8-e01fd5b65e94
# ╠═61c325dd-8aec-4d1f-8bd6-7a45bf9703c7
# ╠═a40e5bdf-e000-4d59-b986-382003107b42
# ╠═beb49f9f-2bab-4d8d-832f-7393e4f790e8
# ╠═30f19d43-8fb9-4a58-82eb-c2aab80cd4f0
# ╠═39a7c2d0-d1e6-4d3b-81a1-bf2970168395
# ╟─d50332f0-287c-4191-8383-eec5eb73fb3b
# ╠═ab1c01c4-6a1c-46c7-af95-74fbfc9ffcd8
# ╟─4ab02880-ebce-4975-aead-b1dfe6817968
# ╠═c1882b64-cd85-4d2a-bb17-0382f9490e85
# ╠═11adfb99-aa61-4280-8d35-8fe1d1842e7a
# ╠═52758da3-c71c-4e03-a69f-981803e0c377
# ╟─f530b29d-0924-4536-a699-b0cebd26c60c
# ╠═97703b6e-8e17-4311-b870-40c190d6abef
# ╠═9d0e8cc2-03fd-48f3-ac6a-b28c975829e1
# ╟─5c5c14f8-7d53-40ee-85fa-463ceec92181
# ╠═e645e8fe-6052-4891-b0ce-8859a5586ad5
# ╟─c6afea83-8791-446f-9407-6eacd32bbd9e
# ╠═c44faf66-1b10-4098-b28f-4564cc91f25e
# ╟─602f27c7-fe5d-48c0-b273-edad02a00267
# ╠═000180b5-f244-49eb-9e47-e542b49286cd
# ╠═1d3fedf9-cc07-4a43-bb30-3dd58db67b4d
# ╟─7d74d1e6-3eb4-456c-8a8b-d0dcf45a5980
# ╠═6576468c-afad-4c48-8c40-b9c19d4f273c
# ╠═278b4498-96d9-48f0-9516-232dc8b8de52
# ╟─3da56872-1115-477c-8272-aeb269849287
# ╠═10c9152a-a41e-42e4-9e9b-a6ef1267005b
# ╠═522542c2-9e2a-4718-affe-a85aa95636d8
# ╠═6994917f-c395-40d6-862c-6545644ddc21
# ╠═7b6cf440-d513-4a6f-8826-5570740e7dac
# ╟─5ba91377-dc63-4556-ba95-57399d7250a1
# ╠═2d78349b-af94-4d5d-80e0-02b7e5f85f96
# ╟─fc1018f8-f9aa-4c3d-97bd-e9785e8633bb
# ╟─d5fce762-146a-4a3d-a516-5ebd86d4d88f
# ╠═69008005-a9da-469a-b26a-83a0b332dd16
# ╠═5bf0fb20-62ca-4b47-b8c7-0db4d18ed56d
# ╠═40b43c44-004c-406d-ae8c-e598d3228b70
# ╠═11a59df6-b69a-4a9c-806e-4e167900592d
# ╟─d6a0b440-bac8-4b2d-b136-edc5a900a936
# ╠═2861fcd0-e211-405f-99e9-215754bc8c7f
# ╠═e57ebf1b-dde7-4e52-a0f4-15bfcb3e112c
# ╠═05612737-e42c-4b6e-9805-6341aadb007c
# ╠═211ff5dd-f1c9-4132-b614-6ed6845ad2f1
# ╟─e45a5dc3-125d-41bf-8b3d-b8b972317f06
