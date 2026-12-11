### A Pluto.jl notebook ###
# v0.19.36

using Markdown
using InteractiveUtils

# ╔═╡ a7e8b8f4-e5c6-4203-8b10-db83c49f14fd
using Pkg

# ╔═╡ 117bce29-5156-434a-9cfd-400e27703682
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 670da67b-fa90-41b9-99c1-e1aa403cb49e
begin
	# Specific to this notebook
    using GLM
	using Optim

	# Graphics related
    using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 53cabf93-4721-4a94-8cf2-0027d6956c3d
md"#### See chapter 8 in Regression and Other Stories."

# ╔═╡ 80654ee5-415a-4d0f-a3e9-7aba64dbdaed
md" ##### Widen the notebook."

# ╔═╡ 8dec7b41-6a63-40c4-8e85-2e57b10f418c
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

# ╔═╡ 9553193f-f338-470c-892c-2745ccac23a9
md"##### A typical set of Julia packages to include in notebooks."

# ╔═╡ 5c1dee90-d13a-4069-83b2-b6939ae98862
md"### 8.1 Least squares, maximum likelihood, and Bayesian inference."

# ╔═╡ 261db479-f8cf-42b3-86d8-547facbe32e9
md" ### 8.2 Influence of individual points in a fitted regression."

# ╔═╡ 6ef207a8-ed88-41a9-b5fe-e3b2f9437362
md" ### 8.3 Least squares slope as a weighted average of slopes of pairs."

# ╔═╡ b300c3e8-db6b-4369-bace-ba8ef1e5cb35
md" ### 8.4 Comparing two fitting functions: `glm` and `stan`."

# ╔═╡ e01b2475-ef68-48a8-9e80-7b17a5e2848d
stan8_2 = "
data {
	int<lower=1> N;    	// total number of observations
	vector[N] x;    	// Independent variable: growth
	vector[N] y;      	// Dependent variable: votes 
}
parameters {
	real b;              // Coefficient independent variable
	real a;              // Intercept
	real<lower=0> sigma; // dispersion parameter
}
model {
	vector[N] mu;

	// priors including constants
	a ~ normal(0, 50);
	b ~ normal(0, 50);
  	sigma ~ uniform(0, 50);

	mu = a + b * x;

	// likelihood including constants
	y ~ normal(mu, sigma);
}";

# ╔═╡ 2c931278-db26-4ed6-9ddf-06b901fccf26
let
	x = LinRange(1, 10, 10)
	y = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
	global fake = DataFrame(x = x, y = y)
	data = (N = nrow(fake), x = fake.x, y = fake.y)
	global m8_2s = StanModel("m8_2s", stan8_2)
	global fit8_2s = stan(m8_2s, Sample(); data)
	fit_summary(fit8_2s)
end

# ╔═╡ ebea0c5b-fa4d-4bad-8966-ef25b084ebf5
begin
	post8_2s = posterior_df(fit8_2s)
	ms8_2s = model_summary(post8_2s, [:a, :b, :sigma])
end

# ╔═╡ 2eddfc5f-75dd-44c8-8032-925288fe6fb9
quantile(post8_2s.b, [0.025, 0.975])

# ╔═╡ 77f16b11-a425-4214-b59a-f7e2aa21af78
quantile(post8_2s.b, [0.05, 0.95])

# ╔═╡ 3ad4cc33-75f0-4068-a848-59f6cd1e928c
fake_lm = lm(@formula(y ~ x), fake)

# ╔═╡ 19540997-ed1b-4445-8c61-06dc2452b4f8
hibbs = CSV.read(ros_datadir("ElectionsEconomy", "hibbs.csv"), DataFrame)

# ╔═╡ cdaeb7b2-a99e-46f2-9823-ba657134bd2e
md" ###### Least squares, using the matrix formula (8.2), with σ̂ from (8.5):"

# ╔═╡ 17a2f7fb-3100-4783-84f5-b6041e610c58
ls_hibbs = let
	X = [ones(nrow(hibbs)) hibbs.growth]
	â, b̂ = (X' * X) \ (X' * hibbs.vote)
	n = nrow(hibbs)
	r = hibbs.vote .- (â .+ b̂ .* hibbs.growth)
	σ̂ = sqrt(sum(r .^ 2) / (n - 2))
	(a = â, b = b̂, sigma = σ̂)
end

# ╔═╡ 0cd5a9ac-d42c-44ed-8b12-ffe9c627e94c
md" ###### The same estimates from (8.3) and (8.4):"

# ╔═╡ a81ac652-2c14-4b21-b46f-48f400d26849
let
	x, y = hibbs.growth, hibbs.vote
	b̂ = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
	(a = mean(y) - b̂ * mean(x), b = b̂)
end

# ╔═╡ 8188ccf7-c3c6-4f8c-b7ee-9d692a726c7e
md" ###### Residual sum of squares at a few values of (a, b):"

# ╔═╡ f6a65b1d-b36b-41ed-a1b5-1048cc91bf74
rss(x, y, a, b) = sum((y .- (a .+ b .* x)) .^ 2)

# ╔═╡ ba0a1e73-e3ca-4abf-9219-2bc8d2a0266a
DataFrame([(a = a, b = b, rss = round(rss(hibbs.growth, hibbs.vote, a, b); digits=1))
	for (a, b) in [(46.2, 3.1), (46.0, 3.1), (46.4, 3.1), (46.2, 2.9), (46.2, 3.3)]])

# ╔═╡ 515f073c-a365-4ce7-9297-3f009666b9f7
let
	(; a, b) = ls_hibbs
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="RSS as a function of a (b = $(round(b; digits=2)))", xlabel="a", ylabel="RSS")
	a_range = LinRange(a - 4, a + 4, 100)
	lines!(a_range, [rss(hibbs.growth, hibbs.vote, k, b) for k in a_range])
	vlines!(ax, a; color=:grey, linestyle=:dash)
	ax = Axis(f[1, 2]; title="RSS as a function of b (a = $(round(a; digits=2)))", xlabel="b", ylabel="RSS")
	b_range = LinRange(b - 2, b + 2, 100)
	lines!(b_range, [rss(hibbs.growth, hibbs.vote, a, k) for k in b_range])
	vlines!(ax, b; color=:grey, linestyle=:dash)
	f
end

# ╔═╡ 18788780-69d7-4de7-a336-e59803db6039
md" ###### Maximum likelihood: the log of the likelihood (8.6), without priors."

# ╔═╡ 15bc419d-0ba5-443f-a006-91ec01dd8388
loglik(x, y, a, b, σ) = sum(logpdf.(Normal.(a .+ b .* x, σ), y))

# ╔═╡ db4e904e-0c44-42a7-9520-d74e9c374dc2
mle_hibbs = let
	negll(θ) = -loglik(hibbs.growth, hibbs.vote, θ[1], θ[2], exp(θ[3]))  # σ = exp(θ[3]) > 0
	θ = Optim.minimizer(optimize(negll, [50.0, 0.0, 1.0], BFGS()))
	(a = θ[1], b = θ[2], sigma = exp(θ[3]))
end

# ╔═╡ 6dfe675b-18a1-4ac0-8fc7-7ee05719bb38
md" ###### The maximum likelihood estimate of σ divides by n, not n - 2:"

# ╔═╡ 542374b2-8b2c-4e12-b968-2dab85507cdc
let
	n = nrow(hibbs)
	(; a, b) = ls_hibbs
	(sigma_n = sqrt(rss(hibbs.growth, hibbs.vote, a, b) / n),
		sigma_n_minus_2 = sqrt(rss(hibbs.growth, hibbs.vote, a, b) / (n - 2)))
end

# ╔═╡ fd0d6cc9-66a4-4bb1-b259-abe26f413973
md" ###### With flat priors, CmdStan's `Optimize()` also gives the maximum likelihood estimate:"

# ╔═╡ 38992164-41fe-459f-b52e-51f7f0477229
stan8_1f = "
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
	y ~ normal(a + b * x, sigma);  // no priors: flat
}";

# ╔═╡ 5d23e77e-d529-40e1-8fc9-6584d4102be8
opt_hibbs = let
	global m8_1f = StanModel("m8_1f", stan8_1f)
	opt = stan(m8_1f, Optimize(); data=(N=nrow(hibbs), x=hibbs.growth, y=hibbs.vote))
	df = DataFrame(opt)
	(a = df.a[1], b = df.b[1], sigma = df.sigma[1])
end

# ╔═╡ 8ffe8101-da52-4bae-a921-788b8f50f8ac
md" ###### Bayesian fit, with weak priors scaled to the data as in rstanarm:"

# ╔═╡ 25636ef7-6b96-4f2c-9380-ed37cfab1ab2
stan8_1 = "
data {
	int<lower=1> N;
	vector[N] x;
	vector[N] y;
}
transformed data {
	real sy = sd(y);
	real sx = sd(x);
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	a ~ normal(mean(y), 2.5 * sy);
	b ~ normal(0, 2.5 * sy / sx);
	sigma ~ exponential(1 / sy);
	y ~ normal(a + b * x, sigma);
}";

# ╔═╡ 46dd93bd-159c-49ae-b0bb-ac94cd701dae
let
	data = (N=nrow(hibbs), x=hibbs.growth, y=hibbs.vote)
	global m8_1s = StanModel("m8_1s", stan8_1)
	global fit8_1s = stan(m8_1s, Sample(); data)
	fit_summary(fit8_1s)
end

# ╔═╡ 62656309-d5dc-45be-9e45-fcb02efd3683
begin
	post8_1s = posterior_df(fit8_1s)
	ms8_1s = model_summary(post8_1s, [:a, :b, :sigma])
end

# ╔═╡ 645e222b-d862-483d-a00b-497e4cff4f89
md" ###### Compare the estimates:"

# ╔═╡ dcc8a2f1-c837-447c-a4c2-ebeacc85176a
DataFrame(
	parameter = ["a", "b", "sigma"],
	least_squares = round.(collect(ls_hibbs); digits=2),
	max_likelihood = round.(collect(mle_hibbs); digits=2),
	cmdstan_optimize = round.(collect(opt_hibbs); digits=2),
	stan_median = round.(ms8_1s.median; digits=2),
	stan_mad_sd = round.(ms8_1s.mad_sd; digits=2))

# ╔═╡ d92c632c-668a-4879-9aa1-b23ffe118fd5
md" ###### Standard errors and covariance of (â, b̂), from the curvature of the log likelihood:"

# ╔═╡ c3b05bec-d03a-4307-b12c-1ed8ab8c67df
ls_cov = let
	X = [ones(nrow(hibbs)) hibbs.growth]
	ls_hibbs.sigma^2 * inv(X' * X)
end

# ╔═╡ 631a52f4-5ebc-4106-9653-8e700b3f5904
(a_se = sqrt(ls_cov[1, 1]), b_se = sqrt(ls_cov[2, 2]), correlation = ls_cov[1, 2] / sqrt(ls_cov[1, 1] * ls_cov[2, 2]))

# ╔═╡ ea26f403-47b3-46a2-b593-0bc7a7777b2c
let
	(; a, b, sigma) = ls_hibbs
	a_se, b_se = sqrt.(diag(ls_cov))
	a_grid = LinRange(40, 52, 80)
	b_grid = LinRange(0.5, 6, 80)
	ll = [loglik(hibbs.growth, hibbs.vote, ag, bg, sigma) for ag in a_grid, bg in b_grid]
	f = Figure(; size=(1200, 450))
	ax = Axis3(f[1, 1]; title="likelihood, p(y | a, b)", xlabel="a", ylabel="b", zlabel="")
	surface!(ax, a_grid, b_grid, exp.(ll .- maximum(ll)))
	ax = Axis(f[1, 2]; title="(â ± 1 std err, b̂ ± 1 std err)", xlabel="a", ylabel="b")
	limits!(ax, 40, 52, 0.5, 6)
	errorbars!(ax, [a], [b], [a_se]; direction=:x, whiskerwidth=8, color=:black)
	errorbars!(ax, [a], [b], [b_se]; whiskerwidth=8, color=:black)
	scatter!(ax, [a], [b]; color=:black)
	ax = Axis(f[1, 3]; title="(â, b̂) and covariance matrix", xlabel="a", ylabel="b")
	limits!(ax, 40, 52, 0.5, 6)
	lines!(ax, getellipsepoints([a, b], ls_cov, 0.68)...; color=:black)
	scatter!(ax, [a], [b]; color=:black)
	f
end

# ╔═╡ d3c08ef0-6124-4b12-8c43-7d3b80cbde40
let
	â = summary_value(ms8_1s, :a, :median)
	b̂ = summary_value(ms8_1s, :b, :median)
	x = LinRange(-0.5, 4.5, 100)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Data and linear fit", xlabel="x", ylabel="y")
	scatter!(hibbs.growth, hibbs.vote; color=:black)
	lines!(x, â .+ b̂ .* x)
	text!(2.0, 48; text="y = $(round(â; digits=1)) + $(round(b̂; digits=1)) x")
	ax = Axis(f[1, 2]; title="Data and range of possible linear fits", xlabel="x", ylabel="y")
	for i in 1:50
		lines!(x, post8_1s.a[i] .+ post8_1s.b[i] .* x; color=(:grey, 0.5))
	end
	scatter!(hibbs.growth, hibbs.vote; color=:black)
	f
end

# ╔═╡ 33c3430c-7e6a-4ebf-9421-3b42d87f0e68
md" ###### The negative correlation of a and b, shown with the posterior draws:"

# ╔═╡ bc2c13c7-4e9d-4dbd-b991-8c9aef48e9ee
let
	μ = [mean(post8_1s.a), mean(post8_1s.b)]
	Σ = cov([post8_1s.a post8_1s.b])
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Posterior draws of (a, b) with 50% and 95% ellipses", xlabel="a", ylabel="b")
	scatter!(post8_1s.a, post8_1s.b; markersize=3, color=(:grey, 0.5))
	lines!(getellipsepoints(μ, Σ, 0.5)...; color=:darkred, label="50%")
	lines!(getellipsepoints(μ, Σ, 0.95)...; color=:black, label="95%")
	axislegend(; position=:rt)
	f
end

# ╔═╡ 66faff25-b173-46c5-8635-dedce1c2bfae
infl = let
	Random.seed!(8)
	x = collect(2.0:1.0:12.0)
	y = 2 .+ 2 .* x .+ rand(Normal(0, 4), length(x))
	b̂ = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
	â = mean(y) - b̂ * mean(x)
	(x = x, y = y, a = â, b = b̂)
end

# ╔═╡ 004edd7c-4920-4fdc-b0bc-b5fff13f94a3
let
	(; x, y, a, b) = infl
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Rubber bands from each point to the least squares line", xlabel="x", ylabel="y")
	for i in eachindex(x)
		lines!([x[i], x[i]], [y[i], a + b * x[i]]; color=:grey)
	end
	lines!(1.5:0.1:12.5, a .+ b .* (1.5:0.1:12.5); color=:darkred)
	scatter!(x, y; color=:black)
	f
end

# ╔═╡ 4e835dae-f1e9-4767-b254-6f1cf51b0e37
md" ###### Change in b̂ when yᵢ increases by 1, from (8.3): negative left of x̄, zero at x̄, positive right of it."

# ╔═╡ 233f950f-4071-46e0-a03f-04c8150da1e3
let
	(; x) = infl
	DataFrame(x = x, influence_on_b = round.((x .- mean(x)) ./ sum((x .- mean(x)) .^ 2); digits=4))
end

# ╔═╡ 22748059-6cb5-4829-bb03-a7600a8af673
let
	x, y = hibbs.growth, hibbs.vote
	n = length(x)
	s1 = sum((x[j] - x[i]) * (y[j] - y[i]) for i in 1:n, j in 1:n)
	s2 = sum((x[j] - x[i])^2 for i in 1:n, j in 1:n)
	(weighted_average_of_slopes = s1 / s2, least_squares_b = ls_hibbs.b)
end

# ╔═╡ ee73ddf1-5675-4c27-be25-666b76ca1fe8
md" ###### For 10 data points and 2 coefficients, a 95% confidence interval uses the t distribution with 8 degrees of freedom:"

# ╔═╡ f9337b58-d0d2-4774-b5e9-775f37d5be1a
quantile(TDist(8), 0.975)

# ╔═╡ 3956f0d2-ac27-4f73-974e-d175ebcc9972
md" ###### Flat priors and optimization reproduce `lm`:"

# ╔═╡ aed24ce4-db8f-4de2-863b-abbfd1a906bc
let
	opt = DataFrame(stan(m8_1f, Optimize(); data=(N=nrow(fake), x=fake.x, y=fake.y)))
	(a = opt.a[1], b = opt.b[1], sigma = opt.sigma[1])
end

# ╔═╡ Cell order:
# ╟─53cabf93-4721-4a94-8cf2-0027d6956c3d
# ╟─80654ee5-415a-4d0f-a3e9-7aba64dbdaed
# ╠═8dec7b41-6a63-40c4-8e85-2e57b10f418c
# ╠═a7e8b8f4-e5c6-4203-8b10-db83c49f14fd
# ╠═117bce29-5156-434a-9cfd-400e27703682
# ╟─9553193f-f338-470c-892c-2745ccac23a9
# ╠═670da67b-fa90-41b9-99c1-e1aa403cb49e
# ╟─5c1dee90-d13a-4069-83b2-b6939ae98862
# ╠═19540997-ed1b-4445-8c61-06dc2452b4f8
# ╟─cdaeb7b2-a99e-46f2-9823-ba657134bd2e
# ╠═17a2f7fb-3100-4783-84f5-b6041e610c58
# ╟─0cd5a9ac-d42c-44ed-8b12-ffe9c627e94c
# ╠═a81ac652-2c14-4b21-b46f-48f400d26849
# ╟─8188ccf7-c3c6-4f8c-b7ee-9d692a726c7e
# ╠═f6a65b1d-b36b-41ed-a1b5-1048cc91bf74
# ╠═ba0a1e73-e3ca-4abf-9219-2bc8d2a0266a
# ╠═515f073c-a365-4ce7-9297-3f009666b9f7
# ╟─18788780-69d7-4de7-a336-e59803db6039
# ╠═15bc419d-0ba5-443f-a006-91ec01dd8388
# ╠═db4e904e-0c44-42a7-9520-d74e9c374dc2
# ╟─6dfe675b-18a1-4ac0-8fc7-7ee05719bb38
# ╠═542374b2-8b2c-4e12-b968-2dab85507cdc
# ╟─fd0d6cc9-66a4-4bb1-b259-abe26f413973
# ╠═38992164-41fe-459f-b52e-51f7f0477229
# ╠═5d23e77e-d529-40e1-8fc9-6584d4102be8
# ╟─8ffe8101-da52-4bae-a921-788b8f50f8ac
# ╠═25636ef7-6b96-4f2c-9380-ed37cfab1ab2
# ╠═46dd93bd-159c-49ae-b0bb-ac94cd701dae
# ╠═62656309-d5dc-45be-9e45-fcb02efd3683
# ╟─645e222b-d862-483d-a00b-497e4cff4f89
# ╠═dcc8a2f1-c837-447c-a4c2-ebeacc85176a
# ╟─d92c632c-668a-4879-9aa1-b23ffe118fd5
# ╠═c3b05bec-d03a-4307-b12c-1ed8ab8c67df
# ╠═631a52f4-5ebc-4106-9653-8e700b3f5904
# ╠═ea26f403-47b3-46a2-b593-0bc7a7777b2c
# ╠═d3c08ef0-6124-4b12-8c43-7d3b80cbde40
# ╟─33c3430c-7e6a-4ebf-9421-3b42d87f0e68
# ╠═bc2c13c7-4e9d-4dbd-b991-8c9aef48e9ee
# ╟─261db479-f8cf-42b3-86d8-547facbe32e9
# ╠═66faff25-b173-46c5-8635-dedce1c2bfae
# ╠═004edd7c-4920-4fdc-b0bc-b5fff13f94a3
# ╟─4e835dae-f1e9-4767-b254-6f1cf51b0e37
# ╠═233f950f-4071-46e0-a03f-04c8150da1e3
# ╟─6ef207a8-ed88-41a9-b5fe-e3b2f9437362
# ╠═22748059-6cb5-4829-bb03-a7600a8af673
# ╟─b300c3e8-db6b-4369-bace-ba8ef1e5cb35
# ╠═e01b2475-ef68-48a8-9e80-7b17a5e2848d
# ╠═2c931278-db26-4ed6-9ddf-06b901fccf26
# ╠═ebea0c5b-fa4d-4bad-8966-ef25b084ebf5
# ╠═2eddfc5f-75dd-44c8-8032-925288fe6fb9
# ╠═77f16b11-a425-4214-b59a-f7e2aa21af78
# ╠═3ad4cc33-75f0-4068-a848-59f6cd1e928c
# ╟─ee73ddf1-5675-4c27-be25-666b76ca1fe8
# ╠═f9337b58-d0d2-4774-b5e9-775f37d5be1a
# ╟─3956f0d2-ac27-4f73-974e-d175ebcc9972
# ╠═aed24ce4-db8f-4de2-863b-abbfd1a906bc
