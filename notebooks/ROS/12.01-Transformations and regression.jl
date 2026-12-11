### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 960e1887-8135-4238-82c9-2402d53556de
using Pkg

# ╔═╡ 22b254c7-c80f-4dff-87ca-abb19ed08b5b
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 4f572aa3-47ad-4f78-a529-5031428650ff
begin
	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 59019400-522f-43cd-8dc8-ad6583feb929
md"## See chapter 12 in Regression and Other Stories.

###### This notebook covers sections 12.1 to 12.5. Notebook 12.02 covers sections 12.6 and 12.7."

# ╔═╡ 76c7e2e5-9f46-4794-b7bf-033d79b1003b
md" ###### Widen the notebook."

# ╔═╡ df6e096a-e30a-453e-808c-3d80863cc760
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

# ╔═╡ eff106d8-897c-4bc2-889d-e15817c75c4c
md" ###### All fits use one Stan model for linear regression with rstanarm's default weakly informative priors, so the results can be compared with the book's `stan_glm` output. `fit_lm` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ d139e112-d6df-429c-8624-984234418b47
stan12_lm = "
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

# ╔═╡ d97fd3e3-8a6f-4a8a-900e-8090dcf1988e
m12_lm = StanModel("m12_lm", stan12_lm);

# ╔═╡ a8e54cc9-9864-4c33-8a64-f0b50431c0dc
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m12_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	# draws × observations: the linear predictor and the log likelihood
	mu = post.Intercept .+ (isempty(xs) ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	(post = post[:, pars], ms = model_summary(post, pars), mu = mu, log_lik = Matrix(post[:, r"^log_lik"]))
end

# ╔═╡ d39300a8-0b8a-473b-b15b-b29e4173ce0d
function draws_and_line!(ax, fit, xname, x; n=10, transform=identity)
	p = fit.post
	for s in rand(1:nrow(p), n)
		lines!(ax, x, transform.(p.Intercept[s] .+ p[s, xname] .* x); color=:grey70, linewidth=1)
	end
	lines!(ax, x, transform.(median(p.Intercept) .+ median(p[:, xname]) .* x); color=:black, linewidth=2)
end

# ╔═╡ cb171159-c842-40ff-8d11-a7a5c3922761
md" ### 12.1 Linear transformations.

###### Earnings (dollars) and height (inches) from a 1990 survey of adult Americans:"

# ╔═╡ d59c68ec-e0e8-4d6a-9ca7-c0672ba51d29
earnings = let
	df = CSV.read(ros_datadir("Earnings", "earnings.csv"), DataFrame; missingstring="NA")
	df = dropmissing(df[:, [:earn, :height, :male]])
	df.z_height = (df.height .- mean(df.height)) ./ std(df.height)
	df
end;

# ╔═╡ 5af91198-0f6c-4c4c-bd51-3eca5b8c7fbd
earn_fit = fit_lm(earnings, :earn, [:height]);

# ╔═╡ 1651e446-2d63-4e51-a9f8-e89dd3ae7c14
earn_fit.ms

# ╔═╡ 70949f3c-bbe4-48ec-a42c-6dc5a2780056
md" ###### Figure 12.1: the fit with 10 posterior draws, and with the x-axis extended to zero. The one person with earnings above 300 000 dollars is left out of the plots."

# ╔═╡ ae614d01-10f7-4e96-b096-61d34fa8d9ad
let
	rng = MersenneTwister(121)
	sel = earnings.earn .< 300_000
	f = Figure(; size=default_figure_resolution)
	for (i, (title, xr)) in enumerate([("Fitted linear model", LinRange(57, 82, 50)), ("x-axis extended to 0", LinRange(0, 82, 50))])
		ax = Axis(f[1, i]; title, xlabel="height", ylabel="earnings")
		scatter!(ax, earnings.height[sel] .+ rand(rng, Uniform(-0.2, 0.2), count(sel)), earnings.earn[sel]; markersize=3, color=:black)
		draws_and_line!(ax, earn_fit, "height", xr)
	end
	f
end

# ╔═╡ 95ed46ca-bac1-4105-9f72-b69175e1d70f
md" ###### The same slope in millimeters and in miles, and per standard deviation of height:"

# ╔═╡ f20d4e63-ec85-49b6-a98f-7d064839e8ec
let
	b = summary_value(earn_fit.ms, "height", :median)
	sd_h = std(earnings.height)
	(per_inch = b, per_mm = b / 25.4, per_mile = b * 63360, sd_height_inches = sd_h, per_sd = b * sd_h)
end

# ╔═╡ 1d3b0e20-3746-463d-9526-726bb0b26487
md" ###### Standardized height (a z-score): the coefficient is the difference per standard deviation, and the intercept is the mean earnings at the mean height."

# ╔═╡ d74971a5-c4ab-4218-ac59-a2e31526b199
fit_lm(earnings, :earn, [:z_height]).ms

# ╔═╡ 71b7e790-a3d5-4e82-aa2e-896a8edccf98
md" ### 12.2 Centering and standardizing for models with interactions."

# ╔═╡ 1967518e-306d-4f29-897d-190c0111613e
kidiq = let
	df = CSV.read(ros_datadir("KidIQ", "kidiq.csv"), DataFrame)
	df.mom_hs_mom_iq = df.mom_hs .* df.mom_iq
	# centered at the means
	df.c_mom_hs = df.mom_hs .- mean(df.mom_hs)
	df.c_mom_iq = df.mom_iq .- mean(df.mom_iq)
	df.c_mom_hs_c_mom_iq = df.c_mom_hs .* df.c_mom_iq
	# centered at conventional reference points
	df.c2_mom_hs = df.mom_hs .- 0.5
	df.c2_mom_iq = df.mom_iq .- 100
	df.c2_mom_hs_c2_mom_iq = df.c2_mom_hs .* df.c2_mom_iq
	# centered and divided by 2 standard deviations
	df.z_mom_hs = (df.mom_hs .- mean(df.mom_hs)) ./ (2std(df.mom_hs))
	df.z_mom_iq = (df.mom_iq .- mean(df.mom_iq)) ./ (2std(df.mom_iq))
	df.z_mom_hs_z_mom_iq = df.z_mom_hs .* df.z_mom_iq
	df
end;

# ╔═╡ 316016ad-827f-4074-a169-6d9b39b99f5d
md" ###### The interaction model on the original scales; the main effects are comparisons at mom_iq = 0 and mom_hs = 0:"

# ╔═╡ 32e8bedb-00bf-4b90-a241-db5f5d36d160
fit_lm(kidiq, :kid_score, [:mom_hs, :mom_iq, :mom_hs_mom_iq]).ms

# ╔═╡ c39a0f3c-61c7-4fc7-8102-baa27f82b5ea
md" ###### Centered at the means of the data:"

# ╔═╡ 43484f9c-49a6-4f18-b938-b6ac0a6c11f5
fit_lm(kidiq, :kid_score, [:c_mom_hs, :c_mom_iq, :c_mom_hs_c_mom_iq]).ms

# ╔═╡ 90844a62-452d-4643-9d3d-c273d9852c66
md" ###### Centered at mom_hs = 0.5 and mom_iq = 100:"

# ╔═╡ 0a4449b0-b4e5-4fe8-9907-00df15cd1539
fit_lm(kidiq, :kid_score, [:c2_mom_hs, :c2_mom_iq, :c2_mom_hs_c2_mom_iq]).ms

# ╔═╡ 4eccaf2a-1c6c-4514-b0ee-183552b3814a
md" ###### Centered and divided by 2 standard deviations, which puts a binary predictor and a continuous one on roughly the same scale:"

# ╔═╡ a03f6ade-2643-49c1-9fd2-30f648fec2a6
fit_lm(kidiq, :kid_score, [:z_mom_hs, :z_mom_iq, :z_mom_hs_z_mom_iq]).ms

# ╔═╡ 69d6ed18-e86d-47fe-b6cc-9b8730da070f
md" ### 12.3 Correlation and regression to the mean.

###### For standardized x and y, the least squares slope is the correlation. Figure 12.2: simulated standardized data with correlation 0.5."

# ╔═╡ 76a1a17c-136c-4d26-aa44-5294ff8c1075
let
	rng = MersenneTwister(123)
	xy = rand(rng, MvNormal([0.0, 0.0], [1 0.5; 0.5 1]), 1000)
	x, y = xy[1, :], xy[2, :]
	b = cov(x, y) / var(x)
	f = Figure(; size=default_figure_resolution)
	for (i, (title, slope)) in enumerate([("principal component line", 1.0), ("regression line of y on x, slope $(round(b; digits=2))", b)])
		ax = Axis(f[1, i]; title, xlabel="x", ylabel="y", aspect=DataAspect())
		scatter!(ax, x, y; markersize=3, color=:black)
		ablines!(ax, 0, slope; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 9dde513c-9e2f-4090-9dc3-f7e18ba34021
md" ### 12.4 Logarithmic transformations.

###### Log earnings regressed on height, for the people with positive earnings:"

# ╔═╡ 2a91c6e3-8ab1-4994-9478-52763e569bb4
earnings_pos = let
	df = earnings[earnings.earn .> 0, :]
	df.log_earn = log.(df.earn)
	df.log10_earn = log10.(df.earn)
	df.log_height = log.(df.height)
	df.height_male = df.height .* df.male
	df.z_height = (df.height .- mean(df.height)) ./ std(df.height)
	df.z_height_male = df.z_height .* df.male
	df
end;

# ╔═╡ ddb22009-16b5-4a59-a485-fe33f21df8e4
logmodel_1 = fit_lm(earnings_pos, :log_earn, [:height]);

# ╔═╡ b51e221e-74a8-494f-9cbf-b43db8df82e8
logmodel_1.ms

# ╔═╡ 4bb8eebd-ce55-419b-aa9c-b9af92f231be
md" ###### Figure 12.3: the fit on the log scale and on the original scale."

# ╔═╡ 3ff4e20c-5db8-4a7c-81a9-b5901e48203d
let
	rng = MersenneTwister(124)
	jit = earnings_pos.height .+ rand(rng, Uniform(-0.2, 0.2), nrow(earnings_pos))
	xr = LinRange(57, 82, 50)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="Log regression plotted on log scale", xlabel="height", ylabel="log (earnings)")
	scatter!(ax1, jit, earnings_pos.log_earn; markersize=3, color=:black)
	draws_and_line!(ax1, logmodel_1, "height", xr)
	ax2 = Axis(f[1, 2]; title="Log regression plotted on original scale", xlabel="height", ylabel="earnings")
	sel = earnings_pos.earn .< 300_000
	scatter!(ax2, jit[sel], earnings_pos.earn[sel]; markersize=3, color=:black)
	draws_and_line!(ax2, logmodel_1, "height", xr; transform=exp)
	f
end

# ╔═╡ ab438ad0-933f-4429-9465-23e4ea2ede57
md" ###### Figure 12.4: for small coefficients b, exp(b) − 1 ≈ b, so a coefficient of 0.06 on the log scale is close to a 6% difference."

# ╔═╡ 45f83dec-ab7a-478a-8a82-26b6c6398a2b
let
	b = LinRange(-1, 1, 101)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="coefficient", ylabel="exp (coefficient) − 1", aspect=DataAspect())
	lines!(ax, b, exp.(b) .- 1; color=:black, linewidth=2)
	ablines!(ax, 0, 1; color=:grey, linestyle=:dash)
	f
end

# ╔═╡ 198a9c47-215f-40ac-9ddf-648875fd93e3
md" ###### Figure 12.5: posterior predictive checks, 100 replications (grey) against the data (black), for the linear model of earnings and the model of log earnings."

# ╔═╡ 983c794a-777b-4efe-b861-a4d7b2d122e7
function ppc_dens!(ax, y, fit; n=100)
	p = fit.post
	for s in rand(1:nrow(p), n)
		k = kde(fit.mu[s, :] .+ p.sigma[s] .* randn(length(y)))
		lines!(ax, k.x, k.density; color=(:grey, 0.3), linewidth=0.5)
	end
	k = kde(Float64.(y))
	lines!(ax, k.x, k.density; color=:black, linewidth=2)
end

# ╔═╡ 593d5878-11bc-41c5-b09d-3dedf55c11c2
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="earn", xlabel="earnings")
	ppc_dens!(ax1, earnings.earn, earn_fit)
	ax2 = Axis(f[1, 2]; title="log(earn)", xlabel="log earnings")
	ppc_dens!(ax2, earnings_pos.log_earn, logmodel_1)
	f
end

# ╔═╡ fca91e87-e4b2-4741-9738-37a5a1a03fd2
md" ###### Base 10 logarithms: the coefficient is smaller by a factor log(10) = 2.3 but represents the same 6% difference."

# ╔═╡ 89053770-d063-4830-aacb-b0983d9175eb
fit_lm(earnings_pos, :log10_earn, [:height]).ms

# ╔═╡ 9c37594f-b32e-4e3f-8596-cb48bcc77784
md" ###### Adding sex: each inch of height now corresponds to about 2%, and a man earns exp(0.37) ≈ 1.45 times a woman of the same height."

# ╔═╡ 88511962-9c86-42c1-9de6-66f1e5d792c6
logmodel_2 = fit_lm(earnings_pos, :log_earn, [:height, :male]);

# ╔═╡ 6102113a-6a17-4aef-ba66-0b499c37bbab
logmodel_2.ms

# ╔═╡ 63e07049-ea93-40d8-b4d4-5f4e1bd97a0a
md" ###### σ ≈ 0.87 means that about 68% of earnings fall within a factor exp(0.87) ≈ 2.4 of the prediction, and R² is low:"

# ╔═╡ fcf9f6f6-dbfb-4fcb-a1c6-82b95b0f8e9c
let
	σ = summary_value(logmodel_2.ms, "sigma", :median)
	(factor = exp(σ), R2 = 1 - σ^2 / var(earnings_pos.log_earn))
end

# ╔═╡ 0c59c113-9d5c-4250-be27-cfae9fc3c7db
md" ###### With an interaction between height and sex:"

# ╔═╡ e8dffaeb-3847-455a-a8c9-effb61981e2b
fit_lm(earnings_pos, :log_earn, [:height, :male, :height_male]).ms

# ╔═╡ 82798524-f134-48dd-8cf6-ea099439ce1e
md" ###### With standardized height, the main effects are comparisons at the average height:"

# ╔═╡ fda9f769-2207-4aa8-bd2d-8fd76730e940
fit_lm(earnings_pos, :log_earn, [:z_height, :male, :z_height_male]).ms

# ╔═╡ a919c318-5206-49ce-a785-75785d49c399
md" ###### Log-log model: a 1% difference in height corresponds to about a 1.6% difference in earnings (an elasticity)."

# ╔═╡ eb7ca6a1-ddb6-4daf-a0a9-cfd5cbed404c
fit_lm(earnings_pos, :log_earn, [:log_height, :male]).ms

# ╔═╡ ffae7dbc-55a5-41b0-b487-cb4c7048fcf4
md" ### 12.5 Other transformations.

###### Square root transformations compress large values less than logarithms, but their coefficients are harder to interpret. The book's handedness histogram (figure 12.6) has no data in ROS-Examples.

###### Discrete predictors: the mother's work history in the child test score data, as indicators with level 1 (not working in the first three years) as the baseline."

# ╔═╡ 9a9202a7-24d5-4939-98fe-3ef3c652d409
kidiq_work = let
	df = DataFrames.select(kidiq, :kid_score, :mom_work)
	for k in 2:4
		df[!, "mom_work_$k"] = Float64.(df.mom_work .== k)
	end
	df
end;

# ╔═╡ 8f30958a-2165-4b81-883f-43285b4eae61
fit_lm(kidiq_work, :kid_score, [:mom_work_2, :mom_work_3, :mom_work_4]).ms

# ╔═╡ d624ce5d-c27a-4165-a98a-1e64e0583137
md" ###### Support for same-sex marriage by age, from a national survey in 2004 (ages above 91 counted as 91):"

# ╔═╡ 85f04ed6-8afd-4674-8651-cd264ca576ff
gay = let
	df = CSV.read(ros_datadir("Gay", "gay_by_age.csv"), DataFrame)
	cuts = [0, 29, 39, 49, 59, 69, 79, 100]
	df.age_bin = [findfirst(c -> a <= c, cuts[2:end]) for a in df.age]
	for k in 2:7
		df[!, "age_$(cuts[k])_$(cuts[k + 1])"] = Float64.(df.age_bin .== k)
	end
	df
end;

# ╔═╡ 8678ff9d-fec1-44bb-9db5-3db8bf69824e
gay_linear = fit_lm(gay, :support, [:age]);

# ╔═╡ 97d68be7-7c64-4ab8-88b0-e74ba0bcb35d
gay_linear.ms

# ╔═╡ a3edf2f4-e99f-4418-81b8-06bc9fda663e
md" ###### Indicators for decades of age, with ages up to 29 as the baseline:"

# ╔═╡ 5842449d-fa1c-4105-8eae-37f6325ee207
gay_binned = fit_lm(gay, :support, Symbol.(names(gay, r"^age_\d")));

# ╔═╡ 93cdd468-4170-4acc-95ec-1da587cae6a8
gay_binned.ms

# ╔═╡ be08272c-dd54-4cf7-9bfc-09843958e10c
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="Linear regression", xlabel="Age", ylabel="Support for same-sex marriage")
	ax2 = Axis(f[1, 2]; title="Discretized age predictors", xlabel="Age", ylabel="Support for same-sex marriage")
	for ax in (ax1, ax2)
		limits!(ax, 16, 93, 0, 0.65)
		scatter!(ax, gay.age, gay.support; color=:grey40, markersize=6)
	end
	draws_and_line!(ax1, gay_linear, "age", LinRange(18, 91, 20); n=0)
	m = gay_binned.ms
	a = summary_value(m, "Intercept", :median)
	cuts = [18, 29, 39, 49, 59, 69, 79, 91]
	for k in 1:7
		level = a + (k == 1 ? 0.0 : summary_value(m, names(gay, r"^age_\d")[k - 1], :median))
		lines!(ax2, [cuts[k], cuts[k + 1]], [level, level]; color=:black, linewidth=2)
	end
	f
end

# ╔═╡ 89be27d9-ecdd-487a-8d99-e50cf3a40df3
md" ###### Index and indicator variables: a factor with J levels enters a regression with an intercept as J − 1 indicators; the level left out is the baseline."

# ╔═╡ Cell order:
# ╠═960e1887-8135-4238-82c9-2402d53556de
# ╠═22b254c7-c80f-4dff-87ca-abb19ed08b5b
# ╠═4f572aa3-47ad-4f78-a529-5031428650ff
# ╟─59019400-522f-43cd-8dc8-ad6583feb929
# ╟─76c7e2e5-9f46-4794-b7bf-033d79b1003b
# ╟─df6e096a-e30a-453e-808c-3d80863cc760
# ╟─eff106d8-897c-4bc2-889d-e15817c75c4c
# ╠═d139e112-d6df-429c-8624-984234418b47
# ╠═d97fd3e3-8a6f-4a8a-900e-8090dcf1988e
# ╠═a8e54cc9-9864-4c33-8a64-f0b50431c0dc
# ╠═d39300a8-0b8a-473b-b15b-b29e4173ce0d
# ╟─cb171159-c842-40ff-8d11-a7a5c3922761
# ╠═d59c68ec-e0e8-4d6a-9ca7-c0672ba51d29
# ╠═5af91198-0f6c-4c4c-bd51-3eca5b8c7fbd
# ╠═1651e446-2d63-4e51-a9f8-e89dd3ae7c14
# ╟─70949f3c-bbe4-48ec-a42c-6dc5a2780056
# ╠═ae614d01-10f7-4e96-b096-61d34fa8d9ad
# ╟─95ed46ca-bac1-4105-9f72-b69175e1d70f
# ╠═f20d4e63-ec85-49b6-a98f-7d064839e8ec
# ╟─1d3b0e20-3746-463d-9526-726bb0b26487
# ╠═d74971a5-c4ab-4218-ac59-a2e31526b199
# ╟─71b7e790-a3d5-4e82-aa2e-896a8edccf98
# ╠═1967518e-306d-4f29-897d-190c0111613e
# ╟─316016ad-827f-4074-a169-6d9b39b99f5d
# ╠═32e8bedb-00bf-4b90-a241-db5f5d36d160
# ╟─c39a0f3c-61c7-4fc7-8102-baa27f82b5ea
# ╠═43484f9c-49a6-4f18-b938-b6ac0a6c11f5
# ╟─90844a62-452d-4643-9d3d-c273d9852c66
# ╠═0a4449b0-b4e5-4fe8-9907-00df15cd1539
# ╟─4eccaf2a-1c6c-4514-b0ee-183552b3814a
# ╠═a03f6ade-2643-49c1-9fd2-30f648fec2a6
# ╟─69d6ed18-e86d-47fe-b6cc-9b8730da070f
# ╠═76a1a17c-136c-4d26-aa44-5294ff8c1075
# ╟─9dde513c-9e2f-4090-9dc3-f7e18ba34021
# ╠═2a91c6e3-8ab1-4994-9478-52763e569bb4
# ╠═ddb22009-16b5-4a59-a485-fe33f21df8e4
# ╠═b51e221e-74a8-494f-9cbf-b43db8df82e8
# ╟─4bb8eebd-ce55-419b-aa9c-b9af92f231be
# ╠═3ff4e20c-5db8-4a7c-81a9-b5901e48203d
# ╟─ab438ad0-933f-4429-9465-23e4ea2ede57
# ╠═45f83dec-ab7a-478a-8a82-26b6c6398a2b
# ╟─198a9c47-215f-40ac-9ddf-648875fd93e3
# ╠═983c794a-777b-4efe-b861-a4d7b2d122e7
# ╠═593d5878-11bc-41c5-b09d-3dedf55c11c2
# ╟─fca91e87-e4b2-4741-9738-37a5a1a03fd2
# ╠═89053770-d063-4830-aacb-b0983d9175eb
# ╟─9c37594f-b32e-4e3f-8596-cb48bcc77784
# ╠═88511962-9c86-42c1-9de6-66f1e5d792c6
# ╠═6102113a-6a17-4aef-ba66-0b499c37bbab
# ╟─63e07049-ea93-40d8-b4d4-5f4e1bd97a0a
# ╠═fcf9f6f6-dbfb-4fcb-a1c6-82b95b0f8e9c
# ╟─0c59c113-9d5c-4250-be27-cfae9fc3c7db
# ╠═e8dffaeb-3847-455a-a8c9-effb61981e2b
# ╟─82798524-f134-48dd-8cf6-ea099439ce1e
# ╠═fda9f769-2207-4aa8-bd2d-8fd76730e940
# ╟─a919c318-5206-49ce-a785-75785d49c399
# ╠═eb7ca6a1-ddb6-4daf-a0a9-cfd5cbed404c
# ╟─ffae7dbc-55a5-41b0-b487-cb4c7048fcf4
# ╠═9a9202a7-24d5-4939-98fe-3ef3c652d409
# ╠═8f30958a-2165-4b81-883f-43285b4eae61
# ╟─d624ce5d-c27a-4165-a98a-1e64e0583137
# ╠═85f04ed6-8afd-4674-8651-cd264ca576ff
# ╠═8678ff9d-fec1-44bb-9db5-3db8bf69824e
# ╠═97d68be7-7c64-4ab8-88b0-e74ba0bcb35d
# ╟─a3edf2f4-e99f-4418-81b8-06bc9fda663e
# ╠═5842449d-fa1c-4105-8eae-37f6325ee207
# ╠═93cdd468-4170-4acc-95ec-1da587cae6a8
# ╠═be08272c-dd54-4cf7-9bfc-09843958e10c
# ╟─89be27d9-ecdd-487a-8d99-e50cf3a40df3
