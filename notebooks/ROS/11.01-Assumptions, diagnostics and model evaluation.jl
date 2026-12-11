### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 734bd35e-0540-4fad-8294-c586417ea495
using Pkg

# ╔═╡ 21ccac74-c2b8-49b8-ad50-ff05a8cc4df5
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 406c0d8c-7cb9-4bb4-94c7-33a46628eb22
begin
	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ a95f6f85-1acf-45cc-9185-9c51af0edd3b
md"## See chapter 11 in Regression and Other Stories.

###### This notebook covers sections 11.1 to 11.5. Notebook 11.02 covers sections 11.6 to 11.8."

# ╔═╡ 5a52980d-d955-467d-820a-2240132e7ee1
md" ###### Widen the notebook."

# ╔═╡ faacd853-54ce-4e78-9f45-d29d7c0bf65d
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

# ╔═╡ 841c253a-97e0-45e8-a40e-4b247db953e6
md" ###### All fits use one Stan model for linear regression with rstanarm's default weakly informative priors, so the results can be compared with the book's `stan_glm` output. `fit_lm` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ aae401db-194e-48be-b400-0a1976373ca7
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

# ╔═╡ b74b6f96-0c4a-4c2e-a87f-ea46b3921534
m11_lm = StanModel("m11_lm", stan11_lm);

# ╔═╡ 972d30ab-8d91-4900-b593-2e8a435219ee
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m11_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	# draws × observations: the linear predictor and the log likelihood
	mu = post.Intercept .+ (isempty(xs) ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	(post = post[:, pars], ms = model_summary(post, pars), mu = mu, log_lik = Matrix(post[:, r"^log_lik"]))
end

# ╔═╡ 63196c78-ff19-4de2-8dd9-3dd5405d3e9f
md" ### 11.1 Assumptions of regression analysis.

###### In decreasing order of importance:
1. Validity: the data map to the research question (outcome, predictors and the population).
2. Representativeness: the sample represents the population, conditional on the predictors.
3. Additivity and linearity of the deterministic part.
4. Independence of the errors.
5. Equal variance of the errors.
6. Normality of the errors, which rarely matters for estimating the regression line."

# ╔═╡ 6b2d1d5f-1d1e-4600-a8fb-1d564afd5202
md" ### 11.2 Plotting the data and fitted model."

# ╔═╡ 7f931e4b-11eb-4368-927c-67fe0c3d0dc2
kidiq = CSV.read(ros_datadir("KidIQ", "kidiq.csv"), DataFrame);

# ╔═╡ 2ac82f29-fb75-48a8-9ab7-42b74100debb
kid_fit_2 = fit_lm(kidiq, :kid_score, [:mom_iq]);

# ╔═╡ 6cfaa39d-235f-449d-9502-b63c5ec349b6
kid_fit_2.ms

# ╔═╡ 980bcabc-5c34-48ef-a8d4-f1d1c1ce8945
md" ###### Figure 11.1: the fitted line (posterior medians) and 10 posterior draws of the line."

# ╔═╡ c94f1981-4e1e-4a56-bea1-75388713b5e1
let
	(; post, ms) = kid_fit_2
	x = LinRange(70, 140, 100)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Mother IQ score", ylabel="Child test score")
	scatter!(ax, kidiq.mom_iq, kidiq.kid_score; markersize=5, color=:black)
	for s in rand(1:nrow(post), 10)
		lines!(ax, x, post.Intercept[s] .+ post.mom_iq[s] .* x; color=:grey70, linewidth=1)
	end
	lines!(ax, x, summary_value(ms, "Intercept", :median) .+ summary_value(ms, "mom_iq", :median) .* x; color=:black, linewidth=2)
	f
end

# ╔═╡ 9a929b4a-354d-4b9f-bb4f-4fa2aef3d64d
kid_fit_3 = fit_lm(kidiq, :kid_score, [:mom_hs, :mom_iq]);

# ╔═╡ af4c5b7a-00ef-48ec-8096-df1ed9610267
kid_fit_3.ms

# ╔═╡ 3c74bb5e-5d04-4be5-965f-be22bdb364c4
md" ###### Figure 11.2: one plot per predictor, with the other predictor at its average."

# ╔═╡ a83eab86-f706-42aa-a04c-87d19e092f1f
let
	(; post) = kid_fit_3
	med = Dict(p => median(post[:, p]) for p in names(post))
	hs_bar, iq_bar = mean(kidiq.mom_hs), mean(kidiq.mom_iq)
	draws = rand(1:nrow(post), 10)
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Mother IQ score", ylabel="Child test score")
	scatter!(ax1, kidiq.mom_iq, kidiq.kid_score; markersize=5, color=:black)
	x = LinRange(70, 140, 100)
	for s in draws
		lines!(ax1, x, post.Intercept[s] .+ post.mom_hs[s] * hs_bar .+ post.mom_iq[s] .* x; color=:grey70, linewidth=1)
	end
	lines!(ax1, x, med["Intercept"] .+ med["mom_hs"] * hs_bar .+ med["mom_iq"] .* x; color=:black, linewidth=2)
	ax2 = Axis(f[1, 2]; xlabel="Mother completed high school", ylabel="Child test score", xticks=[0, 1])
	scatter!(ax2, kidiq.mom_hs .+ rand(Uniform(-0.03, 0.03), nrow(kidiq)), kidiq.kid_score; markersize=5, color=:black)
	for s in draws
		lines!(ax2, [0, 1], post.Intercept[s] .+ post.mom_hs[s] .* [0, 1] .+ post.mom_iq[s] * iq_bar; color=:grey70, linewidth=1)
	end
	lines!(ax2, [0, 1], med["Intercept"] .+ med["mom_hs"] .* [0, 1] .+ med["mom_iq"] * iq_bar; color=:black, linewidth=2)
	f
end

# ╔═╡ 05158c9b-46ad-49cb-bd7a-65c275a5d2ed
md" ###### Plotting the outcome against a continuous predictor, for each value of a treatment indicator (simulated data: a = 1, b = 2, θ = 5, σ = 2)."

# ╔═╡ 97045122-99c5-4164-b476-0dd80f9fa1b3
fake_1 = let
	rng = MersenneTwister(11)
	N = 100
	x = rand(rng, N)
	z = rand(rng, [0, 1], N)
	DataFrame(x = x, z = z, y = 1 .+ 2 .* x .+ 5 .* z .+ 2 .* randn(rng, N))
end;

# ╔═╡ 59e7417f-62e2-4133-b740-844e1c048b47
fake_fit_1 = fit_lm(fake_1, :y, [:x, :z]);

# ╔═╡ 5f6f8806-cf51-4b0f-96a8-a3b6fa1064a7
fake_fit_1.ms

# ╔═╡ cde049b9-2573-4eb4-9a8c-8fee09cb72a0
let
	a, b, θ = [summary_value(fake_fit_1.ms, p, :median) for p in ["Intercept", "x", "z"]]
	f = Figure(; size=default_figure_resolution)
	for i in 0:1
		ax = Axis(f[1, i + 1]; title="z = $i", xlabel="Pre-treatment predictor, x", ylabel="Outcome, y")
		limits!(ax, 0, 1, extrema(fake_1.y)...)
		sel = fake_1.z .== i
		scatter!(ax, fake_1.x[sel], fake_1.y[sel]; color=i == 0 ? :black : :white, strokecolor=:black, strokewidth=1, markersize=7)
		lines!(ax, [0, 1], a + θ * i .+ b .* [0, 1]; color=:black)
	end
	f
end

# ╔═╡ a7c97acc-109e-4843-8694-5892d727386b
md" ###### Ten pre-treatment predictors (b = 1, ..., 10): plot the outcome against the linear predictor."

# ╔═╡ 4f9ea168-8138-4437-a8e3-e528a5ea2157
fake_2 = let
	rng = MersenneTwister(12)
	N, K = 100, 10
	X = rand(rng, N, K)
	z = rand(rng, [0, 1], N)
	y = 1 .+ X * (1:K) .+ 5 .* z .+ 2 .* randn(rng, N)
	df = DataFrame(X, ["x$k" for k in 1:K])
	df.z = z
	df.y = y
	df
end;

# ╔═╡ a69bf17e-0d18-4521-8aea-f79c418b363f
fake_fit_2 = fit_lm(fake_2, :y, [Symbol.("x", 1:10); :z]);

# ╔═╡ 95979ed5-e2dc-44fe-8066-884e247e984f
fake_fit_2.ms

# ╔═╡ b7bb2bce-702c-4fc5-b8cf-670b614d3d37
md" ###### The linear predictor at the posterior mean (as `predict` in rstanarm), figure 11.4, and the residuals, figure 11.5:"

# ╔═╡ 74cc7d1a-a1fa-4ee5-8689-d67a5adeeaff
let
	y_hat = vec(mean(fake_fit_2.mu; dims=1))
	r = fake_2.y .- y_hat
	f = Figure(; size=(default_figure_resolution[1], 2 * default_figure_resolution[2] ÷ 1.4))
	for i in 0:1
		sel = fake_2.z .== i
		ax = Axis(f[1, i + 1]; title="z = $i", xlabel="Linear predictor, ŷ", ylabel="Outcome, y")
		scatter!(ax, y_hat[sel], fake_2.y[sel]; color=i == 0 ? :black : :white, strokecolor=:black, strokewidth=1, markersize=7)
		ablines!(ax, 0, 1; color=:black)
		ax2 = Axis(f[2, i + 1]; title="z = $i", xlabel="Linear predictor, ŷ", ylabel="Residual, r")
		scatter!(ax2, y_hat[sel], r[sel]; color=i == 0 ? :black : :white, strokecolor=:black, strokewidth=1, markersize=7)
		hlines!(ax2, [0]; color=:black)
	end
	f
end

# ╔═╡ 7e32afeb-1bb4-41b5-8161-ec0f8facb985
md" ### 11.3 Residual plots.

###### Figure 11.6: residuals of the child test score regressed on mother's IQ, with ±1 residual standard deviation:"

# ╔═╡ e22c33f3-5a2e-46ca-bc92-af0980fc5a21
let
	r = kidiq.kid_score .- vec(mean(kid_fit_2.mu; dims=1))
	σ = summary_value(kid_fit_2.ms, "sigma", :median)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Mother IQ score", ylabel="Residuals")
	scatter!(ax, kidiq.mom_iq, r; markersize=5, color=:black)
	hlines!(ax, [0]; color=:black)
	hlines!(ax, [-σ, σ]; color=:black, linestyle=:dot)
	f
end

# ╔═╡ 7eb1d3ba-8f4d-4721-b88a-f7b5633bf3ec
md" ###### Midterm and final exams in an introductory statistics class:"

# ╔═╡ bea4ac3a-c38e-4933-a05b-2b38104d7547
introclass = CSV.read(ros_datadir("Introclass", "gradesW4315.csv"), DataFrame);

# ╔═╡ 417e65db-caee-4bfe-bdc5-482d494edbaf
class_fit = fit_lm(introclass, :final, [:midterm]);

# ╔═╡ 41e66275-89be-422d-8f30-4287403d9af4
class_fit.ms

# ╔═╡ 22ece406-2dbb-47b3-940c-da09042e7ef6
function residual_plots(predicted, observed; prefix="")
	resid = observed .- predicted
	f = Figure(; size=default_figure_resolution)
	for (i, (x, title, xlabel)) in enumerate([(predicted, "Residuals vs. predicted values", "predicted value"),
			(observed, "Residuals vs. observed values", "observed value")])
		ax = Axis(f[1, i]; title=prefix * title, xlabel, ylabel="residual")
		scatter!(ax, x, resid; color=:black, markersize=6)
		hlines!(ax, [0]; color=:grey)
	end
	f
end

# ╔═╡ 59fc4b3f-1504-4929-ad6b-63a270d8b66d
md" ###### Figure 11.7: the right plot shows a strong pattern, but that is expected even when the model is right."

# ╔═╡ 94ca4612-79f3-4136-8a23-d318976ca3e2
residual_plots(vec(mean(class_fit.mu; dims=1)), introclass.final)

# ╔═╡ 383ccb53-41c1-4ca9-a3d1-5803f0100ff4
md" ###### Figure 11.8: the same plots for fake final exam scores simulated from the fitted model (a = 64.5, b = 0.7, σ = 14.8)."

# ╔═╡ 84806073-6cd6-4891-8b1a-ad9371702fd6
introclass_fake = let
	rng = MersenneTwister(13)
	DataFrame(midterm = introclass.midterm,
		final_fake = 64.5 .+ 0.7 .* introclass.midterm .+ 14.8 .* randn(rng, nrow(introclass)))
end;

# ╔═╡ 3431909f-a2b8-4dc4-b713-2ece7278a8d7
class_fake_fit = fit_lm(introclass_fake, :final_fake, [:midterm]);

# ╔═╡ 1f7095b1-9246-425e-83eb-4f1f33b5c646
residual_plots(vec(mean(class_fake_fit.mu; dims=1)), introclass_fake.final_fake; prefix="Fake data: ")

# ╔═╡ 2f234975-42fc-4a49-963c-e3605f2789fc
md" ### 11.4 Comparing data to replications from a fitted model.

###### Simon Newcomb's speed-of-light measurements, as deviations from 24 800 nanoseconds, fitted (inappropriately) with a normal distribution: a regression with only an intercept."

# ╔═╡ 8298b4e8-e906-4912-9e2b-c7a94c531255
newcomb = CSV.read(ros_datadir("Newcomb", "newcomb.csv"), DataFrame);

# ╔═╡ db14f452-344f-41be-991e-db532a9e232a
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Newcomb's measurements", xlabel="Deviation from 24 800 nanoseconds")
	hist!(ax, newcomb.y; bins=40, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	f
end

# ╔═╡ 88d5fc4a-2437-4a39-8652-f7d0c5e1d41f
newcomb_fit = fit_lm(newcomb, :y, Symbol[]);

# ╔═╡ 456297e6-be6c-45cd-981a-f8ae919ee3cd
newcomb_fit.ms

# ╔═╡ f949ef02-a5e5-4ce1-b5e6-8908519eb792
md" ###### One replicated dataset of 66 measurements for each posterior draw:"

# ╔═╡ 8639bf3f-8d29-45d8-b327-b23f612e9b1c
y_rep = let
	(; Intercept, sigma) = newcomb_fit.post
	Intercept .+ sigma .* randn(length(Intercept), nrow(newcomb))
end;

# ╔═╡ 852a1816-95ca-4ae9-b9fe-be476db515d0
md" ###### Figure 11.10: twenty replicated datasets."

# ╔═╡ d9789b79-2de8-45d5-8c4f-1a48b3c7503f
let
	f = Figure(; size=(1200, 900))
	for (j, s) in enumerate(rand(1:size(y_rep, 1), 20))
		ax = Axis(f[(j - 1) ÷ 4 + 1, (j - 1) % 4 + 1])
		hist!(ax, y_rep[s, :]; bins=12, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	end
	f
end

# ╔═╡ 3c9253d5-8bd6-4fb2-a59f-cdbfa9fb5eb1
md" ###### Figure 11.11: density estimates of the data (y) and 100 replications (yrep)."

# ╔═╡ c31a16cb-876d-4130-b5dd-c24a7bd81b60
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Deviation from 24 800 nanoseconds")
	for s in rand(1:size(y_rep, 1), 100)
		k = kde(y_rep[s, :])
		lines!(ax, k.x, k.density; color=(:grey, 0.3), linewidth=0.5)
	end
	k = kde(Float64.(newcomb.y))
	lines!(ax, k.x, k.density; color=:black, linewidth=2)
	f
end

# ╔═╡ e2cdbb46-f1ea-48f6-88b1-e506216912e6
md" ###### Figure 11.12: the smallest observation of the data (vertical line) and of each replicated dataset."

# ╔═╡ 06ea07ff-2f88-4f20-853a-10fbc8213e99
let
	test_rep = vec(minimum(y_rep; dims=2))
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Smallest observation")
	hist!(ax, test_rep; bins=40, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	vlines!(ax, [minimum(newcomb.y)]; color=:black, linewidth=2)
	f
end

# ╔═╡ 33573ae0-8786-4866-9b69-a46af164ef8c
(data_min = minimum(newcomb.y), fraction_of_replications_below = mean(vec(minimum(y_rep; dims=2)) .<= minimum(newcomb.y)))

# ╔═╡ adbb4c7e-88ac-4b44-a219-a1b77916f6ea
md" ### 11.5 Example: predictive simulation to check the fit of a time-series model.

###### US annual unemployment rate, 1947 to 2016 (figure 11.13):"

# ╔═╡ d8343d31-38e0-4b9a-8bd2-6acd2519c6d7
unemp = CSV.read(ros_datadir("Unemployment", "unemp.csv"), DataFrame);

# ╔═╡ 1598ab19-25dc-432f-827c-a836928e2355
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Year", ylabel="Unemployment rate", ytickformat=v -> string.(round.(Int, v), "%"))
	limits!(ax, nothing, nothing, 0, 11)
	lines!(ax, unemp.year, unemp.y; color=:black)
	f
end

# ╔═╡ e455f3de-6b1a-4180-ad1c-d560e13ac9f0
md" ###### A first-order autoregression: regress each year's rate on the previous year's rate."

# ╔═╡ a1a445ce-2240-4bfe-adf7-04e271eb2662
unemp_lag = DataFrame(y = unemp.y[2:end], y_lag = unemp.y[1:end-1]);

# ╔═╡ 67286dc4-0f92-4741-b622-cfe706ef80a7
unemp_fit = fit_lm(unemp_lag, :y, [:y_lag]);

# ╔═╡ 15a74ec5-03c6-43e3-b617-88d306991911
unemp_fit.ms

# ╔═╡ a2dbaa49-ad25-461a-8877-9776bea895f8
md" ###### Simulate replicated series: each year is drawn given the previous simulated year, starting from the 1947 value."

# ╔═╡ 225167be-1667-4452-b15f-ac2495c61829
y_rep_unemp = let
	(; Intercept, y_lag, sigma) = unemp_fit.post
	n_sims, n = nrow(unemp_fit.post), nrow(unemp)
	y = zeros(n_sims, n)
	y[:, 1] .= unemp.y[1]
	for t in 2:n
		y[:, t] = Intercept .+ y_lag .* y[:, t - 1] .+ sigma .* randn(n_sims)
	end
	y
end;

# ╔═╡ c14c14a0-2a24-4405-afd5-63a8d6c3f5d7
md" ###### Figure 11.14: fifteen simulated series."

# ╔═╡ 4a1417db-bce0-4a8a-b70e-7d4f552fe05a
let
	f = Figure(; size=(1300, 650))
	for (j, s) in enumerate(sort(rand(1:size(y_rep_unemp, 1), 15)))
		ax = Axis(f[(j - 1) ÷ 5 + 1, (j - 1) % 5 + 1]; title="Simulation $s")
		lines!(ax, unemp.year, y_rep_unemp[s, :]; color=:black)
	end
	f
end

# ╔═╡ 32e65fb1-a12a-4edc-b029-70dc0ff86e76
md" ###### The test statistic: the number of switches, years in which an increase is followed by a decrease or the other way around."

# ╔═╡ 98f0c80a-410f-4c4d-8a86-65b52d021fde
function switches(y)
	d = sign.(diff(y))
	count(d[2:end] .!= d[1:end-1])
end

# ╔═╡ 580a46d3-038d-4e0b-9fc6-1e7b8d8623ca
let
	test_rep = switches.(eachrow(y_rep_unemp))
	(data = switches(unemp.y), fraction_more = mean(test_rep .> switches(unemp.y)),
		interval_80 = quantile(test_rep, [0.1, 0.9]))
end

# ╔═╡ Cell order:
# ╠═734bd35e-0540-4fad-8294-c586417ea495
# ╠═21ccac74-c2b8-49b8-ad50-ff05a8cc4df5
# ╠═406c0d8c-7cb9-4bb4-94c7-33a46628eb22
# ╟─a95f6f85-1acf-45cc-9185-9c51af0edd3b
# ╟─5a52980d-d955-467d-820a-2240132e7ee1
# ╟─faacd853-54ce-4e78-9f45-d29d7c0bf65d
# ╟─841c253a-97e0-45e8-a40e-4b247db953e6
# ╠═aae401db-194e-48be-b400-0a1976373ca7
# ╠═b74b6f96-0c4a-4c2e-a87f-ea46b3921534
# ╠═972d30ab-8d91-4900-b593-2e8a435219ee
# ╟─63196c78-ff19-4de2-8dd9-3dd5405d3e9f
# ╟─6b2d1d5f-1d1e-4600-a8fb-1d564afd5202
# ╠═7f931e4b-11eb-4368-927c-67fe0c3d0dc2
# ╠═2ac82f29-fb75-48a8-9ab7-42b74100debb
# ╠═6cfaa39d-235f-449d-9502-b63c5ec349b6
# ╟─980bcabc-5c34-48ef-a8d4-f1d1c1ce8945
# ╠═c94f1981-4e1e-4a56-bea1-75388713b5e1
# ╠═9a929b4a-354d-4b9f-bb4f-4fa2aef3d64d
# ╠═af4c5b7a-00ef-48ec-8096-df1ed9610267
# ╟─3c74bb5e-5d04-4be5-965f-be22bdb364c4
# ╠═a83eab86-f706-42aa-a04c-87d19e092f1f
# ╟─05158c9b-46ad-49cb-bd7a-65c275a5d2ed
# ╠═97045122-99c5-4164-b476-0dd80f9fa1b3
# ╠═59e7417f-62e2-4133-b740-844e1c048b47
# ╠═5f6f8806-cf51-4b0f-96a8-a3b6fa1064a7
# ╠═cde049b9-2573-4eb4-9a8c-8fee09cb72a0
# ╟─a7c97acc-109e-4843-8694-5892d727386b
# ╠═4f9ea168-8138-4437-a8e3-e528a5ea2157
# ╠═a69bf17e-0d18-4521-8aea-f79c418b363f
# ╠═95979ed5-e2dc-44fe-8066-884e247e984f
# ╟─b7bb2bce-702c-4fc5-b8cf-670b614d3d37
# ╠═74cc7d1a-a1fa-4ee5-8689-d67a5adeeaff
# ╟─7e32afeb-1bb4-41b5-8161-ec0f8facb985
# ╠═e22c33f3-5a2e-46ca-bc92-af0980fc5a21
# ╟─7eb1d3ba-8f4d-4721-b88a-f7b5633bf3ec
# ╠═bea4ac3a-c38e-4933-a05b-2b38104d7547
# ╠═417e65db-caee-4bfe-bdc5-482d494edbaf
# ╠═41e66275-89be-422d-8f30-4287403d9af4
# ╠═22ece406-2dbb-47b3-940c-da09042e7ef6
# ╟─59fc4b3f-1504-4929-ad6b-63a270d8b66d
# ╠═94ca4612-79f3-4136-8a23-d318976ca3e2
# ╟─383ccb53-41c1-4ca9-a3d1-5803f0100ff4
# ╠═84806073-6cd6-4891-8b1a-ad9371702fd6
# ╠═3431909f-a2b8-4dc4-b713-2ece7278a8d7
# ╠═1f7095b1-9246-425e-83eb-4f1f33b5c646
# ╟─2f234975-42fc-4a49-963c-e3605f2789fc
# ╠═8298b4e8-e906-4912-9e2b-c7a94c531255
# ╠═db14f452-344f-41be-991e-db532a9e232a
# ╠═88d5fc4a-2437-4a39-8652-f7d0c5e1d41f
# ╠═456297e6-be6c-45cd-981a-f8ae919ee3cd
# ╟─f949ef02-a5e5-4ce1-b5e6-8908519eb792
# ╠═8639bf3f-8d29-45d8-b327-b23f612e9b1c
# ╟─852a1816-95ca-4ae9-b9fe-be476db515d0
# ╠═d9789b79-2de8-45d5-8c4f-1a48b3c7503f
# ╟─3c9253d5-8bd6-4fb2-a59f-cdbfa9fb5eb1
# ╠═c31a16cb-876d-4130-b5dd-c24a7bd81b60
# ╟─e2cdbb46-f1ea-48f6-88b1-e506216912e6
# ╠═06ea07ff-2f88-4f20-853a-10fbc8213e99
# ╠═33573ae0-8786-4866-9b69-a46af164ef8c
# ╟─adbb4c7e-88ac-4b44-a219-a1b77916f6ea
# ╠═d8343d31-38e0-4b9a-8bd2-6acd2519c6d7
# ╠═1598ab19-25dc-432f-827c-a836928e2355
# ╟─e455f3de-6b1a-4180-ad1c-d560e13ac9f0
# ╠═a1a445ce-2240-4bfe-adf7-04e271eb2662
# ╠═67286dc4-0f92-4741-b622-cfe706ef80a7
# ╠═15a74ec5-03c6-43e3-b617-88d306991911
# ╟─a2dbaa49-ad25-461a-8877-9776bea895f8
# ╠═225167be-1667-4452-b15f-ac2495c61829
# ╟─c14c14a0-2a24-4405-afd5-63a8d6c3f5d7
# ╠═4a1417db-bce0-4a8a-b70e-7d4f552fe05a
# ╟─32e65fb1-a12a-4edc-b029-70dc0ff86e76
# ╠═98f0c80a-410f-4c4d-8a86-65b52d021fde
# ╠═580a46d3-038d-4e0b-9fc6-1e7b8d8623ca
