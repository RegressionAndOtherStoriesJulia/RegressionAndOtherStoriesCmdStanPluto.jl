### A Pluto.jl notebook ###
# v0.19.36

using Markdown
using InteractiveUtils

# ╔═╡ 5084b8f0-65ac-4704-b1fc-2a9008132bd7
using Pkg

# ╔═╡ 7ea36871-e64e-43f4-8d8c-b4a197986a31
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ f71640c9-3918-475e-b32b-c85424bbcf5e
begin
	using GLM

	# Graphics related
    using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 17034ac2-d8da-40a4-a899-5c4e10877945
md"## See chapter 9 in Regression and Other Stories."

# ╔═╡ 262d5b57-4322-4e66-918f-edc0727e190e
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


# ╔═╡ 09298360-8bbe-4274-a0be-b7ad89f8f767
md" ### 9.1 Propagating uncertainty in inference using posterior simulations."

# ╔═╡ 2fb45a4e-33ad-461a-a973-54598c2154fb
hibbs = CSV.read(ros_datadir("ElectionsEconomy", "hibbs.csv"), DataFrame)

# ╔═╡ df81dc1f-2526-4682-b01f-057909b13804
hibbs_lm = lm(@formula(vote ~ growth), hibbs)

# ╔═╡ ae84cab6-c439-49b2-9028-9c2fed142833
md" ### 9.2 Prediction and uncertainty."

# ╔═╡ 391692d1-03ce-498b-83d6-66bb8f56bdac
md" ### 9.3 Prior information and Bayesian synthesis."

# ╔═╡ 32d7fdff-2e2e-485d-bab5-09d2358a446e
md"##### Prior based on a previously-fitted model using economic and political condition."

# ╔═╡ 62ee06b2-6ef9-4fb7-b194-f701250465ee
begin
	theta_hat_prior = 0.524
	se_prior = 0.041
end;

# ╔═╡ e8419e76-e251-429d-8e1f-9784dffcb78a
md"##### Survey of 400 people, of whom 190 say they will vote for the Democratic candidate."

# ╔═╡ 0acb8885-4178-4679-bf06-8fb6ff60e161
begin
	n = 400
	y = 190
end;

# ╔═╡ d8b54dc0-d091-467b-8025-2981c6342dad
md"##### Data estimate."

# ╔═╡ 6c6d2896-daef-4984-b028-04100643b9f9
theta_hat_data = y/n

# ╔═╡ 0d97580b-924d-4638-b228-0a7c4b67549f
se_data = √((y/n)*(1-y/n)/n)

# ╔═╡ a6797e8d-5d39-4bf6-981b-ed070cc28586
md"##### Bayes estimate."

# ╔═╡ aa58187a-739e-4b03-8ebe-19faef7473a1
theta_hat_bayes = (theta_hat_prior/se_prior^2 +
	theta_hat_data/se_data^2) /(1/se_prior^2 + 1/se_data^2)

# ╔═╡ 0a9b23e6-4022-433b-955c-7c84bd020bf1
se_bayes = sqrt(1/(1/se_prior^2 + 1/se_data^2))

# ╔═╡ c9572931-3dda-403d-8a67-355c352927d8
md" ### 9.4 Example of Bayesian inference: beauty and sex ratio."

# ╔═╡ 191d058b-1c2e-442e-937f-dbfcf6c03bc9
md" ###### One Stan model serves the whole chapter. Its priors are passed in as data; by default they are rstanarm's weakly informative priors. As in rstanarm, the prior for the intercept applies to the value of the line at the mean of x."

# ╔═╡ d2073d15-456e-4e26-bd53-1bdcf5a81796
stan9_prior = "
data {
	int<lower=1> N;
	vector[N] x;
	vector[N] y;
	real a_mu;               // prior for a + b * mean(x)
	real<lower=0> a_sd;
	real b_mu;
	real<lower=0> b_sd;
	real<lower=0> sigma_rate;
}
transformed data {
	real x_bar = mean(x);
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	target += normal_lpdf(a + b * x_bar | a_mu, a_sd);
	b ~ normal(b_mu, b_sd);
	sigma ~ exponential(sigma_rate);
	y ~ normal(a + b * x, sigma);
}";

# ╔═╡ 3e04368a-d9a5-4b94-ada3-80a7cb8e22c5
m9_prior = StanModel("m9_prior", stan9_prior);

# ╔═╡ 24414661-74da-432a-9eca-659d8e6eb1a1
default_priors(x, y) = (a_mu = mean(y), a_sd = 2.5std(y), b_mu = 0.0,
	b_sd = 2.5std(y) / std(x), sigma_rate = 1 / std(y))

# ╔═╡ dc0bdf5a-0d9f-433c-aa24-b5a8e6074b5f
function fit_ab(x, y; priors...)
	data = merge((N = length(x), x = x, y = y), default_priors(x, y), (; priors...))
	post = posterior_df(stan(m9_prior, Sample(); data))
	(post = post, ms = model_summary(post, [:a, :b, :sigma]))
end

# ╔═╡ 0e003dba-c7f0-4f6c-b30f-70a023aca0de
begin
	hibbs_fit = fit_ab(hibbs.growth, hibbs.vote)
	post_hibbs = hibbs_fit.post
	hibbs_fit.ms
end

# ╔═╡ 4c258b71-0ab7-41a1-9cb6-dedc315d3d01
md" ###### Median and mad sd computed directly from the draws:"

# ╔═╡ b54b4dd5-9b40-458f-b2de-19e3e1585a45
DataFrame(parameter = ["a", "b", "sigma"],
	median = [median(post_hibbs[:, p]) for p in [:a, :b, :sigma]],
	mad_sd = [mad(post_hibbs[:, p]) for p in [:a, :b, :sigma]])

# ╔═╡ 192bab7b-00b2-422d-80c7-47c125698112
let
	f = Figure(; size=default_figure_resolution)
	for (i, (p, name)) in enumerate([(:a, "intercept, a"), (:b, "slope, b")])
		d = post_hibbs[:, p]
		m, s = median(d), mad(d)
		ax = Axis(f[1, i]; title="Posterior simulations of the $(name),\nand posterior median +/- 1 and 2 std err",
			xlabel=string(p))
		hist!(ax, d; bins=30, color=:lightgrey, strokewidth=1, strokecolor=:grey)
		vlines!(ax, [m]; color=:black, linewidth=2)
		vlines!(ax, [m - s, m + s]; color=:black, linestyle=:dash)
		vlines!(ax, [m - 2s, m + 2s]; color=:black, linestyle=:dot)
	end
	f
end

# ╔═╡ 17bef52b-2742-42bd-96e4-938bf597cace
let
	x = LinRange(-0.5, 4.5, 100)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Posterior draws of the regression coefficients a, b", xlabel="a", ylabel="b")
	scatter!(post_hibbs.a, post_hibbs.b; markersize=3)
	ax = Axis(f[1, 2]; title="Data and 100 posterior draws of the line, y = a + bx",
		xlabel="Average recent growth in personal income [%]", ylabel="Incumbent party's vote share [%]")
	for i in 1:100
		lines!(x, post_hibbs.a[i] .+ post_hibbs.b[i] .* x; color=(:grey, 0.4))
	end
	scatter!(hibbs.growth, hibbs.vote; color=:black)
	f
end

# ╔═╡ a0b9df23-964b-497d-a2bc-eaa562fe0fc2
md" ###### Any function of the parameters, here a/b, is summarized from the draws:"

# ╔═╡ f98be172-2112-46fe-8c92-dda88f4d4842
let
	z = post_hibbs.a ./ post_hibbs.b
	(median = median(z), mad_sd = mad(z))
end

# ╔═╡ 3ff2c102-c704-43db-ac2f-e537a8520de6
md" ###### Three predictions for economic growth of 2%: the point prediction, the linear predictor with uncertainty, and the predictive distribution for a new election."

# ╔═╡ 2052e8ba-5e36-486c-86ed-0f6862d81849
pred_2016 = let
	(; a, b, sigma) = post_hibbs
	x_new = 2.0
	y_point = median(a) + median(b) * x_new
	y_linpred = a .+ b .* x_new
	y_pred = y_linpred .+ rand.(Normal.(0, sigma))
	(point = y_point, linpred_median = median(y_linpred), linpred_mad = mad(y_linpred),
		pred_median = median(y_pred), pred_mad = mad(y_pred), clinton_win = mean(y_pred .> 50),
		y_pred = y_pred)
end;

# ╔═╡ 80355e42-13cb-4e2b-9042-b0a7347fb008
Base.structdiff(pred_2016, NamedTuple{(:y_pred,)})

# ╔═╡ 8a8e1334-332f-458a-aa3a-46445f1857f5
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Predictive distribution of Clinton's share of the two-party vote",
		xlabel="Vote share [%]")
	hist!(ax, pred_2016.y_pred; bins=40, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	vlines!(ax, [50]; color=:darkred)
	f
end

# ╔═╡ 03b025a0-0dad-4f55-b4d5-a640e9ce186c
md" ###### Predictions for a grid of growth values from -2% to 4%:"

# ╔═╡ 102fc6c4-a2e4-4b16-98b8-72d4ac8d33a9
let
	(; a, b, sigma) = post_hibbs
	rows = map(-2.0:0.5:4.0) do x_new
		y_linpred = a .+ b .* x_new
		y_pred = y_linpred .+ rand.(Normal.(0, sigma))
		(growth = x_new, point = median(a) + median(b) * x_new,
			linpred_median = median(y_linpred), linpred_mad = mad(y_linpred),
			pred_median = median(y_pred), pred_mad = mad(y_pred))
	end
	round.(DataFrame(rows); digits=2)
end

# ╔═╡ cf750a2b-8b58-4ec2-a72b-4fe0e238cae3
md" ###### Propagating uncertainty in the predictor: growth is estimated as 2.0% with standard deviation 0.3%."

# ╔═╡ 46be8b49-667d-4142-8bd0-644456bc7cd7
let
	(; a, b, sigma) = post_hibbs
	x_new = rand(Normal(2.0, 0.3), length(a))
	y_pred = rand.(Normal.(a .+ b .* x_new, sigma))
	(pred_median = median(y_pred), pred_mad = mad(y_pred), clinton_win = mean(y_pred .> 50))
end

# ╔═╡ 147d2493-a2c9-4b5f-8484-a6d2404cffac
md" ###### Height and weight, from the earnings data."

# ╔═╡ 434f7bdd-8183-4936-9d32-a405824d1f8f
earnings = dropmissing(CSV.read(ros_datadir("Earnings", "earnings.csv"), DataFrame; missingstring="NA")[:, [:height, :weight]])

# ╔═╡ dce55650-0e9f-490b-a830-266c66786020
weight_fit_1 = fit_ab(earnings.height, earnings.weight);

# ╔═╡ cb537779-f7e6-4f6d-ac5d-e122db482ae3
weight_fit_1.ms

# ╔═╡ a157bc5f-ab40-4225-9bbc-47621d6ae6dd
md" ###### Centering height at 66 inches makes the intercept the average weight of a 66-inch-tall person:"

# ╔═╡ 6c07bd32-3185-419b-b7e7-b1d14d4a8f3e
weight_fit_2 = fit_ab(earnings.height .- 66, earnings.weight);

# ╔═╡ 63bbc30f-300d-4e7a-93e2-3c08f073d9ef
weight_fit_2.ms

# ╔═╡ ad32d651-f480-43c5-a6f0-bc298dbc37ef
md" ###### Predicting the weight of a 70-inch-tall person (c_height = 4):"

# ╔═╡ 4a254f47-72b9-459d-a8bc-753933baed5c
let
	(; a, b, sigma) = weight_fit_2.post
	y_linpred = a .+ b .* 4.0
	y_pred = y_linpred .+ rand.(Normal.(0, sigma))
	(point = median(a) + median(b) * 4.0, linpred_median = median(y_linpred), linpred_mad = mad(y_linpred),
		pred_median = median(y_pred), pred_mad = mad(y_pred))
end

# ╔═╡ 5d38e034-11b2-4bfe-92d4-feff3281dc77
md" ###### The same two standard deviations from formulas (9.1) and (9.2), using least squares:"

# ╔═╡ f81d6f69-26bb-4c67-a612-2714e820ce24
let
	x = earnings.height .- 66
	y = earnings.weight
	n = length(x)
	b̂ = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
	â = mean(y) - b̂ * mean(x)
	σ̂ = sqrt(sum((y .- (â .+ b̂ .* x)) .^ 2) / (n - 2))
	k = 1 / n + (4.0 - mean(x))^2 / sum((x .- mean(x)) .^ 2)
	(sigma_linpred = σ̂ * sqrt(k), sigma_prediction = σ̂ * sqrt(1 + k))
end

# ╔═╡ 63c3b49e-93f1-4a78-bace-e1931d50191a
bayes_combine(θ_prior, se_prior, θ_data, se_data) = (
	theta_bayes = (θ_prior / se_prior^2 + θ_data / se_data^2) / (1 / se_prior^2 + 1 / se_data^2),
	se_bayes = sqrt(1 / (1 / se_prior^2 + 1 / se_data^2)))

# ╔═╡ 3a217bd7-f400-4ee0-8122-ae89cd7583fe
let
	x = 0.35:0.001:0.65
	prior = pdf.(Normal(theta_hat_prior, se_prior), x)
	lik = pdf.(Normal(theta_hat_data, se_data), x)
	post = pdf.(Normal(theta_hat_bayes, se_bayes), x)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Likelihood and prior", xlabel="θ", yticklabelsvisible=false)
	lines!(ax, x, prior; color=:grey, label="Prior")
	lines!(ax, x, lik; color=:darkred, label="Likelihood")
	axislegend(ax; position=:rt)
	ax = Axis(f[1, 2]; title="Posterior, a compromise between likelihood and prior", xlabel="θ", yticklabelsvisible=false)
	lines!(ax, x, prior; color=:grey, label="Prior")
	lines!(ax, x, lik; color=:darkred, label="Likelihood")
	lines!(ax, x, post; color=:darkblue, linewidth=2, label="Posterior")
	axislegend(ax; position=:rt)
	f
end

# ╔═╡ b568f0e8-8a6e-47ce-8107-739aba9593e1
md" ###### With much more uncertain data (se_data = 0.075), the Bayes estimate moves toward the prior:"

# ╔═╡ 9a04f3b8-6a59-48b4-be63-65092e0422aa
bayes_combine(theta_hat_prior, se_prior, theta_hat_data, 0.075)

# ╔═╡ aed0bcee-ca21-4365-8793-821c3276ad6a
md" ###### On the percentage scale: prior 0 (se 0.25), data 8 (se 3)."

# ╔═╡ 15ec5738-8774-47ca-9b49-047f034189ec
bayes_combine(0.0, 0.25, 8.0, 3.0)

# ╔═╡ 0c41eace-3228-4f1e-b415-9ffdac409e3d
md" ###### Standard errors for a proportion from 3000 people, a difference between two groups of 1500, and a difference between groups of 300 and 2700:"

# ╔═╡ 832743dd-639d-4976-9698-440ce7df5153
(se_proportion = sqrt(0.5 * 0.5 / 3000),
	se_difference_equal = sqrt(2 * 0.5 * 0.5 / 1500),
	se_difference_300_2700 = sqrt(0.5 * 0.5 / 300 + 0.5 * 0.5 / 2700))

# ╔═╡ c9075db8-02f0-47b5-ab64-50a301dfdb93
md" ### 9.5 Uniform, weakly informative, and informative priors in regression."

# ╔═╡ 38aa5e3d-34fc-40ca-9add-60e5fbd90d92
md" ###### Uniform prior: the posterior is the likelihood."

# ╔═╡ 61d566ab-745e-4e15-95bc-1a04f484e7e7
stan9_flat = "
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

# ╔═╡ 974d82fa-c6d1-4054-af23-4fec07801d3f
post_flat = let
	m = StanModel("m9_flat", stan9_flat)
	posterior_df(stan(m, Sample(); data=(N=nrow(hibbs), x=hibbs.growth, y=hibbs.vote)))
end;

# ╔═╡ de212186-3f2c-409d-88ba-78afc1b0a94a
model_summary(post_flat, [:a, :b, :sigma])

# ╔═╡ 618fe5cf-768b-44bd-9ca9-4f8b65968ed4
let
	â, b̂ = coef(hibbs_lm)
	V = vcov(hibbs_lm)
	σ̂ = sqrt(deviance(hibbs_lm) / dof_residual(hibbs_lm))
	ll(a, b) = sum(logpdf.(Normal.(a .+ b .* hibbs.growth, σ̂), hibbs.vote))
	a_grid = LinRange(40, 52, 80)
	b_grid = LinRange(0, 6, 80)
	L = [ll(a, b) for a in a_grid, b in b_grid]
	f = Figure(; size=(1200, 450))
	ax = Axis3(f[1, 1]; title="likelihood, p(y | a, b)", xlabel="a", ylabel="b", zlabel="")
	surface!(ax, a_grid, b_grid, exp.(L .- maximum(L)))
	ax = Axis(f[1, 2]; title="(â, b̂) and covariance matrix", xlabel="a", ylabel="b")
	limits!(ax, 40, 52, 0, 6)
	lines!(ax, getellipsepoints([â, b̂], V, 0.68)...; color=:black)
	scatter!(ax, [â], [b̂]; color=:black)
	ax = Axis(f[1, 3]; title="4000 posterior draws of (a, b)", xlabel="a", ylabel="b")
	limits!(ax, 40, 52, 0, 6)
	scatter!(ax, post_flat.a, post_flat.b; markersize=2, color=:black)
	f
end

# ╔═╡ b0da1815-7e3d-4eab-a5da-200931558c1e
md" ###### Default prior, as used for the fits above; written out explicitly:"

# ╔═╡ 56e1cca3-89cf-4207-ba4c-1c2b6ccebc45
default_priors(hibbs.growth, hibbs.vote)

# ╔═╡ 8f91e287-afe9-4f13-bdda-5a5d68d0f49f
md" ###### Weakly informative prior based on subject-matter knowledge: a + b x̄ ~ normal(50, 10), b ~ normal(5, 5)."

# ╔═╡ 8f6d0a67-a8be-4782-a061-f1d001778330
fit_ab(hibbs.growth, hibbs.vote; a_mu=50.0, a_sd=10.0, b_mu=5.0, b_sd=5.0).ms

# ╔═╡ 6149baff-2675-4595-8dfc-50119435b7bc
md" ###### Example where an informative prior makes a difference: beauty and sex ratio."

# ╔═╡ 40618b64-2aa2-4a92-a798-a7a71e0385a1
sexratio = DataFrame(x = -2:2, y = [50, 44, 50, 47, 56])

# ╔═╡ db3d0d04-1b2f-4e45-844e-a1d89f41c933
sexratio_lm = lm(@formula(y ~ x), sexratio)

# ╔═╡ 6ea09eff-3753-428a-aa18-7324fd9478ab
let
	â, b̂ = coef(sexratio_lm)
	b_se = stderror(sexratio_lm)[2]
	x = LinRange(-2.2, 2.2, 100)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Data on beauty and sex ratio", xlabel="Attractiveness of parent",
		ylabel="Percentage of girl babies")
	ylims!(ax, 42, 58)
	scatter!(ax, sexratio.x, sexratio.y; color=:black)
	ax = Axis(f[1, 2]; title="Data and least-squares regression line", xlabel="Attractiveness of parent",
		ylabel="Percentage of girl babies")
	ylims!(ax, 42, 58)
	scatter!(ax, sexratio.x, sexratio.y; color=:black)
	lines!(ax, x, â .+ b̂ .* x)
	text!(ax, 0.3, 45; text="y = $(round(â; digits=1)) + $(round(b̂; digits=1)) x\n(Std err of slope is $(round(b_se; digits=1)))")
	f
end

# ╔═╡ c63fedaa-93f7-41c4-9e15-afa4d5c583cf
sexratio_default = fit_ab(sexratio.x, sexratio.y);

# ╔═╡ 1cae0e4a-4b89-454f-a7e5-f28113d8a91d
sexratio_default.ms

# ╔═╡ 878f151a-d2aa-4805-81a8-667fb519c4ca
md" ###### Informative prior: a + b x̄ ~ normal(48.8, 0.5), b ~ normal(0, 0.2)."

# ╔═╡ 945e569a-f62f-43e5-b78d-34d9d8392be9
sexratio_informative = fit_ab(sexratio.x, sexratio.y; a_mu=48.8, a_sd=0.5, b_mu=0.0, b_sd=0.2);

# ╔═╡ 8fe46183-d506-4fd7-9bc0-e17774de9663
sexratio_informative.ms

# ╔═╡ 67c8d2bf-3700-447a-baec-155ee657a2e2
let
	x = LinRange(-2.2, 2.2, 100)
	â, b̂ = coef(sexratio_lm)
	f = Figure(; size=(1000, 800))
	for (row, (fit, prior, line_title)) in enumerate([
			(sexratio_default, "default prior", "Least-squares regression line and\nposterior uncertainty given default prior"),
			(sexratio_informative, "informative prior", "Bayes estimated regression line and\nposterior uncertainty given informative prior")])
		post = fit.post
		ax = Axis(f[row, 1]; title="Posterior simulations under $(prior)", xlabel="Intercept, a", ylabel="Slope, b")
		limits!(ax, 40, 58, -6, 6)
		scatter!(ax, post.a[1:100], post.b[1:100]; color=:black, markersize=5)
		ax = Axis(f[row, 2]; title=line_title, xlabel="Attractiveness of parent", ylabel="Percentage of girl babies")
		ylims!(ax, 42, 58)
		for i in 1:100
			lines!(ax, x, post.a[i] .+ post.b[i] .* x; color=(:grey, 0.4))
		end
		center = row == 1 ? (â, b̂) : (median(post.a), median(post.b))
		lines!(ax, x, center[1] .+ center[2] .* x; color=:black, linewidth=2)
		scatter!(ax, sexratio.x, sexratio.y; color=:black)
	end
	f
end

# ╔═╡ Cell order:
# ╟─17034ac2-d8da-40a4-a899-5c4e10877945
# ╠═262d5b57-4322-4e66-918f-edc0727e190e
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═7ea36871-e64e-43f4-8d8c-b4a197986a31
# ╠═f71640c9-3918-475e-b32b-c85424bbcf5e
# ╟─09298360-8bbe-4274-a0be-b7ad89f8f767
# ╠═2fb45a4e-33ad-461a-a973-54598c2154fb
# ╠═df81dc1f-2526-4682-b01f-057909b13804
# ╟─191d058b-1c2e-442e-937f-dbfcf6c03bc9
# ╠═d2073d15-456e-4e26-bd53-1bdcf5a81796
# ╠═3e04368a-d9a5-4b94-ada3-80a7cb8e22c5
# ╠═24414661-74da-432a-9eca-659d8e6eb1a1
# ╠═dc0bdf5a-0d9f-433c-aa24-b5a8e6074b5f
# ╠═0e003dba-c7f0-4f6c-b30f-70a023aca0de
# ╟─4c258b71-0ab7-41a1-9cb6-dedc315d3d01
# ╠═b54b4dd5-9b40-458f-b2de-19e3e1585a45
# ╠═192bab7b-00b2-422d-80c7-47c125698112
# ╠═17bef52b-2742-42bd-96e4-938bf597cace
# ╟─a0b9df23-964b-497d-a2bc-eaa562fe0fc2
# ╠═f98be172-2112-46fe-8c92-dda88f4d4842
# ╟─ae84cab6-c439-49b2-9028-9c2fed142833
# ╟─3ff2c102-c704-43db-ac2f-e537a8520de6
# ╠═2052e8ba-5e36-486c-86ed-0f6862d81849
# ╠═80355e42-13cb-4e2b-9042-b0a7347fb008
# ╠═8a8e1334-332f-458a-aa3a-46445f1857f5
# ╟─03b025a0-0dad-4f55-b4d5-a640e9ce186c
# ╠═102fc6c4-a2e4-4b16-98b8-72d4ac8d33a9
# ╟─cf750a2b-8b58-4ec2-a72b-4fe0e238cae3
# ╠═46be8b49-667d-4142-8bd0-644456bc7cd7
# ╟─147d2493-a2c9-4b5f-8484-a6d2404cffac
# ╠═434f7bdd-8183-4936-9d32-a405824d1f8f
# ╠═dce55650-0e9f-490b-a830-266c66786020
# ╠═cb537779-f7e6-4f6d-ac5d-e122db482ae3
# ╟─a157bc5f-ab40-4225-9bbc-47621d6ae6dd
# ╠═6c07bd32-3185-419b-b7e7-b1d14d4a8f3e
# ╠═63bbc30f-300d-4e7a-93e2-3c08f073d9ef
# ╟─ad32d651-f480-43c5-a6f0-bc298dbc37ef
# ╠═4a254f47-72b9-459d-a8bc-753933baed5c
# ╟─5d38e034-11b2-4bfe-92d4-feff3281dc77
# ╠═f81d6f69-26bb-4c67-a612-2714e820ce24
# ╟─391692d1-03ce-498b-83d6-66bb8f56bdac
# ╟─32d7fdff-2e2e-485d-bab5-09d2358a446e
# ╠═62ee06b2-6ef9-4fb7-b194-f701250465ee
# ╟─e8419e76-e251-429d-8e1f-9784dffcb78a
# ╠═0acb8885-4178-4679-bf06-8fb6ff60e161
# ╟─d8b54dc0-d091-467b-8025-2981c6342dad
# ╠═6c6d2896-daef-4984-b028-04100643b9f9
# ╠═0d97580b-924d-4638-b228-0a7c4b67549f
# ╟─a6797e8d-5d39-4bf6-981b-ed070cc28586
# ╠═aa58187a-739e-4b03-8ebe-19faef7473a1
# ╠═0a9b23e6-4022-433b-955c-7c84bd020bf1
# ╠═63c3b49e-93f1-4a78-bace-e1931d50191a
# ╠═3a217bd7-f400-4ee0-8122-ae89cd7583fe
# ╟─b568f0e8-8a6e-47ce-8107-739aba9593e1
# ╠═9a04f3b8-6a59-48b4-be63-65092e0422aa
# ╟─c9572931-3dda-403d-8a67-355c352927d8
# ╟─aed0bcee-ca21-4365-8793-821c3276ad6a
# ╠═15ec5738-8774-47ca-9b49-047f034189ec
# ╟─0c41eace-3228-4f1e-b415-9ffdac409e3d
# ╠═832743dd-639d-4976-9698-440ce7df5153
# ╟─c9075db8-02f0-47b5-ab64-50a301dfdb93
# ╟─38aa5e3d-34fc-40ca-9add-60e5fbd90d92
# ╠═61d566ab-745e-4e15-95bc-1a04f484e7e7
# ╠═974d82fa-c6d1-4054-af23-4fec07801d3f
# ╠═de212186-3f2c-409d-88ba-78afc1b0a94a
# ╠═618fe5cf-768b-44bd-9ca9-4f8b65968ed4
# ╟─b0da1815-7e3d-4eab-a5da-200931558c1e
# ╠═56e1cca3-89cf-4207-ba4c-1c2b6ccebc45
# ╟─8f91e287-afe9-4f13-bdda-5a5d68d0f49f
# ╠═8f6d0a67-a8be-4782-a061-f1d001778330
# ╟─6149baff-2675-4595-8dfc-50119435b7bc
# ╠═40618b64-2aa2-4a92-a798-a7a71e0385a1
# ╠═db3d0d04-1b2f-4e45-844e-a1d89f41c933
# ╠═6ea09eff-3753-428a-aa18-7324fd9478ab
# ╠═c63fedaa-93f7-41c4-9e15-afa4d5c583cf
# ╠═1cae0e4a-4b89-454f-a7e5-f28113d8a91d
# ╟─878f151a-d2aa-4805-81a8-667fb519c4ca
# ╠═945e569a-f62f-43e5-b78d-34d9d8392be9
# ╠═8fe46183-d506-4fd7-9bc0-e17774de9663
# ╠═67c8d2bf-3700-447a-baec-155ee657a2e2
