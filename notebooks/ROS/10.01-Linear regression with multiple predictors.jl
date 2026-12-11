### A Pluto.jl notebook ###
# v0.19.10

using Markdown
using InteractiveUtils

# ╔═╡ da0eb04e-9930-4f49-809b-3ba5fe16a59c
using Pkg

# ╔═╡ 62b619ed-6863-4bd5-a6ba-493ef36b6c09
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ d7992c39-0617-42b5-b977-f04260d2bd03
begin
	# Graphics related
    using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ f90c8b82-a52d-45a4-86eb-d2c7eb905692
md"## See chapter 10 in Regression and Other Stories.

###### This notebook covers sections 10.1 to 10.5. Notebook 10.02 covers sections 10.6 to 10.9."

# ╔═╡ 2daed834-e53d-4530-98bd-e80b5b99162f
md" ###### Widen the notebook."

# ╔═╡ d1c76cd1-2537-470e-a9d5-ebaa5b9dec7e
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


# ╔═╡ dfe95bfa-507a-4831-b3b5-f26b1d537112
kidiq = CSV.read(ros_datadir("KidIQ", "kidiq.csv"), DataFrame)

# ╔═╡ bdd36df5-10d7-4fe1-a47e-2d86810a8e52
md" ###### All fits in this notebook use one Stan model for linear regression with rstanarm's default weakly informative priors, so the results can be compared with the book's `stan_glm` output."

# ╔═╡ 50534811-eeb5-451f-8a9b-6dec6c3846a3
stan10_lm = "
data {
	int<lower=1> N;
	int<lower=1> K;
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

# ╔═╡ eeaadcb3-3fef-4626-a232-1dc79de27b76
m10_lm = StanModel("m10_lm", stan10_lm);

# ╔═╡ 43cb43f6-cd50-479a-9a3e-a883ed8d8032
function fit_lm(df, y::Symbol, xs::Vector{Symbol})
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m10_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y]))))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars))
end

# ╔═╡ 3cab7f8a-d65c-4930-980e-cb10026ba2dc
md" ### 10.1 Adding predictors to a model."

# ╔═╡ 10d375eb-0280-402c-ba4a-410cc0226d8f
md" ###### A binary predictor: did the mother complete high school?"

# ╔═╡ a53a8876-a6f7-4e4b-b021-04093badbfd0
kid_fit_1 = fit_lm(kidiq, :kid_score, [:mom_hs]);

# ╔═╡ 94c19060-479a-4548-b9c8-07bbd1698e3b
kid_fit_1.ms

# ╔═╡ 37a8b4a7-ecf0-4627-8191-871a156dde19
let
	a = summary_value(kid_fit_1.ms, "Intercept", :median)
	b = summary_value(kid_fit_1.ms, "mom_hs", :median)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Mother completed high school", ylabel="Child test score", xticks=[0, 1])
	scatter!(ax, kidiq.mom_hs .+ rand(Uniform(-0.05, 0.05), nrow(kidiq)), kidiq.kid_score; markersize=4, color=:black)
	lines!(ax, [0, 1], [a, a + b]; color=:darkred, linewidth=2)
	f
end

# ╔═╡ a9a80781-79a6-4237-8f8e-afd93821d155
md" ###### The regression line goes through the mean of each group:"

# ╔═╡ ad1efc8b-957f-4e91-872d-08510d5b0726
combine(groupby(kidiq, :mom_hs), :kid_score => mean => :mean_kid_score)

# ╔═╡ 3360f0e3-7db1-4ab5-99a5-1bf452759054
md" ###### A single continuous predictor: the mother's IQ."

# ╔═╡ 8d2c117d-8ecd-4d37-b455-73c5c429235c
kid_fit_2 = fit_lm(kidiq, :kid_score, [:mom_iq]);

# ╔═╡ 279d6588-1003-4e98-8d9f-7af53e523034
kid_fit_2.ms

# ╔═╡ a5338f02-7a0e-48eb-924f-0c2631f9b0e0
let
	a = summary_value(kid_fit_2.ms, "Intercept", :median)
	b = summary_value(kid_fit_2.ms, "mom_iq", :median)
	x = LinRange(70, 140, 100)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Mother IQ score", ylabel="Child test score")
	scatter!(ax, kidiq.mom_iq, kidiq.kid_score; markersize=4, color=:black)
	lines!(ax, x, a .+ b .* x; color=:darkred, linewidth=2)
	f
end

# ╔═╡ 7f7de566-8ac0-4431-aec1-09852d50ad64
md" ###### Both predictors:"

# ╔═╡ bf704232-4ea8-417c-bf54-2e9faa148e5e
kid_fit_3 = fit_lm(kidiq, :kid_score, [:mom_hs, :mom_iq]);

# ╔═╡ 60203595-cc53-4290-9930-1966bf4c2517
kid_fit_3.ms

# ╔═╡ f819ab9f-2fdf-485e-9d01-c265ad057bf2
let
	a, b, c = [summary_value(kid_fit_3.ms, p, :median) for p in ["Intercept", "mom_hs", "mom_iq"]]
	x = LinRange(70, 140, 100)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Mother IQ score", ylabel="Child test score")
	hs = kidiq.mom_hs .== 1
	scatter!(ax, kidiq.mom_iq[hs], kidiq.kid_score[hs]; markersize=5, color=:grey70, label="Mother completed high school")
	scatter!(ax, kidiq.mom_iq[.!hs], kidiq.kid_score[.!hs]; markersize=5, color=:black, label="Mother did not complete high school")
	lines!(ax, x, a .+ b .+ c .* x; color=:grey50, linewidth=2)
	lines!(ax, x, a .+ c .* x; color=:black, linewidth=2)
	axislegend(ax; position=:rb)
	f
end

# ╔═╡ d436d480-898e-457d-81c6-6cd889af7cb9
md" ### 10.2 Interpreting regression coefficients.

###### A coefficient compares two children who differ by one unit in that predictor and are equal in the others. It is a comparison between children, not a change within a child."

# ╔═╡ 2408b910-e21b-4e2f-a5dd-1cc6ec89599c
md" ### 10.3 Interactions."

# ╔═╡ d4a2ab23-89da-41c7-ad17-fc980e718ca7
kidiq_int = transform(kidiq, [:mom_hs, :mom_iq] => ByRow(*) => :mom_hs_mom_iq);

# ╔═╡ 33a87f5a-7753-47bc-bb81-ec4142a7d1f8
kid_fit_4 = fit_lm(kidiq_int, :kid_score, [:mom_hs, :mom_iq, :mom_hs_mom_iq]);

# ╔═╡ 5883818a-2fab-4404-ab98-0827647066b5
kid_fit_4.ms

# ╔═╡ fd7e071c-d426-4972-bf5d-db4fc91043a8
md" ###### The separate lines for the two groups:"

# ╔═╡ 47daec46-a4ea-481d-834d-79745fc07026
let
	a, b, c, d = [summary_value(kid_fit_4.ms, p, :median) for p in ["Intercept", "mom_hs", "mom_iq", "mom_hs_mom_iq"]]
	(no_high_school = (intercept = a, slope = c), high_school = (intercept = a + b, slope = c + d))
end

# ╔═╡ 9ddbe6c2-ae77-4c13-906d-efe058acdd9e
let
	a, b, c, d = [summary_value(kid_fit_4.ms, p, :median) for p in ["Intercept", "mom_hs", "mom_iq", "mom_hs_mom_iq"]]
	hs = kidiq.mom_hs .== 1
	f = Figure(; size=default_figure_resolution)
	for (i, (xr, lims)) in enumerate([(LinRange(70, 140, 100), nothing), (LinRange(0, 150, 100), (0, 150, -20, 145))])
		ax = Axis(f[1, i]; xlabel="Mother IQ score", ylabel="Child test score")
		isnothing(lims) || limits!(ax, lims...)
		scatter!(ax, kidiq.mom_iq[hs], kidiq.kid_score[hs]; markersize=5, color=:grey70)
		scatter!(ax, kidiq.mom_iq[.!hs], kidiq.kid_score[.!hs]; markersize=5, color=:black)
		lines!(ax, xr, (a + b) .+ (c + d) .* xr; color=:grey50, linewidth=2)
		lines!(ax, xr, a .+ c .* xr; color=:black, linewidth=2)
	end
	f
end

# ╔═╡ 391053c7-57ae-488a-b3d5-d91e326ba43c
md" ### 10.4 Indicator variables."

# ╔═╡ 5054de8b-9fb7-4a12-bd68-337bd84b0277
earnings = let
	df = CSV.read(ros_datadir("Earnings", "earnings.csv"), DataFrame; missingstring="NA")
	df = dropmissing(df[:, [:height, :weight, :male, :ethnicity]])
	df.c_height = df.height .- 66
	for eth in ["Black", "Hispanic", "Other", "White"]
		df[!, Symbol("eth_" * eth)] = Float64.(df.ethnicity .== eth)
	end
	df
end

# ╔═╡ 06c72ffe-3055-4ce7-a365-ff0518f995fc
e_fit_1 = fit_lm(earnings, :weight, [:height]);

# ╔═╡ 951235fd-4db4-4dfd-a7b6-78f5bab765a2
e_fit_1.ms

# ╔═╡ 08338fed-df7a-41ee-9bad-47b4d4a3cb23
md" ###### Predicted weight for a 66-inch-tall person, from the point estimates and from posterior predictive draws:"

# ╔═╡ 767bf71d-3cb5-4b2e-b4b1-f618db31bed8
let
	(; Intercept, height, sigma) = e_fit_1.post
	pred = Intercept .+ height .* 66 .+ rand.(Normal.(0, sigma))
	(point = median(Intercept) + median(height) * 66, pred_mean = mean(pred), pred_sd = std(pred))
end

# ╔═╡ 1770ee3c-1b16-4152-b43a-ad4a55b56e3b
md" ###### Centering height at 66 inches:"

# ╔═╡ 8795e296-3d56-4a2f-9847-8b23c69d94c2
e_fit_2 = fit_lm(earnings, :weight, [:c_height]);

# ╔═╡ 6a365073-1239-4f77-9006-4cbc6bec18dc
e_fit_2.ms

# ╔═╡ 47553af3-78fd-4726-9db0-55f7c000ca7f
md" ###### Adding an indicator for sex:"

# ╔═╡ 10548a80-372a-453e-99f0-6d1f14a12f0a
e_fit_3 = fit_lm(earnings, :weight, [:c_height, :male]);

# ╔═╡ c0300148-4ad7-4407-8243-967528fdaaf5
e_fit_3.ms

# ╔═╡ 8a76a63f-2cc5-4a40-98d2-69f7fb6db2db
md" ###### Predicted weight for a 70-inch-tall woman and man (c_height = 4):"

# ╔═╡ 87c4064a-9419-4a04-af44-f4e743a41516
let
	(; Intercept, c_height, male, sigma) = e_fit_3.post
	pred(m) = Intercept .+ c_height .* 4.0 .+ male .* m .+ rand.(Normal.(0, sigma))
	(woman_mean = mean(pred(0)), woman_sd = std(pred(0)), man_mean = mean(pred(1)), man_sd = std(pred(1)))
end

# ╔═╡ f4b199c0-041f-427a-aa3e-d06e0c11cde5
md" ###### A categorical predictor with four levels:"

# ╔═╡ 4cbb1a39-e296-4537-ac24-df9810574383
combine(groupby(earnings, :ethnicity), nrow => :count)

# ╔═╡ d755ba19-a751-45c9-898c-42847c67c8cf
md" ###### Black as the baseline (indicators for the other three groups):"

# ╔═╡ 61792083-7fc2-4eba-b0c8-071179ed0a69
e_fit_4 = fit_lm(earnings, :weight, [:c_height, :male, :eth_Hispanic, :eth_Other, :eth_White]);

# ╔═╡ fa70c9a7-df6b-4e72-a31b-22b073608f79
e_fit_4.ms

# ╔═╡ e7c0aaa3-fdeb-4b4d-9ace-2b19f22d31b8
md" ###### White as the baseline: the intercept and the ethnicity coefficients shift by the White coefficient above; height and sex do not change."

# ╔═╡ a0a51b5f-9708-4184-9002-3a419db5caf7
e_fit_5 = fit_lm(earnings, :weight, [:c_height, :male, :eth_Black, :eth_Hispanic, :eth_Other]);

# ╔═╡ 58a9f361-24b5-4ad0-8fdd-6976c8224330
e_fit_5.ms

# ╔═╡ 29fd5087-3cf0-4835-9cab-3fcbc312eef1
md" ### 10.5 Formulating paired or blocked designs as a regression problem.

###### A comparison of treatment and control is a regression on a treatment indicator. With pairs or blocks, add an indicator for each pair or block (all but one); the coefficient of the treatment indicator then estimates the treatment effect, close to the average of the within-pair differences. The book gives no data for this section."

# ╔═╡ Cell order:
# ╟─f90c8b82-a52d-45a4-86eb-d2c7eb905692
# ╟─2daed834-e53d-4530-98bd-e80b5b99162f
# ╠═d1c76cd1-2537-470e-a9d5-ebaa5b9dec7e
# ╠═da0eb04e-9930-4f49-809b-3ba5fe16a59c
# ╠═62b619ed-6863-4bd5-a6ba-493ef36b6c09
# ╠═d7992c39-0617-42b5-b977-f04260d2bd03
# ╠═dfe95bfa-507a-4831-b3b5-f26b1d537112
# ╟─bdd36df5-10d7-4fe1-a47e-2d86810a8e52
# ╠═50534811-eeb5-451f-8a9b-6dec6c3846a3
# ╠═eeaadcb3-3fef-4626-a232-1dc79de27b76
# ╠═43cb43f6-cd50-479a-9a3e-a883ed8d8032
# ╟─3cab7f8a-d65c-4930-980e-cb10026ba2dc
# ╟─10d375eb-0280-402c-ba4a-410cc0226d8f
# ╠═a53a8876-a6f7-4e4b-b021-04093badbfd0
# ╠═94c19060-479a-4548-b9c8-07bbd1698e3b
# ╠═37a8b4a7-ecf0-4627-8191-871a156dde19
# ╟─a9a80781-79a6-4237-8f8e-afd93821d155
# ╠═ad1efc8b-957f-4e91-872d-08510d5b0726
# ╟─3360f0e3-7db1-4ab5-99a5-1bf452759054
# ╠═8d2c117d-8ecd-4d37-b455-73c5c429235c
# ╠═279d6588-1003-4e98-8d9f-7af53e523034
# ╠═a5338f02-7a0e-48eb-924f-0c2631f9b0e0
# ╟─7f7de566-8ac0-4431-aec1-09852d50ad64
# ╠═bf704232-4ea8-417c-bf54-2e9faa148e5e
# ╠═60203595-cc53-4290-9930-1966bf4c2517
# ╠═f819ab9f-2fdf-485e-9d01-c265ad057bf2
# ╟─d436d480-898e-457d-81c6-6cd889af7cb9
# ╟─2408b910-e21b-4e2f-a5dd-1cc6ec89599c
# ╠═d4a2ab23-89da-41c7-ad17-fc980e718ca7
# ╠═33a87f5a-7753-47bc-bb81-ec4142a7d1f8
# ╠═5883818a-2fab-4404-ab98-0827647066b5
# ╟─fd7e071c-d426-4972-bf5d-db4fc91043a8
# ╠═47daec46-a4ea-481d-834d-79745fc07026
# ╠═9ddbe6c2-ae77-4c13-906d-efe058acdd9e
# ╟─391053c7-57ae-488a-b3d5-d91e326ba43c
# ╠═5054de8b-9fb7-4a12-bd68-337bd84b0277
# ╠═06c72ffe-3055-4ce7-a365-ff0518f995fc
# ╠═951235fd-4db4-4dfd-a7b6-78f5bab765a2
# ╟─08338fed-df7a-41ee-9bad-47b4d4a3cb23
# ╠═767bf71d-3cb5-4b2e-b4b1-f618db31bed8
# ╟─1770ee3c-1b16-4152-b43a-ad4a55b56e3b
# ╠═8795e296-3d56-4a2f-9847-8b23c69d94c2
# ╠═6a365073-1239-4f77-9006-4cbc6bec18dc
# ╟─47553af3-78fd-4726-9db0-55f7c000ca7f
# ╠═10548a80-372a-453e-99f0-6d1f14a12f0a
# ╠═c0300148-4ad7-4407-8243-967528fdaaf5
# ╟─8a76a63f-2cc5-4a40-98d2-69f7fb6db2db
# ╠═87c4064a-9419-4a04-af44-f4e743a41516
# ╟─f4b199c0-041f-427a-aa3e-d06e0c11cde5
# ╠═4cbb1a39-e296-4537-ac24-df9810574383
# ╟─d755ba19-a751-45c9-898c-42847c67c8cf
# ╠═61792083-7fc2-4eba-b0c8-071179ed0a69
# ╠═fa70c9a7-df6b-4e72-a31b-22b073608f79
# ╟─e7c0aaa3-fdeb-4b4d-9ace-2b19f22d31b8
# ╠═a0a51b5f-9708-4184-9002-3a419db5caf7
# ╠═58a9f361-24b5-4ad0-8fdd-6976c8224330
# ╟─29fd5087-3cf0-4835-9cab-3fcbc312eef1
