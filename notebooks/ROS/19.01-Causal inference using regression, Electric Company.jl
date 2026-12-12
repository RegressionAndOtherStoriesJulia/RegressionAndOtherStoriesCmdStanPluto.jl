### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cb03bf2d-0d32-4de0-bd5d-c2f8533c5387
using Pkg

# ╔═╡ 809f1811-ac79-4a47-9536-d5f574802ef2
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 19870ef0-8cd6-4223-8342-57957666b4d0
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

# ╔═╡ c0bab553-2f40-46b1-939f-f2846dc6aa6f
md"## See chapter 19 in Regression and Other Stories.

###### This notebook covers sections 19.1 to 19.4, the Electric Company experiment. Notebook 19.02 covers sections 19.5 to 19.7."

# ╔═╡ a593bb6d-cc40-4327-9df6-75c3b9cb49a4
md" ###### Widen the notebook."

# ╔═╡ 0ac9fd3c-9eed-431d-9677-0de08b888042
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

# ╔═╡ 9ce9cd19-a15c-4d5e-bacd-6742995dfdc5
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ ae21d868-a5e6-4496-95dc-6a3b7c092320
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

# ╔═╡ 3d083151-3257-4707-8526-2f3433b78f06
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ ed6c46e2-98b0-4942-8e07-12cf1342fcc2
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ 508384da-1365-4b6f-9ca4-4eb7e5b9028f
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ f1e78cab-ca39-4d52-87c6-03db5f4e968f
md" ### 19.2 Example: the effect of showing children an educational television show.

###### Around 1970, 192 elementary school classes in grades 1 to 4 took part. In each school the two poorest reading classes of a grade formed a pair, and one was randomly chosen to watch The Electric Company. The data are average reading test scores per class, before and after the school year."

# ╔═╡ bcf43940-6f96-428e-ae30-da7c9d448b09
electric = let
	df = CSV.read(ros_datadir("ElectricCompany", "electric.csv"), DataFrame)
	df.treatment_pre_test = df.treatment .* df.pre_test
	df.gain = df.post_test .- df.pre_test
	df
end;

# ╔═╡ fa3aba34-3674-4917-8008-772cef3c4f01
(classes = nrow(electric), pairs = length(unique(electric.pair_id)))

# ╔═╡ 776020a0-d5d0-4f7e-bdbf-1c187419b13e
md" ###### Figure 19.2: post-test scores by grade, control and treated classes, with their mean and standard deviation."

# ╔═╡ 69e0cc6e-2401-41e4-8c58-84a821ae9c87
let
	f = Figure(; size=(800, 800))
	for g in 1:4, (j, t) in enumerate((0, 1))
		y = electric.post_test[(electric.grade .== g) .& (electric.treatment .== t)]
		ax = Axis(f[g, j]; title = g == 1 ? (t == 0 ? "Test scores in control classes" : "Test scores in treated classes") : "",
			ylabel = j == 1 ? "Grade $g" : "", yticksvisible=false, yticklabelsvisible=false)
		hist!(ax, y; bins=0:5:125, color=:lightgrey, strokewidth=1, strokecolor=:grey)
		xlims!(ax, 0, 125)
		text!(ax, 5, 0; text="mean = $(round(Int, mean(y)))\nsd = $(round(Int, std(y)))", align=(:left, :bottom))
	end
	f
end

# ╔═╡ b9bd0c10-264a-460d-9706-482686791433
md" ###### Figure 19.3: the same data arranged to compare control and treated classes within each grade; the vertical lines are the averages."

# ╔═╡ fbad13cf-42c7-412b-9afd-aef98fb3e774
let
	f = Figure(; size=(1200, 400))
	lims = extrema(electric.post_test)
	for g in 1:4, (i, t) in enumerate((0, 1))
		y = electric.post_test[(electric.grade .== g) .& (electric.treatment .== t)]
		ax = Axis(f[i, g]; title = i == 1 ? "Grade $g" : "", ylabel = g == 1 ? (t == 0 ? "Control\nclasses" : "Treated\nclasses") : "",
			yticksvisible=false, yticklabelsvisible=false)
		hist!(ax, y; bins=range(lims...; length=21), color=:lightgrey, strokewidth=1, strokecolor=:grey)
		vlines!(ax, [mean(y)]; color=:black, linewidth=2)
		xlims!(ax, lims...)
	end
	f
end

# ╔═╡ a2e271a7-a1e1-4042-b62c-00abc93380a1
md" ###### The simple difference estimate: the regression of post-test on the treatment indicator, appropriate for a completely randomized experiment with no pre-treatment information (book: 5.7, se 2.5):"

# ╔═╡ 170890dc-b932-4fe1-8768-39bbd102cdde
fit_0 = fit_lm(electric, :post_test, [:treatment]; seed=1);

# ╔═╡ b7f83557-a1ed-40cb-a4f6-f49279cd58fb
fit_0.ms

# ╔═╡ 5f1477d5-171c-49c1-9ebb-b34a50688e38
md" ###### Separate regressions within each grade, on the treatment indicator alone (`fit_1`) and also adjusting for the pre-test (`fit_2`, section 19.3). The analysis treats the assignment as completely randomized within grade, ignoring the pairing."

# ╔═╡ 0c7ec15a-4187-4c11-b991-ec48a84c0e8b
grades = [electric[electric.grade .== g, :] for g in 1:4];

# ╔═╡ 6700ae4c-fc32-4b97-a8a4-6d04257f16bb
fit_1 = [fit_lm(grades[g], :post_test, [:treatment]; seed=10 + g) for g in 1:4];

# ╔═╡ 1244ace4-ed8f-47be-a620-d745c7a9370d
fit_2 = [fit_lm(grades[g], :post_test, [:treatment, :pre_test]; seed=20 + g) for g in 1:4];

# ╔═╡ 4899f9f9-03d0-4553-8a6f-e589f9e0a33b
effects = DataFrame(grade = 1:4,
	effect_1 = [median(f.post.treatment) for f in fit_1], se_1 = [mad(f.post.treatment) for f in fit_1],
	effect_2 = [median(f.post.treatment) for f in fit_2], se_2 = [mad(f.post.treatment) for f in fit_2]);

# ╔═╡ 52ef4d58-624a-4897-8565-dda494d4d8ca
DataFrame(grade = effects.grade, effect_1 = round.(effects.effect_1; digits=1), se_1 = round.(effects.se_1; digits=1),
	effect_2 = round.(effects.effect_2; digits=1), se_2 = round.(effects.se_2; digits=1))

# ╔═╡ a5e4a336-d08a-47fd-92db-68a59f46e1eb
md" ###### Figure 19.4: estimates with 50% and 95% intervals for the effect of watching The Electric Company, (a) from the regression on treatment alone, (b) also adjusting for pre-test."

# ╔═╡ 84d43160-554f-45e9-ab27-881ad789f5f0
let
	f = Figure(; size=(900, 300))
	for (j, (fits, t)) in enumerate(((fit_1, "Regression on treatment indicator"), (fit_2, "Regression on treatment indicator,\ncontrolling for pre-test")))
		ax = Axis(f[1, j]; title=t, yticks=(1:4, ["Grade $g" for g in 4:-1:1]))
		for g in 1:4
			θ = fits[g].post.treatment
			yy = 5 - g
			lines!(ax, [quantile(θ, 0.025), quantile(θ, 0.975)], [yy, yy]; color=:black, linewidth=1)
			lines!(ax, [quantile(θ, 0.25), quantile(θ, 0.75)], [yy, yy]; color=:black, linewidth=4)
			scatter!(ax, [median(θ)], [yy]; color=:black, markersize=10)
		end
		vlines!(ax, [0]; color=:grey, linestyle=:dash)
		xlims!(ax, -5, 17)
	end
	f
end

# ╔═╡ 6e660521-1a97-481c-a51a-566793efd4cc
md" ### 19.3 Including pre-treatment predictors.

###### Figure 19.5: pre-test against post-test; treated classes are open circles, controls dots. The solid (treated) and dotted (control) lines are the parallel lines of `fit_2`. Grade 1 took a shorter pre-test, so its pre-test scores are low."

# ╔═╡ bbd298c5-16de-4880-8fd9-9fb4d258b68a
function prepost_plot(fits; interaction=false)
	f = Figure(; size=(1200, 330))
	for g in 1:4
		d = grades[g]
		ax = Axis(f[1, g]; title="grade $g", xlabel="pre-test, xᵢ", ylabel = g == 1 ? "post-test, yᵢ" : "")
		scatter!(ax, d.pre_test[d.treatment .== 0], d.post_test[d.treatment .== 0]; color=:black, markersize=5)
		scatter!(ax, d.pre_test[d.treatment .== 1], d.post_test[d.treatment .== 1]; color=:white, strokecolor=:black, strokewidth=1, markersize=6)
		p = fits[g].post
		x = range(extrema(d.pre_test)...; length=50)
		a, b, θ = median(p.Intercept), median(p.pre_test), median(p.treatment)
		τ = interaction ? median(p.treatment_pre_test) : 0.0
		lines!(ax, x, a .+ b .* x; color=:black, linestyle=:dot)
		lines!(ax, x, a .+ θ .+ (b + τ) .* x; color=:black)
		limits!(ax, 0, 125, 0, 125)
	end
	f
end

# ╔═╡ 64aa5cc2-947d-4e84-8a3b-11002ffb5997
prepost_plot(fit_2)

# ╔═╡ 33c8156f-3075-4106-86f9-f17bd109c846
md" ###### Gain scores: the regression of post-test minus pre-test on the treatment indicator fixes the pre-test coefficient at 1. It does not make sense for grade 1, whose pre-test differs from the post-test; for grades 2 to 4:"

# ╔═╡ 83b96722-226c-4bca-9656-3c75450ac127
let
	fits = [fit_lm(grades[g], :gain, [:treatment]; seed=30 + g) for g in 2:4]
	DataFrame(grade = 2:4, effect = [round(median(f.post.treatment); digits=1) for f in fits], se = [round(mad(f.post.treatment); digits=1) for f in fits],
		pre_test_coef_fit_2 = [round(median(fit_2[g].post.pre_test); digits=2) for g in 2:4])
end

# ╔═╡ 097e3bc6-3cc4-4c80-bb5f-a68e9a79e734
md" ### 19.4 Varying treatment effects, interactions, and poststratification.

###### Separate intercepts and slopes for treated and control classes, by interacting treatment with pre-test (figure 19.6):"

# ╔═╡ a48f090e-dc7f-4ab9-9cf0-a7b4f8ef8656
fit_3 = [fit_lm(grades[g], :post_test, [:treatment, :pre_test, :treatment_pre_test]; seed=40 + g) for g in 1:4];

# ╔═╡ 51e1b2b1-c04a-4ae0-9a42-a2303bfe8dd7
prepost_plot(fit_3; interaction=true)

# ╔═╡ e3d3eed9-f1d3-4a83-8ad6-f36cd3b39a40
md" ###### Grade 4 in detail. Regression on treatment only (book: 110.4, 3.7, σ 6.0):"

# ╔═╡ 9c947be4-7ad2-4f61-8765-ab6d3b9fb9b9
fit_1[4].ms

# ╔═╡ 9e3f29e2-e6af-44ed-ac7b-a9bacbc876ae
md" ###### Adjusting for pre-test (book: 41.9, 1.7, 0.7, σ 2.2):"

# ╔═╡ 6a26aaeb-a60f-499d-867f-c5a7293c6c54
fit_2[4].ms

# ╔═╡ 881b3dbd-7e5c-4c5d-bace-70169aac3f7f
md" ###### With the interaction (book: 39.41, 11.61, 0.68, −0.09, σ 2.17). The interaction is poorly determined, so the estimates differ a little from the book's, well within their uncertainty. With the book's values the treatment effect is 11.61 − 0.09 x, about 4.4 at a pre-test of 80 and 0.8 at 120:"

# ╔═╡ 09352593-d0a8-4284-a2ee-b9df98f66230
fit_3[4].ms

# ╔═╡ 50afbc04-807e-4e1e-ad67-c2e793226705
md" ###### Figure 19.7: the estimated treatment effect as a function of pre-test in grade 4 (black) and 20 random draws (grey)."

# ╔═╡ b03cdeed-ddfc-45f9-991b-7e95d983bf10
let
	p = fit_3[4].post
	f = Figure(; size=(600, 400))
	ax = Axis(f[1, 1]; xlabel="pre-test", ylabel="treatment effect", title="treatment effect in grade 4")
	x = range(80, 120; length=20)
	for s in rand(StableRNG(197), 1:nrow(p), 20)
		lines!(ax, x, p.treatment[s] .+ p.treatment_pre_test[s] .* x; color=:grey, linewidth=0.5)
	end
	lines!(ax, x, median(p.treatment) .+ median(p.treatment_pre_test) .* x; color=:black, linewidth=2)
	hlines!(ax, [0]; color=:black, linestyle=:dash)
	limits!(ax, 80, 120, -5, 10)
	f
end

# ╔═╡ 9e8bab96-82b7-4a33-bdc5-fbfed9a363f4
md" ###### Averaging the treatment effect over the pre-test scores of the grade 4 classes gives the average treatment effect, similar to the model without the interaction (book: 1.8, sd 0.7):"

# ╔═╡ b75ea752-614d-4ac8-821c-a478561834de
avg_effect = let
	p = fit_3[4].post
	x = grades[4].pre_test
	[mean(p.treatment[s] .+ p.treatment_pre_test[s] .* x) for s in 1:nrow(p)]
end;

# ╔═╡ 2fe1646d-360e-49d9-bcbc-1c7849ae364d
(median = median(avg_effect), mad_sd = mad(avg_effect))

# ╔═╡ 3a9d6742-6bd7-4c27-bc8f-bd0fbeb4093a
md" ###### Averaging conditional effects over the distribution of pre-treatment variables in another population, as in section 17.1, gives the average effect for that population."

# ╔═╡ Cell order:
# ╠═cb03bf2d-0d32-4de0-bd5d-c2f8533c5387
# ╠═809f1811-ac79-4a47-9536-d5f574802ef2
# ╠═19870ef0-8cd6-4223-8342-57957666b4d0
# ╟─c0bab553-2f40-46b1-939f-f2846dc6aa6f
# ╟─a593bb6d-cc40-4327-9df6-75c3b9cb49a4
# ╟─0ac9fd3c-9eed-431d-9677-0de08b888042
# ╟─9ce9cd19-a15c-4d5e-bacd-6742995dfdc5
# ╠═ae21d868-a5e6-4496-95dc-6a3b7c092320
# ╠═3d083151-3257-4707-8526-2f3433b78f06
# ╠═ed6c46e2-98b0-4942-8e07-12cf1342fcc2
# ╠═508384da-1365-4b6f-9ca4-4eb7e5b9028f
# ╟─f1e78cab-ca39-4d52-87c6-03db5f4e968f
# ╠═bcf43940-6f96-428e-ae30-da7c9d448b09
# ╠═fa3aba34-3674-4917-8008-772cef3c4f01
# ╟─776020a0-d5d0-4f7e-bdbf-1c187419b13e
# ╠═69e0cc6e-2401-41e4-8c58-84a821ae9c87
# ╟─b9bd0c10-264a-460d-9706-482686791433
# ╠═fbad13cf-42c7-412b-9afd-aef98fb3e774
# ╟─a2e271a7-a1e1-4042-b62c-00abc93380a1
# ╠═170890dc-b932-4fe1-8768-39bbd102cdde
# ╠═b7f83557-a1ed-40cb-a4f6-f49279cd58fb
# ╟─5f1477d5-171c-49c1-9ebb-b34a50688e38
# ╠═0c7ec15a-4187-4c11-b991-ec48a84c0e8b
# ╠═6700ae4c-fc32-4b97-a8a4-6d04257f16bb
# ╠═1244ace4-ed8f-47be-a620-d745c7a9370d
# ╠═4899f9f9-03d0-4553-8a6f-e589f9e0a33b
# ╠═52ef4d58-624a-4897-8565-dda494d4d8ca
# ╟─a5e4a336-d08a-47fd-92db-68a59f46e1eb
# ╠═84d43160-554f-45e9-ab27-881ad789f5f0
# ╟─6e660521-1a97-481c-a51a-566793efd4cc
# ╠═bbd298c5-16de-4880-8fd9-9fb4d258b68a
# ╠═64aa5cc2-947d-4e84-8a3b-11002ffb5997
# ╟─33c8156f-3075-4106-86f9-f17bd109c846
# ╠═83b96722-226c-4bca-9656-3c75450ac127
# ╟─097e3bc6-3cc4-4c80-bb5f-a68e9a79e734
# ╠═a48f090e-dc7f-4ab9-9cf0-a7b4f8ef8656
# ╠═51e1b2b1-c04a-4ae0-9a42-a2303bfe8dd7
# ╟─e3d3eed9-f1d3-4a83-8ad6-f36cd3b39a40
# ╠═9c947be4-7ad2-4f61-8765-ab6d3b9fb9b9
# ╟─9e3f29e2-e6af-44ed-ac7b-a9bacbc876ae
# ╠═6a26aaeb-a60f-499d-867f-c5a7293c6c54
# ╟─881b3dbd-7e5c-4c5d-bace-70169aac3f7f
# ╠═09352593-d0a8-4284-a2ee-b9df98f66230
# ╟─50afbc04-807e-4e1e-ad67-c2e793226705
# ╠═b03cdeed-ddfc-45f9-991b-7e95d983bf10
# ╟─9e8bab96-82b7-4a33-bdc5-fbfed9a363f4
# ╠═b75ea752-614d-4ac8-821c-a478561834de
# ╠═2fe1646d-360e-49d9-bcbc-1c7849ae364d
# ╟─3a9d6742-6bd7-4c27-bc8f-bd0fbeb4093a
