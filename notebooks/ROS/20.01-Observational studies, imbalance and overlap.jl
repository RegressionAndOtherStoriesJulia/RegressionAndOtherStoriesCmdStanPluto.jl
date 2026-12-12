### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ d9239043-42d9-415c-bcb5-5b71021e68be
using Pkg

# ╔═╡ c057a429-4844-435f-8c86-6ceb1b40a0bc
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 12ddcefb-aba9-4a06-9400-02b424c58745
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

# ╔═╡ d1ce59f6-4e44-4ec3-89e9-15b7ea18b7ce
md"## See chapter 20 in Regression and Other Stories.

###### This notebook covers sections 20.1 to 20.4. Notebook 20.02 covers sections 20.5 to 20.9, the child care example."

# ╔═╡ 11d05d56-40fb-4376-bf1b-3d762d58cedc
md" ###### Widen the notebook."

# ╔═╡ 52407ffc-fe5f-4e62-b0ad-b78e7e2cb8aa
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

# ╔═╡ 7287681f-7e73-445c-85c6-5548d2259617
md" ###### Linear regressions use a Stan model with rstanarm's default weakly informative priors. `fit_lm` returns the draws and a summary; `linpred(fit, newdata)` gives the linear predictor (draws × rows)."

# ╔═╡ c84c15e7-c8c3-47b1-83d5-f423f1a2d19b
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

# ╔═╡ bbc13581-742a-410e-a39b-1d236211bd14
m17_lm = StanModel("m17_lm", stan17_lm);

# ╔═╡ 614da705-25da-451b-9e03-a34587f8d43a
function fit_lm(df, y::Symbol, xs::Vector{Symbol}; seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	post = posterior_df(stan(m17_lm, Sample(); data=(N=size(X, 1), K=size(X, 2), X=X, y=Float64.(df[:, y])), seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), xs = xs)
end

# ╔═╡ c87a816c-bcd3-4e22-af15-8c4b3c79b60d
# draws × rows of `newdata`: the linear predictor of a fit
linpred(fit, newdata) = fit.post.Intercept .+ Matrix(fit.post[:, string.(fit.xs)]) * Matrix{Float64}(newdata[:, fit.xs])'

# ╔═╡ 50544c29-b070-45c5-9696-b7ef09270ba3
md" ### 20.1 The challenge of causal inference.

###### Figures 20.1 and 20.2 describe two hypothetical studies in which previous health status (poor, fair, good) affects both the treatment received and the outcome. A simulation of each: in the first the treatment has no effect but healthier patients are more often treated; in the second the treatment adds 1 point but sicker patients are more often treated."

# ╔═╡ 48e31fef-41de-4a5a-91f4-624d6ff26ac8
function health_study(rng; effect, p_treat)
	n = 3000
	h = rand(rng, 1:3, n)                      # previous health status: 1 poor, 2 fair, 3 good
	z = [rand(rng) < p_treat[k] ? 1 : 0 for k in h]
	y = h .+ 1 .+ effect .* z .+ 0.7 .* randn(rng, n)
	DataFrame(health = h, z = z, y = y)
end

# ╔═╡ 2d2b1f9a-6e89-4e8d-b3d9-f4d251f9fb52
function compare(d)
	naive = mean(d.y[d.z .== 1]) - mean(d.y[d.z .== 0])
	within = [mean(d.y[(d.z .== 1) .& (d.health .== k)]) - mean(d.y[(d.z .== 0) .& (d.health .== k)]) for k in 1:3]
	(naive = round(naive; digits=2), within_poor_fair_good = round.(within; digits=2),
		adjusted = round(coef(lm(@formula(y ~ z + health), DataFrame(y = d.y, z = d.z, health = string.(d.health))))[2]; digits=2))
end

# ╔═╡ 13aff0c1-36b3-454e-9d8e-3a1006a9c364
md" ###### Zero causal effect, positive predictive comparison (figure 20.1):"

# ╔═╡ 649a28d1-6259-4275-a68c-2955308ce55d
compare(health_study(StableRNG(201); effect=0, p_treat=[0.2, 0.5, 0.8]))

# ╔═╡ 29785f3a-54a9-4645-9687-15dbe18b0b4b
md" ###### Positive causal effect, near-zero predictive comparison (figure 20.2):"

# ╔═╡ b6a184c2-ca52-48a7-96c6-46bb610a40c2
compare(health_study(StableRNG(202); effect=1, p_treat=[0.8, 0.5, 0.2]))

# ╔═╡ 24318a2f-fceb-4d02-988b-58c2d7be0338
md" ###### Comparing within health categories, or adjusting for health status in a regression, recovers the effect in both cases.

###### Omitted variable bias. If the correct model is y = β₀ + β₁ z + β₂ x + ϵ and x = γ₀ + γ₁ z + ν, the regression of y on z alone has slope β₁ + β₂ γ₁. For least squares fits this holds exactly in any data set:"

# ╔═╡ cfd57724-4857-4822-bd13-291f42472195
let
	rng = StableRNG(203)
	n = 500
	z = rand(rng, 0:1, n)
	x = 1 .+ 2 .* z .+ randn(rng, n)
	y = 3 .+ 1.5 .* z .+ 0.8 .* x .+ randn(rng, n)
	d = DataFrame(y = y, z = z, x = x)
	β = coef(lm(@formula(y ~ z + x), d))
	γ = coef(lm(@formula(x ~ z), d))
	β_star = coef(lm(@formula(y ~ z), d))
	(β₁ = β[2], β₂ = β[3], γ₁ = γ[2], β₁_plus_β₂γ₁ = β[2] + β[3] * γ[2], β₁_star = β_star[2])
end

# ╔═╡ fe0b549d-cd0c-477f-be03-f23c57386771
md" ### 20.2 Using regression to estimate a causal effect from observational data.

###### In the Electric Company experiment, each teacher of a treated class chose to use the show as a supplement to, or a replacement for, the regular reading program. That choice was not randomized, so comparing supplement with replacement is an observational study within the experiment. Assuming the pre-test is the only confounder, a regression on the supplement indicator and pre-test, for the treated classes in each grade:"

# ╔═╡ fb7cf645-76be-4b23-b87f-fdfaeb7fc4fc
electric = CSV.read(ros_datadir("ElectricCompany", "electric.csv"), DataFrame; missingstring="NA");

# ╔═╡ 7dd65eb3-962f-4995-8928-2acb87845f71
treated = [dropmissing(electric[(electric.grade .== g) .& (electric.treatment .== 1), :], :supp) for g in 1:4];

# ╔═╡ da691a7c-964f-4423-8354-4616a8aef0b0
fit_supp = [fit_lm(treated[g], :post_test, [:supp, :pre_test]; seed=200 + g) for g in 1:4];

# ╔═╡ 81910ecc-02d3-4a15-861c-5cd0bb836a99
DataFrame(grade = 1:4, classes = nrow.(treated), supplement = [sum(t.supp) for t in treated],
	effect = [round(median(f.post.supp); digits=1) for f in fit_supp], se = [round(mad(f.post.supp); digits=1) for f in fit_supp])

# ╔═╡ fa22968d-84c3-4228-b900-aaed220eddf0
md" ###### Figure 20.3: estimates, 50% and 95% intervals for the effect of the show as a supplement rather than a replacement."

# ╔═╡ 72a71e4f-b564-4d1f-af44-2ecda15ae781
let
	f = Figure(; size=(500, 300))
	ax = Axis(f[1, 1]; title="Estimated effect of supplement,\ncompared to replacement", yticks=(1:4, ["Grade $g" for g in 4:-1:1]))
	for g in 1:4
		θ = fit_supp[g].post.supp
		yy = 5 - g
		lines!(ax, [quantile(θ, 0.025), quantile(θ, 0.975)], [yy, yy]; color=:black, linewidth=1)
		lines!(ax, [quantile(θ, 0.25), quantile(θ, 0.75)], [yy, yy]; color=:black, linewidth=4)
		scatter!(ax, [median(θ)], [yy]; color=:black, markersize=10)
	end
	vlines!(ax, [0]; color=:grey, linestyle=:dash)
	f
end

# ╔═╡ eac0eb33-376b-4b50-8ca8-aaf3ebfd6571
md" ### 20.3 Assumption of ignorable treatment assignment in an observational study.

###### The analysis assumes y⁰, y¹ ⊥ z | x: given the confounders x, treatment is as if randomly assigned. This cannot be checked from the data. With a single binary confounder, the average effect combines the conditional comparisons weighted by Pr(x), as in subclassification (section 20.6).

### 20.4 Imbalance and lack of complete overlap.

###### Figure 20.4: (a) groups with different means and skews over the same range; (b) groups with the same mean but different skews. Figure 20.5: (a) no overlap, (b) partial overlap, (c) the range of one group inside the other's. Dashed lines are the control group."

# ╔═╡ f32ce571-201e-4428-8086-851e45edc3d1
let
	f = Figure(; size=(1000, 450))
	x = range(0, 10; length=200)
	ax = Axis(f[1, 1:3]; title="(a) different means", yticksvisible=false, yticklabelsvisible=false)
	lines!(ax, x, pdf.(Gamma(3, 1), x); color=:black, linestyle=:dash)
	lines!(ax, x, pdf.(Gamma(6, 0.9), x); color=:black)
	vlines!(ax, [3, 5.4]; color=:grey, linestyle=:dot)
	ax = Axis(f[1, 4:6]; title="(b) same mean, different skew", yticksvisible=false, yticklabelsvisible=false)
	lines!(ax, x, pdf.(Gamma(3, 1.5), x); color=:black, linestyle=:dash)
	lines!(ax, x, pdf.(Normal(4.5, 1.5), x); color=:black)
	for (j, (c, t, title)) in enumerate(((Normal(2, 0.7), Normal(8, 0.7), "No overlap"), (Normal(3.5, 1.2), Normal(6.5, 1.2), "Partial overlap"),
			(Normal(5, 2), Normal(5, 0.8), "Partial overlap")))
		ax = Axis(f[2, 2j-1:2j]; title, yticksvisible=false, yticklabelsvisible=false)
		lines!(ax, x, pdf.(c, x); color=:black, linestyle=:dash)
		lines!(ax, x, pdf.(t, x); color=:black)
	end
	f
end

# ╔═╡ 61cd2755-43e2-4d37-9d91-cb82f2b49dd6
md" ###### Imbalance makes the estimate depend on the model. If y = β₀ + β₁ x + β₂ x² + θ z + error, the raw difference in means is off by β₁(x̄₁ − x̄₀) + β₂(mean(x²)₁ − mean(x²)₀), and a regression that is linear in x is still off by the second term.

###### Figures 20.6 and 20.7: a hypothetical study of an educational supplement in which the children who took it had higher pre-test scores, the potential outcomes are nonlinear in the pre-test, and the effect varies with it."

# ╔═╡ 03f9f72d-e4db-4c0b-9eb3-073fe3789089
hypo = let
	rng = StableRNG(206)
	n = 200
	z = repeat([0, 1], n ÷ 2)
	x = ifelse.(z .== 1, 60 .+ 12 .* randn(rng, n), 35 .+ 12 .* randn(rng, n))
	Ey0(x) = 20 + 1.6x - 0.012x^2
	Ey1(x) = Ey0(x) + 2 + 0.002 * (x - 20)^2
	y0 = Ey0.(x) .+ 4 .* randn(rng, n)
	y1 = Ey1.(x) .+ 4 .* randn(rng, n)
	(data = DataFrame(x = x, z = z, y = ifelse.(z .== 1, y1, y0)), Ey0 = Ey0, Ey1 = Ey1, att = mean((y1 .- y0)[z .== 1]), ate = mean(y1 .- y0))
end;

# ╔═╡ 08e7e6b7-a9a0-4115-8f72-4b10cf76a4cf
overlap = let
	d = hypo.data
	lo, hi = maximum(minimum(d.x[d.z .== g]) for g in 0:1), minimum(maximum(d.x[d.z .== g]) for g in 0:1)
	(lo = lo, hi = hi)
end

# ╔═╡ ef360d41-f3bd-469d-a1cb-4689ce1b4b1a
function hypo_plot!(ax, d, interaction; xlims)
	scatter!(ax, d.x[d.z .== 0], d.y[d.z .== 0]; color=:grey70, markersize=5)
	scatter!(ax, d.x[d.z .== 1], d.y[d.z .== 1]; color=:black, markersize=5)
	x = range(xlims...; length=100)
	lines!(ax, x, hypo.Ey0.(x); color=:grey60, linewidth=2)
	lines!(ax, x, hypo.Ey1.(x); color=:black, linewidth=2)
	if interaction
		f0 = lm(@formula(y ~ x), d[d.z .== 0, :]); f1 = lm(@formula(y ~ x), d[d.z .== 1, :])
		lines!(ax, x, coef(f0)[1] .+ coef(f0)[2] .* x; color=:grey60, linestyle=:dash)
		lines!(ax, x, coef(f1)[1] .+ coef(f1)[2] .* x; color=:black, linestyle=:dash)
	else
		c = coef(lm(@formula(y ~ x + z), d))
		lines!(ax, x, c[1] .+ c[2] .* x; color=:grey60, linestyle=:dash)
		lines!(ax, x, c[1] .+ c[3] .+ c[2] .* x; color=:black, linestyle=:dash)
	end
end

# ╔═╡ 68e284a2-5f48-4dd1-b7ec-7b7ff0091604
let
	f = Figure(; size=(1000, 800))
	d = hypo.data
	in_overlap = d[(d.x .>= overlap.lo) .& (d.x .<= overlap.hi), :]
	for (j, inter) in enumerate((false, true))
		ax = Axis(f[1, j]; xlabel="Pre-test score", ylabel="Post-test score", title = inter ? "Fig 20.6b: with interaction" : "Fig 20.6a: parallel lines")
		hypo_plot!(ax, d, inter; xlims=extrema(d.x))
	end
	ax = Axis(f[2, 1]; xlabel="Pre-test score", ylabel="Post-test score", title="Fig 20.7a: the region of overlap")
	hypo_plot!(ax, d, false; xlims=(overlap.lo, overlap.hi)); xlims!(ax, overlap.lo, overlap.hi)
	ax = Axis(f[2, 2]; xlabel="Pre-test score", ylabel="Post-test score", title="Fig 20.7b: lines fit in the region of overlap")
	hypo_plot!(ax, in_overlap, true; xlims=(overlap.lo, overlap.hi)); xlims!(ax, overlap.lo, overlap.hi)
	f
end

# ╔═╡ 63af607c-1ab6-49aa-9ad2-38ba54aebc6a
md" ###### Solid curves are the true E(y¹ | x) (black) and E(y⁰ | x) (grey); dashed lines are the regression fits. Outside the overlap the fits extrapolate, and the control line overpredicts y⁰ for the high pre-test scores of the treated children. The effect on the treated estimated by the regressions, against its true value in this sample:"

# ╔═╡ 39f133a6-bbe8-4133-a479-753939b64bb5
let
	d = hypo.data
	t = d[d.z .== 1, :]
	f0 = lm(@formula(y ~ x), d[d.z .== 0, :])
	(true_att = hypo.att, parallel_lines = coef(lm(@formula(y ~ x + z), d))[3],
		interaction = mean(t.y .- predict(f0, t)))
end

# ╔═╡ 2af376f1-9673-444a-b32e-9627ace877f0
md" ###### Figure 20.8: the Electric Company classes that used the show as a supplement (black) or a replacement (grey), with parallel regression lines. Overlap in pre-test is reasonable, except for some supplement classes in grade 3 with lower pre-test scores than any replacement class."

# ╔═╡ 2cb0ca86-ffc5-4dd8-bccd-629231dce24d
let
	f = Figure(; size=(1200, 330))
	for g in 1:4
		d = treated[g]
		ax = Axis(f[1, g]; title="grade $g", xlabel="pre-test, xᵢ", ylabel = g == 1 ? "post-test, yᵢ" : "")
		scatter!(ax, d.pre_test[d.supp .== 0], d.post_test[d.supp .== 0]; color=:grey60, markersize=6)
		scatter!(ax, d.pre_test[d.supp .== 1], d.post_test[d.supp .== 1]; color=:black, markersize=6)
		p = fit_supp[g].post
		x = range(extrema(d.pre_test)...; length=20)
		lines!(ax, x, median(p.Intercept) .+ median(p.pre_test) .* x; color=:grey60)
		lines!(ax, x, median(p.Intercept) .+ median(p.supp) .+ median(p.pre_test) .* x; color=:black)
	end
	f
end

# ╔═╡ Cell order:
# ╠═d9239043-42d9-415c-bcb5-5b71021e68be
# ╠═c057a429-4844-435f-8c86-6ceb1b40a0bc
# ╠═12ddcefb-aba9-4a06-9400-02b424c58745
# ╟─d1ce59f6-4e44-4ec3-89e9-15b7ea18b7ce
# ╟─11d05d56-40fb-4376-bf1b-3d762d58cedc
# ╟─52407ffc-fe5f-4e62-b0ad-b78e7e2cb8aa
# ╟─7287681f-7e73-445c-85c6-5548d2259617
# ╠═c84c15e7-c8c3-47b1-83d5-f423f1a2d19b
# ╠═bbc13581-742a-410e-a39b-1d236211bd14
# ╠═614da705-25da-451b-9e03-a34587f8d43a
# ╠═c87a816c-bcd3-4e22-af15-8c4b3c79b60d
# ╟─50544c29-b070-45c5-9696-b7ef09270ba3
# ╠═48e31fef-41de-4a5a-91f4-624d6ff26ac8
# ╠═2d2b1f9a-6e89-4e8d-b3d9-f4d251f9fb52
# ╟─13aff0c1-36b3-454e-9d8e-3a1006a9c364
# ╠═649a28d1-6259-4275-a68c-2955308ce55d
# ╟─29785f3a-54a9-4645-9687-15dbe18b0b4b
# ╠═b6a184c2-ca52-48a7-96c6-46bb610a40c2
# ╟─24318a2f-fceb-4d02-988b-58c2d7be0338
# ╠═cfd57724-4857-4822-bd13-291f42472195
# ╟─fe0b549d-cd0c-477f-be03-f23c57386771
# ╠═fb7cf645-76be-4b23-b87f-fdfaeb7fc4fc
# ╠═7dd65eb3-962f-4995-8928-2acb87845f71
# ╠═da691a7c-964f-4423-8354-4616a8aef0b0
# ╠═81910ecc-02d3-4a15-861c-5cd0bb836a99
# ╟─fa22968d-84c3-4228-b900-aaed220eddf0
# ╠═72a71e4f-b564-4d1f-af44-2ecda15ae781
# ╟─eac0eb33-376b-4b50-8ca8-aaf3ebfd6571
# ╠═f32ce571-201e-4428-8086-851e45edc3d1
# ╟─61cd2755-43e2-4d37-9d91-cb82f2b49dd6
# ╠═03f9f72d-e4db-4c0b-9eb3-073fe3789089
# ╠═08e7e6b7-a9a0-4115-8f72-4b10cf76a4cf
# ╠═ef360d41-f3bd-469d-a1cb-4689ce1b4b1a
# ╠═68e284a2-5f48-4dd1-b7ec-7b7ff0091604
# ╟─63af607c-1ab6-49aa-9ad2-38ba54aebc6a
# ╠═39f133a6-bbe8-4133-a479-753939b64bb5
# ╟─2af376f1-9673-444a-b32e-9627ace877f0
# ╠═2cb0ca86-ffc5-4dd8-bccd-629231dce24d
