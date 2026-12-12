### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ee1aefe2-4dee-4003-9914-4bd1bf5b31fc
using Pkg

# ╔═╡ 33208baf-b411-4824-9344-a2cd3cf6322d
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 06bd4791-8ca6-4f53-8dea-a0dc1691b298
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

# ╔═╡ ab333c5f-fdec-4cfc-bb03-f93510550617
md"## See chapter 14 in Regression and Other Stories.

###### This notebook covers sections 14.4 to 14.6. Notebook 14.01 covers sections 14.1 to 14.3."

# ╔═╡ 5b40b8c7-b3b0-4f7b-ad21-e38f139117f5
md" ###### Widen the notebook."

# ╔═╡ 22e3516f-ef2b-4ee8-8143-e6065881b5a0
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

# ╔═╡ ed63a591-3933-410c-805c-06452f6080c0
md" ###### All fits use one Stan model for logistic regression with rstanarm's default weakly informative priors (normal(0, 2.5) for the intercept at the means of the predictors, normal(0, 2.5/sd(xₖ)) for the coefficients), unless other priors are given. `fit_logit` returns the draws, a summary, the linear predictor and the log likelihood (draws × observations)."

# ╔═╡ 9245df22-e509-4b98-8d5f-cd0537a50d54
stan13_logit = "
data {
	int<lower=1> N;
	int<lower=0> K;
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
	vector[K] beta_mu;               // prior means of the coefficients
	vector<lower=0>[K] beta_sd;      // prior sds of the coefficients
}
transformed data {
	vector[K] mx;
	for (k in 1:K) mx[k] = mean(col(X, k));
}
parameters {
	real alpha;
	vector[K] beta;
}
model {
	// rstanarm's default prior: normal(0, 2.5) on the intercept at the means of the predictors
	target += normal_lpdf(alpha + dot_product(mx, beta) | 0, 2.5);
	beta ~ normal(beta_mu, beta_sd);
	y ~ bernoulli_logit(alpha + X * beta);
}";

# ╔═╡ 4c0fdb70-0b50-425d-aaba-8054cbff7c98
m13_logit = StanModel("m13_logit", stan13_logit);

# ╔═╡ b17e626d-c5b9-4a3e-9376-f25a81f24abc
function fit_logit(df, y::Symbol, xs::Vector{Symbol}; beta_mu=nothing, beta_sd=nothing, seed=nothing)
	X = isempty(xs) ? zeros(nrow(df), 0) : Matrix{Float64}(df[:, xs])
	K = size(X, 2)
	# rstanarm's default prior for the coefficients: normal(0, 2.5 / sd(x))
	mu = isnothing(beta_mu) ? zeros(K) : fill(Float64(beta_mu), K)
	sd = isnothing(beta_sd) ? 2.5 ./ vec(std(X; dims=1)) : fill(Float64(beta_sd), K)
	data = (N=size(X, 1), K=K, X=X, y=Int.(df[:, y]), beta_mu=mu, beta_sd=sd)
	post = posterior_df(stan(m13_logit, Sample(); data, seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs)]
	# draws × observations: the linear predictor and the log likelihood, log Pr(yᵢ | θ)
	eta = post.Intercept .+ (K == 0 ? zeros(nrow(post), size(X, 1)) : Matrix(post[:, string.(xs)]) * X')
	log_lik = ifelse.(data.y' .== 1, -log1p.(exp.(-eta)), -log1p.(exp.(eta)))
	(post = post[:, pars], ms = model_summary(post, pars), eta = eta, log_lik = log_lik)
end

# ╔═╡ dcd0ba1b-aab1-4d6b-a1ab-a932079f03e1
logit(p) = log(p / (1 - p))

# ╔═╡ 648e34ce-90c7-4294-860e-129c2728590f
invlogit(x) = 1 / (1 + exp(-x))

# ╔═╡ cb284ba7-2c67-4c71-99eb-84f9c076f41c
jitter_binary(y; jitt=0.05) = [v == 0 ? rand(Uniform(0, jitt)) : rand(Uniform(1 - jitt, 1)) for v in y]

# ╔═╡ f0e82e24-c3c2-4991-833e-01160bd3b482
function loo_summary(fit)
	elpd, loos, ks = psisloo(fit.log_lik)
	n = length(loos)
	(elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = sum(lppd(fit.log_lik)) - elpd, pareto_k = pk_qualify(ks), loos = loos)
end

# ╔═╡ f2c29b7e-12da-49a8-ba70-8a635fe2a191
md" ###### `compare_loos(a, b)`: the difference in elpd_loo of model b over model a, with its standard error (positive favours b)."

# ╔═╡ 1cfe1613-4877-447f-8f8f-3f4aa654a4ca
compare_loos(a, b) = (elpd_diff = sum(b.loos .- a.loos), se = sqrt(length(a.loos) * var(b.loos .- a.loos)))

# ╔═╡ 40f156fd-bfe9-499c-aa54-417bc388b580
coefs(fit) = (; (Symbol(p) => median(fit.post[:, p]) for p in names(fit.post))...)

# ╔═╡ c61cdb4a-b252-4bef-a8c6-ac69b0e1d085
wells = let
	w = CSV.read(ros_datadir("Arsenic", "wells.csv"), DataFrame)
	# centered inputs, and their products for the interactions
	w.c_dist100 = w.dist100 .- mean(w.dist100)
	w.c_arsenic = w.arsenic .- mean(w.arsenic)
	w.c_educ4 = w.educ4 .- mean(w.educ4)
	w.log_arsenic = log.(w.arsenic)
	w.c_log_arsenic = w.log_arsenic .- mean(w.log_arsenic)
	w.dist100_arsenic = w.dist100 .* w.arsenic
	w.c_dist100_c_arsenic = w.c_dist100 .* w.c_arsenic
	w.c_dist100_c_educ4 = w.c_dist100 .* w.c_educ4
	w.c_arsenic_c_educ4 = w.c_arsenic .* w.c_educ4
	w.c_log_arsenic_c_educ4 = w.c_log_arsenic .* w.c_educ4
	w
end;

# ╔═╡ 7ebc4293-a4d7-4a0e-ac80-a4996c191229
md" ###### Interactions enter `fit_logit` as product columns, so `dist100_arsenic` is dist100 × arsenic."

# ╔═╡ bb1ada71-fefd-40c2-8b2a-864f1966ecdf
md" ### 14.4 Average predictive comparisons on the probability scale.

###### Figure 14.7 is a hypothetical illustration and is not reproduced. The no-interaction model with distance, arsenic and education:"

# ╔═╡ c4561dbf-1dea-48c5-88b4-10891e3187c7
fit_7 = fit_logit(wells, :switch, [:dist100, :arsenic, :educ4]);

# ╔═╡ 0e181914-74dc-4558-8565-e178913bdc61
fit_7.ms

# ╔═╡ fa294b00-e982-4963-b142-10894bff7a4e
md" ###### The average over the households of the difference in Pr(switching) between two values of one input, with the other inputs at each household's own values:"

# ╔═╡ cce9217b-4c17-4846-9cd8-d14661cc3012
let
	b = coefs(fit_7)
	pr(d, a, e) = invlogit(b.Intercept + b.dist100 * d + b.arsenic * a + b.educ4 * e)
	(dist100_1_vs_0 = mean(pr.(1, wells.arsenic, wells.educ4) .- pr.(0, wells.arsenic, wells.educ4)),
		arsenic_1_vs_half = mean(pr.(wells.dist100, 1.0, wells.educ4) .- pr.(wells.dist100, 0.5, wells.educ4)),
		educ4_3_vs_0 = mean(pr.(wells.dist100, wells.arsenic, 3) .- pr.(wells.dist100, wells.arsenic, 0)))
end

# ╔═╡ 54488800-2e9a-40fb-a539-834526649447
md" ###### With interactions, the model with centered distance, arsenic and education:"

# ╔═╡ 1f0ca703-282e-4790-bdd5-499fa3a99583
fit_8 = fit_logit(wells, :switch, [:c_dist100, :c_arsenic, :c_educ4, :c_dist100_c_educ4, :c_arsenic_c_educ4]);

# ╔═╡ 34927a8c-1890-4b31-b0ae-c64ddfa489fe
fit_8.ms

# ╔═╡ 20a25017-f491-4a56-a6d5-07d1dae5c0b6
let
	b = coefs(fit_8)
	pr(d) = invlogit.(b.Intercept .+ b.c_dist100 * d .+ b.c_arsenic .* wells.c_arsenic .+ b.c_educ4 .* wells.c_educ4 .+
		b.c_dist100_c_educ4 * d .* wells.c_educ4 .+ b.c_arsenic_c_educ4 .* wells.c_arsenic .* wells.c_educ4)
	(c_dist100_1_vs_0 = mean(pr(1) .- pr(0)),)
end

# ╔═╡ 2eed5eae-e8a6-4fd6-af02-95601eca9b51
md" ### 14.5 Residuals for discrete-data regression.

###### The fitted probabilities (averaged over the draws) and the residuals y − Pr(y = 1):"

# ╔═╡ a6d7c845-f703-4420-823a-eb5c37af16ef
pr_switch(fit) = vec(mean(invlogit.(fit.eta); dims=1))

# ╔═╡ 818ac363-5e98-4f73-be5f-38836e0bc9b2
resid_8 = let
	p = pr_switch(fit_8)
	(p = p, r = wells.switch .- p)
end;

# ╔═╡ f4d456e8-329b-41fc-834b-8eb5c16a034b
md" ###### `binned_residuals` sorts the data on `x`, splits them into `nbins` bins of (almost) equal size, and returns the bin averages of `x`, of the residuals and of the fitted probabilities, with ±2 standard error bounds 2√(p(1 − p)/n)."

# ╔═╡ 6ba948e2-7415-4aaf-89bc-d1eba1fc79c7
function binned_residuals(x, r, p; nbins=40)
	s = sortperm(x)
	edges = round.(Int, range(0, length(x); length=nbins + 1))
	bins = [s[edges[j] + 1:edges[j + 1]] for j in 1:nbins]
	p̄ = [mean(p[b]) for b in bins]
	n = length.(bins)
	DataFrame(x̄ = [mean(x[b]) for b in bins], r̄ = [mean(r[b]) for b in bins], p̄ = p̄, n = n,
		bound = 2 .* sqrt.(p̄ .* (1 .- p̄) ./ n), xmin = [minimum(x[b]) for b in bins], xmax = [maximum(x[b]) for b in bins])
end

# ╔═╡ af32cfbb-95c4-446a-aded-6538f2c8979d
function plot_binned!(ax, br)
	scatter!(ax, br.x̄, br.r̄; color=:black, markersize=6)
	lines!(ax, br.x̄, br.bound; color=:grey)
	lines!(ax, br.x̄, -br.bound; color=:grey)
	hlines!(ax, [0]; color=:grey, linestyle=:dot)
end

# ╔═╡ 4fdbfb1b-2a7b-496c-b798-6440bc051de7
md" ###### Figure 14.8: (a) the raw residuals against the fitted probabilities; (b) the binned residuals, 40 bins of about 75 households."

# ╔═╡ 311dd5a2-b99f-4e0c-9387-950b8f080477
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Estimated Pr (switching)", ylabel="Observed − estimated", title="Residual plot")
	scatter!(ax1, resid_8.p, resid_8.r; markersize=2, color=:black)
	ax2 = Axis(f[1, 2]; xlabel="Estimated Pr (switching)", ylabel="Average residual", title="Binned residual plot")
	plot_binned!(ax2, binned_residuals(resid_8.p, resid_8.r, resid_8.p))
	f
end

# ╔═╡ 5ea2e14f-5729-4abf-9160-cd29515ae47b
md" ###### The number of binned residuals outside the bounds. The book has one; here several bins lie close to the bounds, so the count changes a little from run to run."

# ╔═╡ 27e7bbbf-e73f-4b21-ac8f-b1ec2db31091
let
	br = binned_residuals(resid_8.p, resid_8.r, resid_8.p)
	(outside = sum(abs.(br.r̄) .> br.bound), bins = nrow(br))
end

# ╔═╡ 4054fd05-9ea0-4574-8195-bb77c5464599
md" ###### Figure 14.9: binned residuals against (a) distance and (b) arsenic level."

# ╔═╡ 23155871-615d-41fb-a219-278afc1c9b0b
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Distance to nearest safe well", ylabel="Average residual", title="Binned residual plot")
	plot_binned!(ax1, binned_residuals(wells.dist, resid_8.r, resid_8.p))
	ax2 = Axis(f[1, 2]; xlabel="Arsenic level", ylabel="Average residual", title="Binned residual plot")
	plot_binned!(ax2, binned_residuals(wells.arsenic, resid_8.r, resid_8.p))
	f
end

# ╔═╡ 91957b95-e350-4dea-aaae-48629ed8c9b1
md" ###### The three lowest arsenic bins, and the three together: the range of arsenic, the mean predicted probability of switching and the observed proportion. The book's 49% predicted against 32% observed matches the three bins together."

# ╔═╡ cfe0d0eb-a797-4e71-a24b-eba7145efb5b
let
	br = binned_residuals(wells.arsenic, resid_8.r, resid_8.p)
	low = sortperm(wells.arsenic)[1:sum(br.n[1:3])]
	DataFrame(bins = ["1", "2", "3", "1 to 3"], arsenic_from = [br.xmin[1:3]; br.xmin[1]], arsenic_to = [br.xmax[1:3]; br.xmax[3]],
		predicted = round.([br.p̄[1:3]; mean(resid_8.p[low])]; digits=2),
		observed = round.([br.p̄[1:3] .+ br.r̄[1:3]; mean(wells.switch[low])]; digits=2))
end

# ╔═╡ fd192bd1-aef3-40d0-b210-f1bf10168d88
md" ###### The rising and falling residuals suggest using log(arsenic):"

# ╔═╡ 221e4c59-0f1a-406e-b0d2-c3fb134b219a
fit_9 = fit_logit(wells, :switch, [:c_dist100, :c_log_arsenic, :c_educ4, :c_dist100_c_educ4, :c_log_arsenic_c_educ4]);

# ╔═╡ 4dd2f34a-e27e-4bda-8953-fd3302af1005
fit_9.ms

# ╔═╡ c5efb07b-a968-4753-965f-0a3a14e4b91f
loo_8, loo_9 = loo_summary(fit_8), loo_summary(fit_9);

# ╔═╡ cbbbe004-71d2-4c8f-a2ab-e242289343b1
compare_loos(loo_8, loo_9)

# ╔═╡ 2cc07cfd-4c2a-464b-8dab-3bb969907ab3
md" ###### Figure 14.10: (a) Pr(switching) against arsenic for the log model, at two distances and the mean education; (b) its binned residuals against arsenic."

# ╔═╡ 0716043b-9abb-43f9-b6b0-e1a0e6557207
let
	b = coefs(fit_9)
	d̄, l̄ = mean(wells.dist100), mean(wells.log_arsenic)
	pr(d100, as) = invlogit(b.Intercept + b.c_dist100 * (d100 - d̄) + b.c_log_arsenic * (log(as) - l̄))
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; xlabel="Arsenic concentration in well water", ylabel="Pr (switching)")
	scatter!(ax1, wells.arsenic, jitter_binary(wells.switch); markersize=2, color=:black)
	x = LinRange(0.5, maximum(wells.arsenic), 100)
	for d in [0, 50]
		lines!(ax1, x, pr.(d / 100, x); linewidth=2, label="if dist = $d")
	end
	axislegend(ax1; position=:rb)
	ax2 = Axis(f[1, 2]; xlabel="Arsenic level", ylabel="Average residual", title="Binned residual plot\nfor model with log (arsenic)")
	p = pr_switch(fit_9)
	plot_binned!(ax2, binned_residuals(wells.arsenic, wells.switch .- p, p))
	f
end

# ╔═╡ bf3d0cd1-085b-4fdc-b691-b948d4e2d087
md" ###### Error rates: guess y = 1 where the fitted probability is above 0.5. The null model guesses that everyone switches."

# ╔═╡ 74b99195-36b7-4e25-b475-7295559f7a02
let
	err(p, y) = mean((p .> 0.5 .&& y .== 0) .|| (p .< 0.5 .&& y .== 1))
	p̄ = mean(wells.switch)
	(null_model = min(p̄, 1 - p̄), fit_8 = err(resid_8.p, wells.switch), fit_9 = err(pr_switch(fit_9), wells.switch))
end

# ╔═╡ 9aa3afd5-9673-4efd-958a-13c468c832ad
md" ###### The book's hypothetical rare-disease example shows that the error rate can hide large improvements in the predicted probabilities.

### 14.6 Identification and separation.

###### Figure 14.11: y is 0 for all x below 2 and 1 above, so the best-fitting slope is infinite."

# ╔═╡ e0297688-f0c1-40a6-8151-604bc9fc6c48
let
	rng = StableRNG(1411)
	x = sort(rand(rng, Uniform(0, 4), 30))
	f = Figure(; size=(700, 400))
	ax = Axis(f[1, 1]; xlabel="x", ylabel="y")
	scatter!(ax, x, Int.(x .> 2); color=:black)
	lines!(ax, [0, 2, 2, 4], [0, 0, 1, 1]; color=:grey)
	f
end

# ╔═╡ 007018ea-3809-4004-8fa2-c628bacb091d
md" ###### The NES data: Republican vote (of the two-party vote) on sex, race and income (1 to 5), fit separately for each election year."

# ╔═╡ 7d79c811-d7e9-4f4d-9924-5a5526f1c152
nes = CSV.read(ros_datadir("NES", "nes.csv"), DataFrame; missingstring="NA");

# ╔═╡ 82540a50-7e36-42e2-bba1-73ed4e6a94b2
function nes_year(yr)
	d = dropmissing(nes[nes.year .== yr, [:rvote, :dvote, :female, :black, :income]])
	d[d.rvote .+ d.dvote .== 1, :]
end

# ╔═╡ 7f32e966-1370-4e3e-bb38-3bdf5c9bc74e
glm_vote(d) = glm(@formula(rvote ~ female + black + income), d, Binomial(), LogitLink())

# ╔═╡ dfbc2399-2814-4bb7-94f0-8cdfd90c3f69
md" ###### Figure 14.12: maximum likelihood fits for 1960 to 1972. In 1964 none of the 87 Black respondents supported the Republican candidate, so the estimate for black goes to −∞; the finite value shown depends on when the fitting stops. The 1968 subset has 847 respondents here against 876 in the book, so its estimates differ somewhat."

# ╔═╡ 150d6c02-d1e3-446d-a002-9c46bedb2d74
let
	rows = map((1960, 1964, 1968, 1972)) do yr
		d = nes_year(yr)
		m = glm_vote(d)
		c, s = round.(coef(m); digits=2), round.(stderror(m); digits=2)
		(year = yr, n = nrow(d), black_rep = "$(sum(d.rvote[d.black .== 1]))/$(sum(d.black))",
			Intercept = "$(c[1]) ($(s[1]))", female = "$(c[2]) ($(s[2]))", black = "$(c[3]) ($(s[3]))", income = "$(c[4]) ($(s[4]))")
	end
	DataFrame(collect(rows))
end

# ╔═╡ 8f5adc40-454f-48be-a07b-35d02c4b13ef
md" ###### Figure 14.13: the profile likelihood of the black coefficient in 1964, with the other coefficients at their maximum likelihood estimates. It keeps rising towards −∞."

# ╔═╡ affb7c0b-cdef-4710-84f7-1dc9375ca286
let
	d = nes_year(1964)
	c = coef(glm_vote(d))
	loglik(b) = sum(let η = c[1] + c[2] * d.female[i] + b * d.black[i] + c[4] * d.income[i]
		d.rvote[i] == 1 ? -log1p(exp(-η)) : -log1p(exp(η)) end for i in 1:nrow(d))
	b = LinRange(-20, 2, 200)
	ll = loglik.(b)
	f = Figure(; size=(700, 400))
	ax = Axis(f[1, 1]; xlabel="Coefficient of black", ylabel="Likelihood", yticksvisible=false, yticklabelsvisible=false)
	lines!(ax, b, exp.(ll .- maximum(ll)); color=:black)
	ylims!(ax, 0, nothing)
	f
end

# ╔═╡ 1284bfd5-9e9b-4f81-b936-03ccfeaf6fa2
md" ###### The four coefficients for each election 1952 to 2000, by maximum likelihood (GLM) and with Stan and the default priors:"

# ╔═╡ 87090bfc-eb13-4d2c-8551-eace659a1409
vote_by_year = let
	rows = []
	for yr in 1952:4:2000
		d = nes_year(yr)
		m = glm_vote(d)
		fit = fit_logit(d, :rvote, [:female, :black, :income]; seed=yr)
		for (k, p) in enumerate(["Intercept", "female", "black", "income"])
			push!(rows, (year = yr, coefficient = p, glm = coef(m)[k], glm_se = stderror(m)[k],
				stan = median(fit.post[:, p]), stan_sd = mad(fit.post[:, p])))
		end
	end
	DataFrame(rows)
end;

# ╔═╡ 0c4080c9-1e34-494e-a14a-7162a541cf60
md" ###### 1964 in both fits: the default prior keeps the black coefficient finite and leaves the others almost unchanged."

# ╔═╡ 52c9c343-9849-439b-9982-dd06487e80db
vote_by_year[vote_by_year.year .== 1964, :]

# ╔═╡ e64af5c8-8f55-4f97-aacf-1ab17d98b82e
md" ###### Figure 14.14: the coefficients (± 1 standard error) by year; top row GLM, bottom row Stan with the default priors. The GLM estimate for black in 1964 is off the scale of its panel."

# ╔═╡ e70411c5-f8d5-4cc1-85e0-aa8726b30f2d
let
	f = Figure(; size=(1200, 600))
	for (j, p) in enumerate(["Intercept", "female", "black", "income"])
		d = vote_by_year[vote_by_year.coefficient .== p, :]
		lims = extrema([d.stan .- d.stan_sd; d.stan .+ d.stan_sd]) .+ (-0.5, 0.5)
		for (i, (est, se, label)) in enumerate(((:glm, :glm_se, "GLM"), (:stan, :stan_sd, "Stan")))
			ax = Axis(f[i, j]; title=i == 1 ? p : "", xlabel=i == 2 ? "Year" : "", ylabel=j == 1 ? "Coefficient ($label)" : "")
			hlines!(ax, [0]; color=:grey, linestyle=:dot)
			rangebars!(ax, d.year, d[:, est] .- d[:, se], d[:, est] .+ d[:, se]; color=:black)
			scatter!(ax, d.year, d[:, est]; color=:black, markersize=6)
			ylims!(ax, lims...)
		end
	end
	f
end

# ╔═╡ Cell order:
# ╠═ee1aefe2-4dee-4003-9914-4bd1bf5b31fc
# ╠═33208baf-b411-4824-9344-a2cd3cf6322d
# ╠═06bd4791-8ca6-4f53-8dea-a0dc1691b298
# ╟─ab333c5f-fdec-4cfc-bb03-f93510550617
# ╟─5b40b8c7-b3b0-4f7b-ad21-e38f139117f5
# ╟─22e3516f-ef2b-4ee8-8143-e6065881b5a0
# ╟─ed63a591-3933-410c-805c-06452f6080c0
# ╠═9245df22-e509-4b98-8d5f-cd0537a50d54
# ╠═4c0fdb70-0b50-425d-aaba-8054cbff7c98
# ╠═b17e626d-c5b9-4a3e-9376-f25a81f24abc
# ╠═dcd0ba1b-aab1-4d6b-a1ab-a932079f03e1
# ╠═648e34ce-90c7-4294-860e-129c2728590f
# ╠═cb284ba7-2c67-4c71-99eb-84f9c076f41c
# ╠═f0e82e24-c3c2-4991-833e-01160bd3b482
# ╟─f2c29b7e-12da-49a8-ba70-8a635fe2a191
# ╠═1cfe1613-4877-447f-8f8f-3f4aa654a4ca
# ╠═40f156fd-bfe9-499c-aa54-417bc388b580
# ╠═c61cdb4a-b252-4bef-a8c6-ac69b0e1d085
# ╟─7ebc4293-a4d7-4a0e-ac80-a4996c191229
# ╟─bb1ada71-fefd-40c2-8b2a-864f1966ecdf
# ╠═c4561dbf-1dea-48c5-88b4-10891e3187c7
# ╠═0e181914-74dc-4558-8565-e178913bdc61
# ╟─fa294b00-e982-4963-b142-10894bff7a4e
# ╠═cce9217b-4c17-4846-9cd8-d14661cc3012
# ╟─54488800-2e9a-40fb-a539-834526649447
# ╠═1f0ca703-282e-4790-bdd5-499fa3a99583
# ╠═34927a8c-1890-4b31-b0ae-c64ddfa489fe
# ╠═20a25017-f491-4a56-a6d5-07d1dae5c0b6
# ╟─2eed5eae-e8a6-4fd6-af02-95601eca9b51
# ╠═a6d7c845-f703-4420-823a-eb5c37af16ef
# ╠═818ac363-5e98-4f73-be5f-38836e0bc9b2
# ╟─f4d456e8-329b-41fc-834b-8eb5c16a034b
# ╠═6ba948e2-7415-4aaf-89bc-d1eba1fc79c7
# ╠═af32cfbb-95c4-446a-aded-6538f2c8979d
# ╟─4fdbfb1b-2a7b-496c-b798-6440bc051de7
# ╠═311dd5a2-b99f-4e0c-9387-950b8f080477
# ╟─5ea2e14f-5729-4abf-9160-cd29515ae47b
# ╠═27e7bbbf-e73f-4b21-ac8f-b1ec2db31091
# ╟─4054fd05-9ea0-4574-8195-bb77c5464599
# ╠═23155871-615d-41fb-a219-278afc1c9b0b
# ╟─91957b95-e350-4dea-aaae-48629ed8c9b1
# ╠═cfe0d0eb-a797-4e71-a24b-eba7145efb5b
# ╟─fd192bd1-aef3-40d0-b210-f1bf10168d88
# ╠═221e4c59-0f1a-406e-b0d2-c3fb134b219a
# ╠═4dd2f34a-e27e-4bda-8953-fd3302af1005
# ╠═c5efb07b-a968-4753-965f-0a3a14e4b91f
# ╠═cbbbe004-71d2-4c8f-a2ab-e242289343b1
# ╟─2cc07cfd-4c2a-464b-8dab-3bb969907ab3
# ╠═0716043b-9abb-43f9-b6b0-e1a0e6557207
# ╟─bf3d0cd1-085b-4fdc-b691-b948d4e2d087
# ╠═74b99195-36b7-4e25-b475-7295559f7a02
# ╟─9aa3afd5-9673-4efd-958a-13c468c832ad
# ╠═e0297688-f0c1-40a6-8151-604bc9fc6c48
# ╟─007018ea-3809-4004-8fa2-c628bacb091d
# ╠═7d79c811-d7e9-4f4d-9924-5a5526f1c152
# ╠═82540a50-7e36-42e2-bba1-73ed4e6a94b2
# ╠═7f32e966-1370-4e3e-bb38-3bdf5c9bc74e
# ╟─dfbc2399-2814-4bb7-94f0-8cdfd90c3f69
# ╠═150d6c02-d1e3-446d-a002-9c46bedb2d74
# ╟─8f5adc40-454f-48be-a07b-35d02c4b13ef
# ╠═affb7c0b-cdef-4710-84f7-1dc9375ca286
# ╟─1284bfd5-9e9b-4f81-b936-03ccfeaf6fa2
# ╠═87090bfc-eb13-4d2c-8551-eace659a1409
# ╟─0c4080c9-1e34-494e-a14a-7162a541cf60
# ╠═52c9c343-9849-439b-9982-dd06487e80db
# ╟─e64af5c8-8f55-4f97-aacf-1ab17d98b82e
# ╠═e70411c5-f8d5-4cc1-85e0-aa8726b30f2d
