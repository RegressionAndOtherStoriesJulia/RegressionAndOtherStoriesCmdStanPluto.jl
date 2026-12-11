### A Pluto.jl notebook ###
# v0.19.36

using Markdown
using InteractiveUtils

# ╔═╡ 8442b25c-8331-4b77-82d7-c0a1089478f2
using Pkg

# ╔═╡ 230cfec1-1749-432e-95e1-5e498c23b2fe
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 7d2229ba-483a-417b-9ef7-2bf81fd71944
begin
	# Specific to this notebook
    using GLM

	# Graphics related
    using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 6d0bb5ac-efc0-445a-aded-ec69fee95019
md"### See chapter 4 in Regression and Other Stories."

# ╔═╡ c0658351-3395-46a4-b711-98fd5988893f
md" ###### Widen the notebook."

# ╔═╡ 659d2b04-a03e-4faa-b818-1ae53b219f85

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

# ╔═╡ 169b41f7-7825-4abf-ae2b-e076e634b58c
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 9ead40d7-e641-4c93-bacd-bfe164b77417
md" #### 4.1 Sampling distributions and generative models."

# ╔═╡ 072d2912-363e-4d66-9f6f-241518b0349e
begin
	Random.seed!(1)
	a = 1.0
	b = 2.0
	x = LinRange(-2, 2, 100)
	y = a .+ b .* x .+ rand(Normal(0.0, 0.2), 100)
end;

# ╔═╡ ac86e192-f1f1-4722-85a6-89d95a8f7265
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Linear regression")
	scatter!(x, y)
	lines!(x, a .+ b .* x; color=:darkred)
	text!(0, -2; text="yᵢ = 1.0 + 2.0 * xᵢ + ϵᵢ", fontsize=20)
	current_figure()
end

# ╔═╡ 7301c69b-815c-4b77-83e6-ea561a1364a5
stan4_1 = "
data {
	int N;
	vector[N] x;
	vector[N] y;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0.0, 1.5);
	b ~ normal(1.0, 1.5);
	sigma ~ exponential(1);
	mu = a + b * x;
	y ~ normal(mu, sigma);
}";

# ╔═╡ 4b8268e2-9665-402e-b60d-e1465f39e417
let
	data = (N = length(x), x = x, y = y)
	global m4_1s = StanModel("m4.1s", stan4_1)
	global fit4_1s = stan(m4_1s, Sample(); data)
	fit_summary(fit4_1s)
end

# ╔═╡ acafb529-bda5-4814-a56d-5445894a2f19
begin
	post4_1s = posterior_df(fit4_1s)
	ms4_1s = model_summary(post4_1s, [:a, :b, :sigma])
end

# ╔═╡ 4fd36f4b-28d1-47f2-a803-f8727e078484
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Posterior distribution of a")
	density!(post4_1s.a)
	ax = Axis(f[1, 2]; title="Posterior distribution of b")
	density!(post4_1s.b)
	ax = Axis(f[1, 3]; title="Posterior distribution of sigma")
	density!(post4_1s.sigma)
	current_figure()
end

# ╔═╡ bb7a65ba-0003-4d5c-abe1-19e6f6820f06
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Linear regression")
	scatter!(x, y)
	lines!(x, summary_value(ms4_1s, :a, :mean) .+ summary_value(ms4_1s, :b, :mean) .* x; color=:darkred)
	mean_a = round(summary_value(ms4_1s, :a, :mean); digits=2)
	mean_b = round(summary_value(ms4_1s, :b, :mean); digits=2)
	mean_σ = round(summary_value(ms4_1s, :sigma, :mean); digits=2)
	text!(0, -2; text="y = $(mean_a) + $(mean_b) x,  σ = $(mean_σ)", fontsize=20)
	current_figure()
end

# ╔═╡ 8342a3bd-1ffb-470b-be32-d3d8db1eedc2
md" #### 4.2 Estimates, standard errors, and confidence intervals."

# ╔═╡ edb83342-1518-4938-afca-b9981bfe6c48
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Sampling distribution of b (revisited)")
	b̂ = summary_value(ms4_1s, :b, :mean)
	σ̂ = summary_value(ms4_1s, :b, :std)
	x = LinRange(b̂ - 4σ̂ , b̂ + 4σ̂, 100)
	y = pdf.(Normal(b̂, σ̂), x)
	ylims!(ax, [0, maximum(y) + 1.0])
	ax.xticks = b̂ - 3σ̂ : σ̂ : b̂ + 3σ̂
	ax.xtickformat = xs -> ["$(i) s.e." for i in -3:3]
	lines!(x, y)
	vlines!(ax, b̂; ymax=maximum(y)/(maximum(y) + 1.0), color=:grey)
	vlines!(ax, b̂-σ̂; ymax=pdf.(Normal(b̂, σ̂), b̂-σ̂)/(maximum(y) + 1.0), color=:grey)
	vlines!(ax, b̂+σ̂; ymax=pdf.(Normal(b̂, σ̂), b̂+σ̂)/(maximum(y) + 1.0), color=:grey)
	text!(b̂-0.008, 7.5; text="b ±  1 s.e.", fontsize=20)
	x1 = range(b̂ - σ̂ , b̂ + σ̂; length=60)
	band!(x1, fill(0, length(x1)), pdf.(Normal(b̂, σ̂), x1); color = (:blue, 0.25))
	f
end

# ╔═╡ 47c24a34-c8fb-4909-8de6-f46c36fbda56
let
	# 100 estimates from the sampling distribution normal(6, 4), each with its
	# 50% (± 0.67 s.e.) and 95% (± 2 s.e.) interval
	μ, σ, n = 6, 4, 100
	est = rand(Xoshiro(2), Normal(μ, σ), n)
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Simulation", ylabel="Estimate, 50%, and 95% confidence interval")
	hlines!(ax, μ; color=:grey)
	rangebars!(ax, 1:n, est .- 2σ, est .+ 2σ; color=:black, linewidth=1)
	rangebars!(ax, 1:n, est .- 0.67σ, est .+ 0.67σ; color=:black, linewidth=3)
	scatter!(ax, 1:n, est; color=:black, markersize=6)
	f
end

# ╔═╡ 0890feea-2432-4472-b36e-54a36b2c02f9
let
	n = 1000
	yes = 700
	no = n - yes
	est = yes/n
	se = sqrt(est * (1 - est)/n)
	
	(estimate = est, se = se, int_95 = est .+ quantile.(Normal(0, 1), [0.025, 0.975]) * se)
end

# ╔═╡ 3d2b0416-8510-463d-9ed0-a598085d9918
let
	y = [35, 34, 38, 35, 37]
	n = length(y)
	est = mean(y)
	se = std(y)/sqrt(n)
	int_50 = est .+ quantile.(TDist(n-1), [0.25, 0.75]) * se
	int_95 =  est .+ quantile.(TDist(n-1), [0.025, 0.975]) * se
	
	(estimate = est, se = se, int_50 = int_50, int_95 = int_95)
end

# ╔═╡ 4be6f3e8-1391-4f3a-9b13-0f8537b92a34
df_poll = CSV.read(ros_datadir("Death", "polls.csv"), DataFrame)

# ╔═╡ 886c48b5-c6ee-4a2e-b156-ba33217cc39d
begin
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Death penalty opinions", xlabel="Year", ylabel="Percentage support for the death penalty")
	scatter!(df_poll.year, df_poll.support .* 100)
	err_lims = [100(sqrt(df_poll.support[i]*(1-df_poll.support[i])/1000)) for i in 1:nrow(df_poll)]
	errorbars!(df_poll.year, df_poll.support .* 100, err_lims, color = :red)
	f
end

# ╔═╡ 769e98f4-f771-4084-9805-c93eaf95f934
md" ### 4.3 Bias and unmodeled uncertainty."

# ╔═╡ b810964a-deb9-41fd-963e-7e6b21005417
md" ### 4.4 Statistical significance, hypothesis testing, and statistical errors."

# ╔═╡ a6d4b0bd-acf2-45af-90c9-36c330439179
md" ### 4.5 Problems with the concept of statistical significance."

# ╔═╡ e96d3afa-6a33-49a4-bd11-8d4a248d4fe5
md" ### 4.6 Example of hypothesis testing: 55,000 residents need your help!"

# ╔═╡ 6f35948d-963c-43ce-85d2-9450b4416093
md" ### 4.7 Moving beyond hypothesis testing."

# ╔═╡ 33d9c942-cc08-41fc-b18e-d77c9c6ec114
md" The densities below are posterior distributions from the Stan fit. With this much data and weak priors they are close to the sampling distributions of the estimates."

# ╔═╡ f85fc791-08c1-4ecf-bbf3-c531d3de704f
md" Coverage of the intervals in many more simulations."

# ╔═╡ f46787a7-6751-45a3-8bc4-14cf3cefdd3c
let
	μ, σ = 6, 4
	est = rand(Xoshiro(3), Normal(μ, σ), 100_000)
	(coverage_50 = mean(abs.(est .- μ) .< 0.67σ), coverage_95 = mean(abs.(est .- μ) .< 2σ))
end

# ╔═╡ fe3c47c3-769e-4fa2-a62f-422b5132eb95
md" #### A proportion when y = 0: add 2 successes and 2 failures."

# ╔═╡ 0472a493-bf8e-4fb5-a391-70b81e5b0fcb
let
	y, n = 0, 75
	p̂ = (y + 2) / (n + 4)
	se = sqrt(p̂ * (1 - p̂) / (n + 4))
	(estimate = p̂, se = se, int_95 = clamp.(p̂ .+ [-2, 2] .* se, 0, 1))
end

# ╔═╡ b9200bf7-2a25-413a-a7ba-94652efe910c
md" #### Standard error of a comparison: the gender gap."

# ╔═╡ d9b9e02a-422d-46e5-ba8b-52f8a89e685a
let
	se_men = sqrt(0.57 * 0.43 / 400)
	se_women = sqrt(0.45 * 0.55 / 600)
	(gap = 0.57 - 0.45, se = sqrt(se_men^2 + se_women^2))
end

# ╔═╡ 2e440da2-da93-4d65-b88c-b6a0fcefe120
md" #### Discrete data: number of dogs per adult, and in a city of 1 million adults."

# ╔═╡ 78c3d396-6a4a-4bce-9f24-aae4125e2264
let
	y = vcat(fill.(0:4, [600, 300, 50, 30, 20])...)
	n = length(y)
	est = mean(y)
	se = std(y) / sqrt(n)
	int_95 = est .+ quantile.(TDist(n - 1), [0.025, 0.975]) * se
	(estimate = est, se = se, int_95 = int_95, dogs_in_city = 1_000_000 .* int_95)
end

# ╔═╡ f454f920-f435-49ff-9995-cdcd61ad0f33
md" #### Change in support for the death penalty, from 80% ± 1.3% to 74% ± 1.4%."

# ╔═╡ 65b5ec6c-a9c6-4183-835d-af35059f51cc
(difference = 80 - 74, se = sqrt(1.3^2 + 1.4^2))

# ╔═╡ 2f5291a0-8ea9-4a49-afe3-35bf71adac0a
md" #### Weighted average of survey estimates. The population sizes N (millions of adults) are only illustrative."

# ╔═╡ f279d2b1-edd4-49e6-a2a5-3c77f225d9ea
let
	N = [52, 69, 50]
	p = [0.55, 0.61, 0.38]
	se = [0.02, 0.03, 0.03]
	W = N / sum(N)
	weighted_avg = sum(W .* p)
	se_weighted_avg = sqrt(sum((W .* se) .^ 2))
	(weighted_avg = weighted_avg, se = se_weighted_avg,
		interval_95 = weighted_avg .+ [-2, 2] .* se_weighted_avg)
end

# ╔═╡ ae4f67a8-dddb-4d40-9936-ac2501202182
md" Standard error of a proportion near 0.5 in a survey of 600 and of 60,000 people. The second is precise only about sampling error; other errors, such as nonresponse, are much larger."

# ╔═╡ f208e7fe-2552-43b7-a78c-39cd809862e0
(se_600 = 0.5 / sqrt(600), se_60000 = 0.5 / sqrt(60_000))

# ╔═╡ d3aed84b-c9f3-4464-830b-de1aa2d19b59
md" #### 8 heads in 20 coin tosses: less than 2 standard errors from 50%."

# ╔═╡ e512f637-c72b-412a-9a2f-d0d21ac804ae
(proportion = 8 / 20, se = sqrt(0.5 * 0.5 / 20))

# ╔═╡ addaa6e2-77eb-441a-a15e-b5efb7c856f1
md" #### Comparing two groups: simulated cholesterol levels in a treatment and a control group."

# ╔═╡ 1f5d7eba-9d48-45e2-82f1-8433cc3dd58c
let
	rng = Xoshiro(4)
	n_T, n_C = 50, 50
	y_T = rand(rng, Normal(190, 30), n_T)
	y_C = rand(rng, Normal(200, 30), n_C)
	θ̂ = mean(y_T) - mean(y_C)
	se = sqrt(var(y_T) / n_T + var(y_C) / n_C)
	df = n_C + n_T - 2
	(θ̂ = θ̂, se = se, int_95 = θ̂ .+ quantile.(TDist(df), [0.025, 0.975]) .* se,
		p_value = 2 * (1 - cdf(TDist(df), abs(θ̂) / se)))
end

# ╔═╡ 699f35b5-9304-4ac4-93fa-e2de88063b79
md" This section is a discussion; it has no computations."

# ╔═╡ 4a9d4b76-7ce3-48f8-9431-fba5b1b3284c
md" #### Vote tallies after 600, 1200, 2444, 3444, 4444 and 5553 votes (figure 4.4 shows a subset)."

# ╔═╡ 4ae91264-31e4-4f8b-9b7c-23b2965c93a1
coop = CSV.read(ros_datadir("Coop", "coop.csv"), DataFrame)

# ╔═╡ e39595de-de99-452c-9ab9-5f9b0d802a78
coop_stats = let
	voters = [600, 1200, 2444, 3444, 4444, 5553]
	votes = Matrix(coop[:, 2:7])
	# Votes in each stage of the count
	extras = hcat(votes[:, 1], diff(votes; dims=2))
	extras_voters = vcat(voters[1], diff(voters))
	total = votes[:, 6]
	p̂ = total ./ voters[end]
	actual = [std(extras[i, :] ./ extras_voters) for i in 1:nrow(coop)]
	expected = [sqrt(mean(p̂[i] * (1 - p̂[i]) ./ extras_voters)) for i in 1:nrow(coop)]
	(; voters, votes, extras, extras_voters, total, actual, expected)
end

# ╔═╡ 0e53f02d-2431-4345-8102-85eb3913a75b
function coop_grid(props, title)
	s = coop_stats
	f = Figure(; size=(1100, 550))
	Label(f[0, 1:4], title; fontsize=18, font=:bold)
	for (j, i) in enumerate(sortperm(s.total; rev=true)[1:8])
		ax = Axis(f[fldmod1(j, 4)...]; title=coop.candidate[i], xticks=0:2000:4000, yticks=[0, 0.3])
		limits!(ax, 0, 1.05 * s.voters[end], 0, 0.59)
		lines!(ax, s.voters, props[i, :]; color=:black)
	end
	f
end

# ╔═╡ 6fdb1aa5-0141-45bc-9cd1-f58881d535aa
coop_grid(coop_stats.votes ./ coop_stats.voters', "Proportion of the votes counted so far (figure 4.5)")

# ╔═╡ 4ccf21f8-97e9-49b1-9726-fd54acf22c1c
coop_grid(coop_stats.extras ./ coop_stats.extras_voters', "Proportion of the votes in each stage of the count (figure 4.6)")

# ╔═╡ da68bdf6-0dfe-4a57-8dc4-de2f4ae9edea
let
	s = coop_stats
	f = Figure(; size=(800, 500))
	ax = Axis(f[1, 1]; title="Figure 4.7", xlabel="total # of votes for the candidate",
		ylabel="sd of separate vote proportions")
	limits!(ax, 0, 1.05 * maximum(s.total), 0, 1.08 * maximum(s.actual))
	scatter!(ax, s.total, s.actual; color=:white, strokecolor=:black, strokewidth=1,
		label="actual")
	scatter!(ax, s.total, s.expected; color=:black, label="expected if voters come at random")
	axislegend(ax; position=:rt)
	f
end

# ╔═╡ 7c0cc928-b76c-48b1-87f5-4eff24a9ba6d
md" #### χ² tests: for each candidate (2 × 6 table, 5 degrees of freedom; low p-values here are the lower tail), and for the whole 27 × 6 table."

# ╔═╡ b0a77891-89e4-41c2-be7b-86b4597bdb3e
let
	s = coop_stats
	n = s.extras_voters
	chisq = map(1:nrow(coop)) do i
		observed = [s.extras[i, :]'; (n .- s.extras[i, :])']
		p = sum(s.extras[i, :]) / sum(n)
		expected = [(n .* p)'; (n .* (1 - p))']
		sum((observed .- expected) .^ 2 ./ expected)
	end
	pvalue = cdf.(Chisq(5), chisq)
	e = s.extras
	expected_all = sum(e; dims=2) * sum(e; dims=1) ./ sum(e)
	chisq_all = sum((e .- expected_all) .^ 2 ./ expected_all)
	df_all = (27 - 1) * (6 - 1)
	(pvalue_range = extrema(pvalue), below_0_1 = mean(pvalue .< 0.1),
		above_0_9 = mean(pvalue .> 0.9), chisq_all = chisq_all, df = df_all,
		sd = sqrt(2 * df_all))
end

# ╔═╡ 1ba89735-8a9a-4be8-a336-fcf1a9a9f8ea
md" This section is a discussion; it has no computations."

# ╔═╡ Cell order:
# ╟─6d0bb5ac-efc0-445a-aded-ec69fee95019
# ╟─c0658351-3395-46a4-b711-98fd5988893f
# ╠═659d2b04-a03e-4faa-b818-1ae53b219f85
# ╠═8442b25c-8331-4b77-82d7-c0a1089478f2
# ╠═230cfec1-1749-432e-95e1-5e498c23b2fe
# ╟─169b41f7-7825-4abf-ae2b-e076e634b58c
# ╠═7d2229ba-483a-417b-9ef7-2bf81fd71944
# ╟─9ead40d7-e641-4c93-bacd-bfe164b77417
# ╟─33d9c942-cc08-41fc-b18e-d77c9c6ec114
# ╠═072d2912-363e-4d66-9f6f-241518b0349e
# ╠═ac86e192-f1f1-4722-85a6-89d95a8f7265
# ╠═7301c69b-815c-4b77-83e6-ea561a1364a5
# ╠═4b8268e2-9665-402e-b60d-e1465f39e417
# ╠═acafb529-bda5-4814-a56d-5445894a2f19
# ╠═4fd36f4b-28d1-47f2-a803-f8727e078484
# ╠═bb7a65ba-0003-4d5c-abe1-19e6f6820f06
# ╟─8342a3bd-1ffb-470b-be32-d3d8db1eedc2
# ╠═edb83342-1518-4938-afca-b9981bfe6c48
# ╠═47c24a34-c8fb-4909-8de6-f46c36fbda56
# ╟─f85fc791-08c1-4ecf-bbf3-c531d3de704f
# ╠═f46787a7-6751-45a3-8bc4-14cf3cefdd3c
# ╠═0890feea-2432-4472-b36e-54a36b2c02f9
# ╟─fe3c47c3-769e-4fa2-a62f-422b5132eb95
# ╠═0472a493-bf8e-4fb5-a391-70b81e5b0fcb
# ╟─b9200bf7-2a25-413a-a7ba-94652efe910c
# ╠═d9b9e02a-422d-46e5-ba8b-52f8a89e685a
# ╠═3d2b0416-8510-463d-9ed0-a598085d9918
# ╟─2e440da2-da93-4d65-b88c-b6a0fcefe120
# ╠═78c3d396-6a4a-4bce-9f24-aae4125e2264
# ╠═4be6f3e8-1391-4f3a-9b13-0f8537b92a34
# ╠═886c48b5-c6ee-4a2e-b156-ba33217cc39d
# ╟─f454f920-f435-49ff-9995-cdcd61ad0f33
# ╠═65b5ec6c-a9c6-4183-835d-af35059f51cc
# ╟─2f5291a0-8ea9-4a49-afe3-35bf71adac0a
# ╠═f279d2b1-edd4-49e6-a2a5-3c77f225d9ea
# ╟─769e98f4-f771-4084-9805-c93eaf95f934
# ╟─ae4f67a8-dddb-4d40-9936-ac2501202182
# ╠═f208e7fe-2552-43b7-a78c-39cd809862e0
# ╟─b810964a-deb9-41fd-963e-7e6b21005417
# ╟─d3aed84b-c9f3-4464-830b-de1aa2d19b59
# ╠═e512f637-c72b-412a-9a2f-d0d21ac804ae
# ╟─addaa6e2-77eb-441a-a15e-b5efb7c856f1
# ╠═1f5d7eba-9d48-45e2-82f1-8433cc3dd58c
# ╟─a6d4b0bd-acf2-45af-90c9-36c330439179
# ╟─699f35b5-9304-4ac4-93fa-e2de88063b79
# ╟─e96d3afa-6a33-49a4-bd11-8d4a248d4fe5
# ╟─4a9d4b76-7ce3-48f8-9431-fba5b1b3284c
# ╠═4ae91264-31e4-4f8b-9b7c-23b2965c93a1
# ╠═e39595de-de99-452c-9ab9-5f9b0d802a78
# ╠═0e53f02d-2431-4345-8102-85eb3913a75b
# ╠═6fdb1aa5-0141-45bc-9cd1-f58881d535aa
# ╠═4ccf21f8-97e9-49b1-9726-fd54acf22c1c
# ╠═da68bdf6-0dfe-4a57-8dc4-de2f4ae9edea
# ╟─7c0cc928-b76c-48b1-87f5-4eff24a9ba6d
# ╠═b0a77891-89e4-41c2-be7b-86b4597bdb3e
# ╟─6f35948d-963c-43ce-85d2-9450b4416093
# ╟─1ba89735-8a9a-4be8-a336-fcf1a9a9f8ea
