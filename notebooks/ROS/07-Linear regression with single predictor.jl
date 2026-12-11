### A Pluto.jl notebook ###
# v0.19.36

using Markdown
using InteractiveUtils

# ╔═╡ 2b08cf3d-a148-4981-a389-2abfdc622bf7
using Pkg

# ╔═╡ 8bc74cd1-8b1c-4d02-94cf-105dab72a6f0
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ a28841db-e3f9-4c90-8b7b-144814616800
begin
	# Specific to this notebook
    using GLM
	using Statistics

	# Graphics related
    using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ f39782c5-a0d0-4546-9e0d-bd0ff6eeaa95
md"## See chapter 7 in Regression and Other Stories."

# ╔═╡ 92ce35e9-ac0a-4f56-a4f8-0649545f4fcf
md" ##### Widen the notebook."

# ╔═╡ ac149089-83e8-45f3-9f64-e55fcab01c5f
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

# ╔═╡ 7cb5adb7-fefd-44b5-b60e-37eafdd1e6a0
md"##### A typical set of Julia packages to include in notebooks."

# ╔═╡ a8d7b228-2f7a-434b-b56d-630ae574e233
md"### 7.1 Example: Predicting presidential vote from the economy."

# ╔═╡ eb645d53-9b17-4361-8d21-8d177c0f3393
hibbs = CSV.read(ros_datadir("ElectionsEconomy", "hibbs.csv"), DataFrame)

# ╔═╡ 2c099d92-5e66-42ae-a00e-e80b3ad540b2
hibbs_lm = lm(@formula(vote ~ growth), hibbs)

# ╔═╡ 8be7f5f7-8ccd-48ce-a097-265ad080eb64
residuals(hibbs_lm)

# ╔═╡ 9481b5e3-6128-4453-8e9f-47a7348046b9
mad(residuals(hibbs_lm))

# ╔═╡ 077cad7f-a2dd-47ef-90dc-96e73819be96
std(residuals(hibbs_lm))

# ╔═╡ 896816d9-6885-44d8-88a6-e4479e39068e
coef(hibbs_lm)

# ╔═╡ 480baf32-0f8b-4fd3-9712-99fa31456f78
let
	â = round(summary_value(ms7_1s, :a, :median); digits=1)
	b̂ = round(summary_value(ms7_1s, :b, :median); digits=1)
	fig = Figure(; size=default_figure_resolution)
	xlabel = "Average recent growth in personal income [%]"
	ylabel = "Incumbent party's vote share [%]"
	ax = Axis(fig[1, 1]; title="Forecasting the election from the economy", xlabel, ylabel)
	for (ind, yr) in enumerate(hibbs.year)
		text!(hibbs.growth[ind], hibbs.vote[ind]; text="$(yr)", fontsize=10)
	end
	x = LinRange(minimum(hibbs.growth), maximum(hibbs.growth), 100)
	ax = Axis(fig[1, 2]; title="Data and linear fit", xlabel, ylabel)
	scatter!(hibbs.growth, hibbs.vote)
	lines!(x, coef(hibbs_lm)[1] .+ coef(hibbs_lm)[2] .* x; color=:darkred)
	text!(2.0, 48; text="y = $(â) + $(b̂) x")
	fig
end

# ╔═╡ 21b35727-bce3-432c-a7bf-30c08be527da
stan7_1 = "
data {
	int<lower=1> N;      // total number of observations
	vector[N] growth;    // Independent variable: growth
	vector[N] vote;      // Dependent variable: votes 
}
parameters {
	real b;              // Coefficient independent variable
	real a;              // Intercept
	real<lower=0> sigma; // dispersion parameter
}
model {
	vector[N] mu;

	// priors including constants
	a ~ normal(50, 20);
	b ~ normal(2, 10);
  	sigma ~ exponential(1 / sd(vote));  // scaled to the data, as in rstanarm

	mu = a + b * growth;

	// likelihood including constants
	vote ~ normal(mu, sigma);
}";

# ╔═╡ 17eea6aa-8993-4c04-be06-80100d6d9be4
let
	data = (N=nrow(hibbs), vote=hibbs.vote, growth=hibbs.growth)
	global m7_1s = StanModel("hibbs", stan7_1)
	global fit7_1s = stan(m7_1s, Sample(); data)
	fit_summary(fit7_1s)
end

# ╔═╡ 28f6f692-65a1-4b97-825b-62ba6d734244
md"
!!! note

Sometimes I hide or show the output logs. To show them, click on the little circle with 3 dots visible in the top right of the input cell if the cursor is in there. Try it!"

# ╔═╡ 527228aa-3276-47b1-b820-9f7e7be99837
begin
	 post7_1s = posterior_df(fit7_1s)
	 ms7_1s = model_summary(post7_1s, [:a, :b, :sigma])
 end

# ╔═╡ 85766eab-6a2e-488f-a3a7-294465bd81c8
trankplot(post7_1s, "b")

# ╔═╡ 50ce2c67-6b33-4c22-afdc-0459154bd64e
let
	growth_range = LinRange(minimum(hibbs.growth), maximum(hibbs.growth), 200)
	votes = mean.(link(post7_1s, (r,x) -> r.a + x * r.b, growth_range))

	fig = Figure(; size=default_figure_resolution)
	xlabel = "Average growth personal income [%]"
	ylabel="Incumbent's party vote share"
	ax = Axis(fig[1, 1]; title="Regression line based on 4000 posterior samples", 
		subtitle = "(grey lines are based on first 200 draws of :a and :b)",
		xlabel, ylabel)
	for i in 1:200
		lines!(growth_range, post7_1s.a[i] .+ post7_1s.b[i] .* growth_range, color = :lightgrey)
	end
	scatter!(hibbs.growth, hibbs.vote)
	lines!(growth_range, votes, color = :red)
	fig
end

# ╔═╡ 2559d7d6-400c-44ed-afd6-6572ce50ac44
forecast_2016 = let
	â = summary_value(ms7_1s, :a, :median)
	b̂ = summary_value(ms7_1s, :b, :median)
	σ̂ = summary_value(ms7_1s, :sigma, :median)
	prediction = â + b̂ * 2.0
	(prediction = round(prediction; digits=1), sigma = round(σ̂; digits=1),
		prob_Clinton_wins = round(1 - cdf(Normal(prediction, σ̂), 50); digits=2))
end

# ╔═╡ cae9dea3-010e-48f9-b45f-1230b4456031
let
	(; prediction, sigma, prob_Clinton_wins) = forecast_2016
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Probability forecast of Hillary Clinton vote share in 2016,\nbased on 2% rate of economic growth",
		xlabel="Clinton share of the two-party vote [%]", yticksvisible=false, yticklabelsvisible=false)
	x_range = LinRange(37, 68, 200)
	lines!(x_range, pdf.(Normal(prediction, sigma), x_range))
	x1 = range(50, 68; length=200)
	band!(x1, fill(0, length(x1)), pdf.(Normal(prediction, sigma), x1); color=(:grey, 0.75))
	text!(51, 0.02; text="Predicted\n$(round(Int, 100prob_Clinton_wins))% chance\nof Clinton victory", fontsize=13)
	f
end

# ╔═╡ 792dbc25-9c7f-4bea-8f67-830d1d9369d4
md" ### 7.2 Checking the model-fitting procedure using simulation."

# ╔═╡ ff398b3a-1689-458c-bb75-43ef649a4561
let
	a = 46.3
	b = 3.0
	sigma = 3.9
	x = hibbs.growth
	n = length(x)

	y = a .+ b .* x + rand(Normal(0, sigma), n)
	fake = DataFrame(x = x, y = y)

	data = (N=nrow(fake), vote=fake.y, growth=fake.x)
	global m7_2s = StanModel("fake", stan7_1)
	global fit7_2s = stan(m7_2s, Sample(); data)
	fit_summary(fit7_2s)
end

# ╔═╡ cf4e7277-514a-4338-b1b3-203399627701
begin
	post7_2s = posterior_df(fit7_2s)
	ms7_2s = model_summary(post7_2s, names(post7_2s))
end

# ╔═╡ 3c2905c3-071e-4f2c-bb4a-dcc322df9553
ms7_1s

# ╔═╡ f4d38b34-e3b8-454b-b4cd-0c381c5fa397
function sim(sm::StanModel)
	a = 46.3
	b = 3.0
	sigma = 3.9
	x = hibbs.growth
	n = length(x)
	y = a .+ b .* x + rand(Normal(0, sigma), n)
	fit_sim = stan(sm, Sample(); data=(N=n, vote=y, growth=x))
	ms = model_summary(posterior_df(fit_sim), [:a, :b, :sigma])
	b̂ = summary_value(ms, :b, :median)
	b_se = summary_value(ms, :b, :mad_sd)
	t_68 = quantile(TDist(n - 2), 0.84)
	t_95 = quantile(TDist(n - 2), 0.975)
	(
		b̂ = b̂,
		b_se = b_se,
		cover_68 = abs(b - b̂) < b_se,
		cover_95 = abs(b - b̂) < 2b_se,
		cover_68_t = abs(b - b̂) < t_68 * b_se,
		cover_95_t = abs(b - b̂) < t_95 * b_se
	)
end

# ╔═╡ 428e860e-973a-4154-959e-6294182b1065
m7_2_1s = StanModel("fake_sim", stan7_1);

# ╔═╡ b3787442-f109-42c5-a1a5-ec199054d3ff
sim(m7_2_1s)

# ╔═╡ 21dab61a-148d-4f99-ab7a-d006aa7bea62
# ╠═╡ show_logs = false
let
	n_fake = 100  # the book uses 1000
	sims = DataFrame([sim(m7_2_1s) for _ in 1:n_fake])
	(
		coverage_68 = mean(sims.cover_68),
		coverage_95 = mean(sims.cover_95),
		coverage_68_t = mean(sims.cover_68_t),
		coverage_95_t = mean(sims.cover_95_t)
	)
end

# ╔═╡ 8ff83066-3a60-46bb-8667-9cad0a7f9309
md"
!!! note
The book runs 1000 fake datasets. With Stan that takes a long time in a notebook, so this cell runs 100, which gives coverage to within a few percent. The logs of above cell are hidden; to show them, click on the little circle with 3 dots."

# ╔═╡ e2b8951a-59df-4066-b39e-aba71e3141d5
md" ### 7.3 Formulating comparisons as regression models."

# ╔═╡ 322e4310-102e-4d1a-8507-f30e69604d8f
stan7_3 = "
data {
	int N;
	vector[N] y;
}
parameters {
	real a;
	real<lower=0> sigma;
}
model {
	y ~ normal(a, sigma);
}
";

# ╔═╡ 21cfb523-a5be-4db9-a03b-0a5d149bff53
 begin
 	r₀ = [-0.3, 4.1, -4.9, 3.3, 6.4, 7.2, 10.7, -4.6, 4.7, 6.0, 1.1, -6.7, 10.2, 9.7, 5.6,
		1.7, 1.3, 6.2, -2.1, 6.5]
	[mean(r₀), std(r₀)/sqrt(length(r₀))]
 end

# ╔═╡ 8498471e-17d5-424a-aa83-822b59fd097c
begin
	Random.seed!(3)
	n₀ = 20
	y₀ = r₀
	fake_0 = DataFrame(y₀ = r₀)
	data_0 = (N = nrow(fake_0), y = fake_0.y₀)

	n₁ = 30
	y₁ = rand(Normal(8.0, 5.0), n₁)
	data_1 = (N = n₁, y = y₁)

	se_0 = std(y₀)/sqrt(n₀)
	se_1 = std(y₁)/sqrt(n₁)
	
	(diff=mean(y₁)-mean(y₀), se_0=se_0, se_1=se_1, se=sqrt(se_0^2 + se_1^2))
end

# ╔═╡ e96dbbf1-0775-44e2-bc7c-95d1bedf4cbb
# ╠═╡ show_logs = false
begin
	m7_3_0s = StanModel("fake_0", stan7_3)
	fit7_3_0s = stan(m7_3_0s, Sample(); data=data_0)
	fit_summary(fit7_3_0s)
end

# ╔═╡ 1f1d9ff2-a5ed-4872-a47e-d3d0d1302e3e
# ╠═╡ show_logs = false
begin
	m7_3_1s = StanModel("fake_1", stan7_3)
	fit7_3_1s = stan(m7_3_1s, Sample(); data=data_1)
	fit_summary(fit7_3_1s)
end

# ╔═╡ a1799c25-90f3-48a5-857c-3931b76c920d
md" 
!!! note

In above cells, the logs are hidden."

# ╔═╡ 21a222f3-9aaf-429b-8458-bf28623287bd
begin
	post7_3_0s = posterior_df(fit7_3_0s)
	sm7_3_0s = model_summary(post7_3_0s, [:a, :sigma])
end

# ╔═╡ 38c38e2f-0c13-4a7b-a379-ddeeffbe6f80
begin
	post7_3_1s = posterior_df(fit7_3_1s)
	sm7_3_1s = model_summary(post7_3_1s, [:a, :sigma])
end

# ╔═╡ 0d5ff413-44b3-420d-807b-43c532c616f7
stan7_3_2 = "
data {
	int N;
	vector[N] y;
	vector[N] x;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	mu = a + b * x;
	y ~ normal(mu, sigma);
}
";

# ╔═╡ f364f536-3b00-4892-a0c4-3eaf07bafccd
# ╠═╡ show_logs = false
let
	n = n₀ + n₁
	y = vcat(y₀, y₁)
	x = vcat(zeros(Int, n₀), ones(Int, n₁))
	global fake = DataFrame(x=x, y=y)
	data = (N = n, x = x, y = y)
	global m7_3_2s = StanModel("fake_2", stan7_3_2)
	global fit7_3_2s = stan(m7_3_2s, Sample(); data)
	fit_summary(fit7_3_2s, [:a, :b, :sigma])
end

# ╔═╡ 8e4cb62d-8252-4203-a345-00fb8628d9bb
begin
	post7_3_2s = posterior_df(fit7_3_2s)
	sm7_3_2s = model_summary(post7_3_2s, [:a, :b, :sigma])
end

# ╔═╡ a4ffdd25-d2f7-43e4-83a7-176d813f9d48
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Least-squares regression on an indicator is\nthe same as computing a difference in means",
	xlabel="Indicator, x", ylabel="y")
	x_range = LinRange(0, 1, 100)
	â = summary_value(sm7_3_2s, :a, :median)
	b̂ = summary_value(sm7_3_2s, :b, :median)
	y = â .+ b̂ .* x_range
	lines!(x_range, y)
	x = vcat(zeros(Int, n₀), ones(Int, n₁))
	scatter!(fake.x, fake.y)
	ȳ₀ = mean(y₀)
	ȳ₁ = mean(y₁)
	hlines!(ax, [ȳ₀, ȳ₁]; color=:lightgrey)
	text!(0.05, 2.4; text="ȳ₀ = $(round(ȳ₀, digits=1))", fontsize=15)
	text!(0.9, 8.2; text="ȳ₁ = $(round(ȳ₁, digits=1))", fontsize=15)
	text!(0.43, 4.4; text="y = $(round(â, digits=1)) + $(round(b̂, digits=1)) * x", fontsize=15)
	f
end

# ╔═╡ fc4839e2-0903-4b14-b3ed-6f196fc962a6
md" ###### Figure 7.1: elections ordered by income growth, with the incumbent party's vote share."

# ╔═╡ 1c08a099-b5dd-4ae7-a66e-70daba54470d
let
	h = sort(hibbs, :growth)
	n = nrow(h)
	labels = ["$(r.inc_party_candidate) vs. $(r.other_candidate) ($(r.year))" for r in eachrow(h)]
	f = Figure(; size=(900, 650))
	ax = Axis(f[1, 1]; title="Forecasting elections from the economy",
		xlabel="Incumbent party's share of the two-party vote",
		yticks=(1:n, labels), xtickformat=xs -> ["$(Int(x))%" for x in xs])
	xlims!(ax, 43, 63)
	vlines!(ax, 50; color=:lightgrey)
	scatter!(h.vote, 1:n; color=:black)
	bands = [(-Inf, 0, "negative"), (0, 1, "0% to 1%"), (1, 2, "1% to 2%"),
		(2, 3, "2% to 3%"), (3, 4, "3% to 4%"), (4, Inf, "more than 4%")]
	for (lo, hi, name) in bands
		rows = findall(g -> lo <= g < hi, h.growth)
		isempty(rows) && continue
		hlines!(ax, maximum(rows) + 0.5; color=:grey, linestyle=:dash)
		text!(ax, 43.2, maximum(rows) + 0.45; text=name, align=(:left, :top), fontsize=11, color=:grey30)
	end
	f
end

# ╔═╡ 1d9ab437-8f1c-4ff9-97eb-2502dc229180
md" ###### Prediction for 2008, with economic growth of about 0.1%:"

# ╔═╡ 403e3f4e-55cf-4d66-aef2-841a16f8e525
round(summary_value(ms7_1s, :a, :median) + summary_value(ms7_1s, :b, :median) * 0.1; digits=1)

# ╔═╡ Cell order:
# ╟─f39782c5-a0d0-4546-9e0d-bd0ff6eeaa95
# ╟─92ce35e9-ac0a-4f56-a4f8-0649545f4fcf
# ╠═ac149089-83e8-45f3-9f64-e55fcab01c5f
# ╠═2b08cf3d-a148-4981-a389-2abfdc622bf7
# ╠═8bc74cd1-8b1c-4d02-94cf-105dab72a6f0
# ╟─7cb5adb7-fefd-44b5-b60e-37eafdd1e6a0
# ╠═a28841db-e3f9-4c90-8b7b-144814616800
# ╟─a8d7b228-2f7a-434b-b56d-630ae574e233
# ╠═eb645d53-9b17-4361-8d21-8d177c0f3393
# ╟─fc4839e2-0903-4b14-b3ed-6f196fc962a6
# ╠═1c08a099-b5dd-4ae7-a66e-70daba54470d
# ╠═2c099d92-5e66-42ae-a00e-e80b3ad540b2
# ╠═8be7f5f7-8ccd-48ce-a097-265ad080eb64
# ╠═9481b5e3-6128-4453-8e9f-47a7348046b9
# ╠═077cad7f-a2dd-47ef-90dc-96e73819be96
# ╠═896816d9-6885-44d8-88a6-e4479e39068e
# ╠═480baf32-0f8b-4fd3-9712-99fa31456f78
# ╠═21b35727-bce3-432c-a7bf-30c08be527da
# ╠═17eea6aa-8993-4c04-be06-80100d6d9be4
# ╟─28f6f692-65a1-4b97-825b-62ba6d734244
# ╠═527228aa-3276-47b1-b820-9f7e7be99837
# ╠═85766eab-6a2e-488f-a3a7-294465bd81c8
# ╠═50ce2c67-6b33-4c22-afdc-0459154bd64e
# ╠═2559d7d6-400c-44ed-afd6-6572ce50ac44
# ╟─1d9ab437-8f1c-4ff9-97eb-2502dc229180
# ╠═403e3f4e-55cf-4d66-aef2-841a16f8e525
# ╠═cae9dea3-010e-48f9-b45f-1230b4456031
# ╟─792dbc25-9c7f-4bea-8f67-830d1d9369d4
# ╠═ff398b3a-1689-458c-bb75-43ef649a4561
# ╠═cf4e7277-514a-4338-b1b3-203399627701
# ╠═3c2905c3-071e-4f2c-bb4a-dcc322df9553
# ╠═f4d38b34-e3b8-454b-b4cd-0c381c5fa397
# ╠═428e860e-973a-4154-959e-6294182b1065
# ╠═b3787442-f109-42c5-a1a5-ec199054d3ff
# ╠═21dab61a-148d-4f99-ab7a-d006aa7bea62
# ╟─8ff83066-3a60-46bb-8667-9cad0a7f9309
# ╟─e2b8951a-59df-4066-b39e-aba71e3141d5
# ╠═322e4310-102e-4d1a-8507-f30e69604d8f
# ╠═21cfb523-a5be-4db9-a03b-0a5d149bff53
# ╠═8498471e-17d5-424a-aa83-822b59fd097c
# ╠═e96dbbf1-0775-44e2-bc7c-95d1bedf4cbb
# ╠═1f1d9ff2-a5ed-4872-a47e-d3d0d1302e3e
# ╟─a1799c25-90f3-48a5-857c-3931b76c920d
# ╠═21a222f3-9aaf-429b-8458-bf28623287bd
# ╠═38c38e2f-0c13-4a7b-a379-ddeeffbe6f80
# ╠═0d5ff413-44b3-420d-807b-43c532c616f7
# ╠═f364f536-3b00-4892-a0c4-3eaf07bafccd
# ╠═8e4cb62d-8252-4203-a345-00fb8628d9bb
# ╠═a4ffdd25-d2f7-43e4-83a7-176d813f9d48
