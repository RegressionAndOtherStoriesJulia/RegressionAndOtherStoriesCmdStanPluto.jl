### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 6ca8f68f-c203-4faf-9666-ffdec190af43
using Pkg

# ╔═╡ 4d2a8e34-8a7d-449c-aabf-abf6c429ee08
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ e5202e4a-5852-4bd6-8dfc-7bb245ae24b6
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

# ╔═╡ 4d765c72-0c50-465d-aecf-642efe8b8dcc
md"## See chapter 18 in Regression and Other Stories.

###### The chapter uses a small made-up experiment on fish oil supplements and systolic blood pressure, so all potential outcomes are known. The regressions on these tiny tables are classical least squares fits (GLM), which give the standard errors quoted in the book; with 8 or 16 data points the default priors of a Bayesian fit would matter."

# ╔═╡ a72621f1-4259-44af-ab1f-66755b02d638
md" ###### Widen the notebook."

# ╔═╡ 68ae652e-704c-4af8-a3ac-d2cc6ba23a53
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

# ╔═╡ 4fbaa2b7-c965-4d01-abc7-366cd9799a0c
md" ### 18.1 Basics of causal inference.

###### The eight participants, their pre-treatment variables and both potential outcomes: y0 without and y1 with supplements. The effect is −5 for the women and −10 for the men."

# ╔═╡ 0569ef77-2214-4213-95e4-6ba4205a7a30
fish = DataFrame(
	name = ["Audrey", "Anna", "Bob", "Bill", "Caitlin", "Cara", "Dave", "Doug"],
	female = [1, 1, 0, 0, 1, 1, 0, 0],
	age = [40, 40, 50, 50, 60, 60, 70, 70],
	y0 = [140, 140, 150, 150, 160, 160, 170, 170],
	y1 = [135, 135, 140, 140, 155, 155, 160, 160]);

# ╔═╡ 1a19dfd1-780b-4e9e-a2c2-108dc716ceed
md" ###### A treatment assignment reveals one potential outcome per person: y = y0 (1 − z) + y1 z."

# ╔═╡ faba9776-cd45-48b4-8136-0db1b537ce2f
function observe(df, z)
	d = copy(df)
	d.z = z
	d.y = ifelse.(z .== 1, d.y1, d.y0)
	d
end

# ╔═╡ 7000d7fd-2c86-42c3-95c9-76bf97be0d14
diff_means(d) = mean(d.y[d.z .== 1]) - mean(d.y[d.z .== 0])

# ╔═╡ c5ec8d53-4b0c-43cc-a3fe-1b79370a449d
md" ###### Figure 18.1: the data seen when the four older friends chose the supplements (the unobserved potential outcomes are shown as `missing`):"

# ╔═╡ e631b265-ad54-462b-ad41-350b7d0175c2
fig_18_1 = observe(fish, [0, 0, 0, 0, 1, 1, 1, 1]);

# ╔═╡ 69bfa3f9-11d3-4b40-b485-9236b91f0008
let
	d = fig_18_1
	DataFrame(name = d.name, female = d.female, age = d.age, z = d.z,
		y0 = ifelse.(d.z .== 0, d.y0, missing), y1 = ifelse.(d.z .== 1, d.y1, missing), y = d.y)
end

# ╔═╡ 73cc3618-8ab7-4de2-a0ae-95fa829bf465
md" ###### Figure 18.2 adds the unobserved outcomes. The naive difference in means, 157.5 − 145 = 12.5, has the wrong sign:"

# ╔═╡ d50cf5bc-609e-47c8-b47d-371dc5482639
fig_18_1[:, [:name, :female, :age, :z, :y0, :y1, :y]]

# ╔═╡ 9419c867-36b7-4696-bd1c-04f436cd3a5e
diff_means(fig_18_1)

# ╔═╡ 6f92175b-e74b-4fbd-9824-e421e8ea50ee
md" ### 18.2 Average causal effects.

###### The sample average treatment effect (SATE), and conditional average treatment effects (CATE) for women, men and 50-year-olds:"

# ╔═╡ 919b6bfd-b348-455f-a3b7-ab5cd53c7226
let
	τ = fish.y1 .- fish.y0
	(SATE = mean(τ), CATE_women = mean(τ[fish.female .== 1]), CATE_men = mean(τ[fish.female .== 0]), CATE_age_50 = mean(τ[fish.age .== 50]))
end

# ╔═╡ 5aa9b371-cdbf-4cf8-acd4-e6e71cd3d8af
md" ###### The control group is younger, and age predicts blood pressure, so the groups are not comparable."

# ╔═╡ efe43a0b-2055-4bae-9121-494b0602e15d
combine(groupby(fig_18_1, :z), :age => mean => :mean_age, :y0 => mean => :mean_y0, :y1 => mean => :mean_y1)

# ╔═╡ 9a222e2f-38c4-46df-b85e-22a5cbc74926
md" ### 18.3 Randomized experiments.

###### A completely randomized experiment assigns 4 of the 8 to treatment at random:"

# ╔═╡ 43799681-6b67-4752-9c59-c305237a9dee
shuffle_z(rng, n1, n) = (z = zeros(Int, n); z[randperm(rng, n)[1:n1]] .= 1; z)

# ╔═╡ ba5880a8-4c5c-4cb5-a2f0-ab9e25a67cb2
shuffle_z(StableRNG(18), 4, 8)

# ╔═╡ 8d5a1a42-0dd5-4cc1-b149-df1a5abe1e92
md" ###### Figure 18.3: an assignment that happens to be perfectly balanced recovers the SATE, 147.5 − 155 = −7.5:"

# ╔═╡ 1a2e5c4f-88ed-4aa7-a25f-e29559e102c3
fig_18_3 = observe(fish, [0, 1, 0, 1, 0, 1, 0, 1]);

# ╔═╡ 6549549c-8765-4a23-bf8a-8bf2754fa4e4
fig_18_3[:, [:name, :female, :age, :z, :y0, :y1, :y]]

# ╔═╡ 643138bc-7183-4047-bc08-144c70a3840c
diff_means(fig_18_3)

# ╔═╡ fe452371-16ea-4b2f-bf01-c431d00d5ccc
md" ###### Figure 18.4: a less balanced assignment gives 142.5 − 160 = −17.5:"

# ╔═╡ c6a3d0d0-e97c-43e5-9697-7cc93bd0c557
fig_18_4 = observe(fish, [1, 1, 1, 0, 0, 0, 0, 1]);

# ╔═╡ fe156e08-9132-4a82-b7ac-7e3e08be667b
fig_18_4[:, [:name, :female, :age, :z, :y0, :y1, :y]]

# ╔═╡ 05d10052-18cf-42ae-98c7-867cbe91b315
diff_means(fig_18_4)

# ╔═╡ f0ba7ab3-abbf-4be9-b759-5387d3730c1d
md" ### 18.4 Sampling distributions, randomization distributions, and bias in estimation.

###### With the potential outcomes fixed, the randomization distribution of the difference in means comes from all 70 ways of treating 4 of the 8. Its mean equals the SATE, so the estimate is unbiased, but individual randomizations can be far off:"

# ╔═╡ e6d7b152-feab-406a-a2c7-66c77ebec5e2
randomization_dist = let
	ests = Float64[]
	for t in 0:255
		z = digits(t; base=2, pad=8)
		sum(z) == 4 && push!(ests, diff_means(observe(fish, z)))
	end
	ests
end;

# ╔═╡ 99a5c6ce-885e-4e7c-acec-1d8ceec7bb7a
(assignments = length(randomization_dist), mean = mean(randomization_dist), sd = std(randomization_dist; corrected=false), min = minimum(randomization_dist), max = maximum(randomization_dist))

# ╔═╡ 5ac15d0a-8572-4004-b71e-842f6037aa2d
let
	f = Figure(; size=(600, 350))
	ax = Axis(f[1, 1]; xlabel="Difference in means", ylabel="Number of assignments", title="Randomization distribution, 4 of 8 treated (line: SATE)")
	vals = sort(unique(randomization_dist))
	barplot!(ax, vals, [count(==(v), randomization_dist) for v in vals]; width=2, color=:lightgrey, strokewidth=1, strokecolor=:grey)
	vlines!(ax, [-7.5]; color=:black, linewidth=2)
	f
end

# ╔═╡ 5daaca99-6f38-4459-9d1e-c464a8172618
md" ### 18.5 Using additional information in experimental design.

###### Figure 18.5: sixteen friends in four blocks of age and sex. The younger blocks have probability 0.25 of treatment, the older ones 0.75."

# ╔═╡ 48e1b456-5348-4910-b13a-042c9a5d302c
fig_18_5 = let
	names = ["Audrey", "Abigail", "Arielle", "Anna", "Bob", "Bill", "Burt", "Brad",
		"Caitlin", "Cara", "Cassie", "Cindy", "Dave", "Doug", "Dylan", "Derik"]
	b = repeat(1:4; inner=4)
	df = DataFrame(name = names, block = b, female = [1, 0, 1, 0][b], age = [40, 50, 60, 70][b],
		y0 = [140, 150, 160, 170][b], y1 = [135, 140, 155, 160][b])
	observe(df, [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1])
end;

# ╔═╡ e6149623-c634-45d4-a71b-10554b0a51b9
fig_18_5[:, [:name, :female, :age, :z, :y0, :y1, :y]]

# ╔═╡ 39b443dd-4638-40f2-a5cd-a3d3c31561f3
md" ###### The simple difference in means, 152.5 − 150 = 2.5, is now biased. Estimating the effect within each block and averaging with weights proportional to block size recovers −7.5:"

# ╔═╡ 064b1181-fff7-418c-93dc-5ebc25b4417d
diff_means(fig_18_5)

# ╔═╡ 78e7e7f3-ea52-4855-b079-166420b426e9
block_effects = combine(groupby(fig_18_5, :block), nrow => :n,
	[:y, :z] => ((y, z) -> mean(y[z .== 1]) - mean(y[z .== 0])) => :effect)

# ╔═╡ dcfc3a78-fd6e-4714-b432-165dd21cc485
sum(block_effects.n .* block_effects.effect) / sum(block_effects.n)

# ╔═╡ 7fbe1e6c-1979-40b6-8d48-5bd6c8d1574a
md" ###### The regression on treatment and block indicators gives the same answer here:"

# ╔═╡ 2233a30a-f843-4ab7-9b85-0a739c622225
fit_rb = let
	d = copy(fig_18_5)
	d.block = string.(d.block)
	lm(@formula(y ~ z + block), d)
end

# ╔═╡ a8eec5f9-f888-4ee7-9899-7c99b7689545
md" ###### In matched pairs, the 16 friends are 8 pairs of identical twins (same first letter). One twin of each pair is treated, and the estimate is the average of the 8 within-pair differences:"

# ╔═╡ d6b3a5d0-a9f2-4039-9db6-3dc625c4ef7b
let
	z = [isodd(i) ? 1 : 0 for i in 1:16]
	d = observe(fig_18_5, z)
	pair_diffs = d.y[1:2:end] .- d.y[2:2:end]
	(pair_differences = pair_diffs, estimate = mean(pair_diffs))
end

# ╔═╡ c4b00838-bb6e-4478-88f3-7b6196a776d9
md" ### 18.6 Properties, assumptions, and limitations of randomized experiments.

###### Efficiency. For the balanced assignment of figure 18.3, the regression on the treatment indicator alone has standard error 8.8. Adding sex and age reduces it to 1.25 (1.2 in the book):"

# ╔═╡ 97286163-6c92-496a-b70c-1839f0534a17
fit_z = lm(@formula(y ~ z), fig_18_3)

# ╔═╡ 9939e334-6a8d-4d44-9d93-5f343fe37ba2
fit_z_sex_age = lm(@formula(y ~ z + female + age), fig_18_3)

# ╔═╡ dd8eb7b4-7371-48b9-b118-325c5ab80374
(se_z = stderror(fit_z)[2], se_z_sex_age = stderror(fit_z_sex_age)[2])

# ╔═╡ a01d4f2d-d154-4828-86c7-f0059832f18f
md" ###### The small standard error of the first regression would only be justified if the design guaranteed this balance. A simulation in the spirit of exercise 18.6 compares designs on the 16 friends of figure 18.5. In the book's tables everyone in a block has identical potential outcomes, which makes blocking trivially perfect; to make the comparison informative, each pair of twins gets a shared deviation (sd 5) and each person a small deviation of their own (sd 1), added to both potential outcomes:"

# ╔═╡ 68f65448-d7e6-47b2-b90d-086da473913f
friends = let
	rng = StableRNG(1805)
	d = fig_18_5[:, [:name, :block, :female, :age, :y0, :y1]]
	u = repeat(5 .* randn(rng, 8); inner=2) .+ randn(rng, 16)
	d.y0 = d.y0 .+ u
	d.y1 = d.y1 .+ u
	d
end;

# ╔═╡ f5bc9157-ca74-4b50-86a9-1f666898c5d1
md" ###### Three designs: completely randomized (8 of 16), randomized blocks (2 of 4 in each age-sex block) and matched pairs (1 of each pair of twins). Each design is repeated 1000 times, and each estimate is summarized by its bias (mean minus SATE) and standard deviation:"

# ╔═╡ 6a772b55-b1bb-4375-b666-b00892a2cdb5
function ols_effect(X, y)
	β = X \ y
	β[2]
end

# ╔═╡ 915ad632-29b0-4ef5-ae4c-94f189f30184
design_sim = let
	rng = StableRNG(1806)
	d0 = friends
	sate = mean(d0.y1 .- d0.y0)
	assign = Dict(
		"completely randomized" => () -> shuffle_z(rng, 8, 16),
		"randomized blocks" => () -> vcat([shuffle_z(rng, 2, 4) for _ in 1:4]...),
		"matched pairs" => () -> vcat([shuffle_z(rng, 1, 2) for _ in 1:8]...))
	rows = DataFrame(design = String[], estimate = String[], bias = Float64[], sd = Float64[])
	for design in ["completely randomized", "randomized blocks", "matched pairs"]
		est = Dict(k => Float64[] for k in ["difference in means", "regression on z and age", "regression on z, age and sex", "regression with z × sex", "matched pairs estimate"])
		for _ in 1:1000
			d = observe(d0, assign[design]())
			push!(est["difference in means"], diff_means(d))
			o = ones(nrow(d))
			push!(est["regression on z and age"], ols_effect([o d.z d.age], Float64.(d.y)))
			push!(est["regression on z, age and sex"], ols_effect([o d.z d.age d.female], Float64.(d.y)))
			# with the interaction, the coefficient of z is the effect for men; average over the sample
			X = [o d.z d.age d.female (d.z .* d.female)]
			β = X \ Float64.(d.y)
			push!(est["regression with z × sex"], β[2] + β[5] * mean(d.female))
			if design == "matched pairs"
				# twins are rows 2k-1 and 2k: treated minus control within each pair
				push!(est["matched pairs estimate"], mean((d.y[1:2:end] .- d.y[2:2:end]) .* (2 .* d.z[1:2:end] .- 1)))
			end
		end
		for k in ["difference in means", "regression on z and age", "regression on z, age and sex", "regression with z × sex", "matched pairs estimate"]
			isempty(est[k]) && continue
			push!(rows, (design, k, round(mean(est[k]) - sate; digits=2), round(std(est[k]); digits=2)))
		end
	end
	rows
end

# ╔═╡ c5fd9b6f-e644-4744-a734-326dda11a9b4
md" ###### All the estimates are close to unbiased, because each design treats every person with the same probability. Blocking and pairing reduce the spread of the difference in means, and pairing reduces it most, because the twins have nearly the same potential outcomes. Adjusting for age and sex helps the completely randomized design most; within the blocked designs those variables are already balanced.

###### SUTVA, external validity, the effect of the experiment on participants, missing data and noncompliance are discussed in the text; noncompliance returns in chapter 21."

# ╔═╡ Cell order:
# ╠═6ca8f68f-c203-4faf-9666-ffdec190af43
# ╠═4d2a8e34-8a7d-449c-aabf-abf6c429ee08
# ╠═e5202e4a-5852-4bd6-8dfc-7bb245ae24b6
# ╟─4d765c72-0c50-465d-aecf-642efe8b8dcc
# ╟─a72621f1-4259-44af-ab1f-66755b02d638
# ╟─68ae652e-704c-4af8-a3ac-d2cc6ba23a53
# ╟─4fbaa2b7-c965-4d01-abc7-366cd9799a0c
# ╠═0569ef77-2214-4213-95e4-6ba4205a7a30
# ╟─1a19dfd1-780b-4e9e-a2c2-108dc716ceed
# ╠═faba9776-cd45-48b4-8136-0db1b537ce2f
# ╠═7000d7fd-2c86-42c3-95c9-76bf97be0d14
# ╟─c5ec8d53-4b0c-43cc-a3fe-1b79370a449d
# ╠═e631b265-ad54-462b-ad41-350b7d0175c2
# ╠═69bfa3f9-11d3-4b40-b485-9236b91f0008
# ╟─73cc3618-8ab7-4de2-a0ae-95fa829bf465
# ╠═d50cf5bc-609e-47c8-b47d-371dc5482639
# ╠═9419c867-36b7-4696-bd1c-04f436cd3a5e
# ╟─6f92175b-e74b-4fbd-9824-e421e8ea50ee
# ╠═919b6bfd-b348-455f-a3b7-ab5cd53c7226
# ╟─5aa9b371-cdbf-4cf8-acd4-e6e71cd3d8af
# ╠═efe43a0b-2055-4bae-9121-494b0602e15d
# ╟─9a222e2f-38c4-46df-b85e-22a5cbc74926
# ╠═43799681-6b67-4752-9c59-c305237a9dee
# ╠═ba5880a8-4c5c-4cb5-a2f0-ab9e25a67cb2
# ╟─8d5a1a42-0dd5-4cc1-b149-df1a5abe1e92
# ╠═1a2e5c4f-88ed-4aa7-a25f-e29559e102c3
# ╠═6549549c-8765-4a23-bf8a-8bf2754fa4e4
# ╠═643138bc-7183-4047-bc08-144c70a3840c
# ╟─fe452371-16ea-4b2f-bf01-c431d00d5ccc
# ╠═c6a3d0d0-e97c-43e5-9697-7cc93bd0c557
# ╠═fe156e08-9132-4a82-b7ac-7e3e08be667b
# ╠═05d10052-18cf-42ae-98c7-867cbe91b315
# ╟─f0ba7ab3-abbf-4be9-b759-5387d3730c1d
# ╠═e6d7b152-feab-406a-a2c7-66c77ebec5e2
# ╠═99a5c6ce-885e-4e7c-acec-1d8ceec7bb7a
# ╠═5ac15d0a-8572-4004-b71e-842f6037aa2d
# ╟─5daaca99-6f38-4459-9d1e-c464a8172618
# ╠═48e1b456-5348-4910-b13a-042c9a5d302c
# ╠═e6149623-c634-45d4-a71b-10554b0a51b9
# ╟─39b443dd-4638-40f2-a5cd-a3d3c31561f3
# ╠═064b1181-fff7-418c-93dc-5ebc25b4417d
# ╠═78e7e7f3-ea52-4855-b079-166420b426e9
# ╠═dcfc3a78-fd6e-4714-b432-165dd21cc485
# ╟─7fbe1e6c-1979-40b6-8d48-5bd6c8d1574a
# ╠═2233a30a-f843-4ab7-9b85-0a739c622225
# ╟─a8eec5f9-f888-4ee7-9899-7c99b7689545
# ╠═d6b3a5d0-a9f2-4039-9db6-3dc625c4ef7b
# ╟─c4b00838-bb6e-4478-88f3-7b6196a776d9
# ╠═97286163-6c92-496a-b70c-1839f0534a17
# ╠═9939e334-6a8d-4d44-9d93-5f343fe37ba2
# ╠═dd8eb7b4-7371-48b9-b118-325c5ab80374
# ╟─a01d4f2d-d154-4828-86c7-f0059832f18f
# ╠═68f65448-d7e6-47b2-b90d-086da473913f
# ╟─f5bc9157-ca74-4b50-86a9-1f666898c5d1
# ╠═6a772b55-b1bb-4375-b666-b00892a2cdb5
# ╠═915ad632-29b0-4ef5-ae4c-94f189f30184
# ╟─c5fd9b6f-e644-4744-a734-326dda11a9b4
