### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b9ab3400-6f25-4282-a93c-1b7902abb811
using Pkg

# ╔═╡ 53cf3d48-dca7-4c59-ade2-478ed996d04d
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ fbd5bc81-3e61-435b-9dc7-7e855740c3e0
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

# ╔═╡ 7e2a9712-00cf-4bbd-9291-08b5017920fa
md"## See chapter 16 in Regression and Other Stories.

###### This notebook covers sections 16.1 to 16.3. Notebook 16.02 covers sections 16.4 to 16.6."

# ╔═╡ ce1bb700-ee91-4618-87c7-b802df333db1
md" ###### Widen the notebook."

# ╔═╡ 21025b6f-5513-4e79-8eb0-4878f2e40059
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

# ╔═╡ de6480bc-3509-42a8-95d3-7a3e16e26a00
md" ### 16.1 The problem with statistical power.

###### A study of an effect of at most 2 percentage points, estimated with a standard error of 8.1 points. An estimate is \"statistically significant\" if it is at least 1.96 standard errors from zero:"

# ╔═╡ fdccda09-e889-4c26-b51b-f769389c8af5
winners_curse = let
	θ, se = 2, 8.1
	cut = 1.96se
	p_pos, p_neg = ccdf(Normal(θ, se), cut), cdf(Normal(θ, se), -cut)
	(power = p_pos + p_neg, type_s = p_neg / (p_pos + p_neg), smallest_significant = cut, exaggeration_at_least = cut / θ)
end

# ╔═╡ eb0f7351-01a5-45d1-b8fa-409ce36342e4
md" ###### Figure 16.1: the distribution of possible estimates; the grey zones are the significant ones, which are either in the wrong direction or far too large."

# ╔═╡ b2484f08-e8c9-45f5-b67c-36126d8425ab
let
	θ, se = 2, 8.1
	x = LinRange(-30, 30, 400)
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; xlabel="Estimated effect size (%)", title="The winner's curse of the low-power study",
		yticksvisible=false, yticklabelsvisible=false)
	d = pdf.(Normal(θ, se), x)
	for zone in (x .<= -1.96se, x .>= 1.96se)
		band!(ax, x[zone], zeros(sum(zone)), d[zone]; color=:lightgrey)
	end
	lines!(ax, x, d; color=:black)
	vlines!(ax, [θ]; color=:black, linestyle=:dash)
	text!(ax, -27, 0.035; text="Significant, but\nthe wrong sign", fontsize=11)
	text!(ax, 17, 0.035; text="Significant, but over\n8 times too high", fontsize=11)
	ylims!(ax, 0, nothing)
	f
end

# ╔═╡ 0a0c95ac-f32a-4ec1-bfbb-202da863c814
md" ### 16.2 General principles of design, as illustrated by estimates of proportions.

###### Sample size for a standard error of 0.05 when p is about 0.6, and conservatively with p = 0.5:"

# ╔═╡ 28623e3f-bf85-4d68-b854-9ffd2074cca1
(n_p_06 = 0.6 * 0.4 / 0.05^2, n_conservative = 0.5^2 / 0.05^2)

# ╔═╡ d35905bb-a732-436c-a8f7-0b7efb438de6
md" ###### To show p > 0.5 when p = 0.6: for 80% power the true value must be 1.96 + 0.84 = 2.8 standard errors from 0.5. Setting p̂ = 0.6 instead gives n = 96, which has only 50% power:"

# ╔═╡ 2d7540f2-5807-4c55-9573-fb5c0d02137c
let
	z = quantile(Normal(), 0.975) + quantile(Normal(), 0.8)
	power(n) = ccdf(Normal(0.6, sqrt(0.6 * 0.4 / n)), 0.5 + 1.96 * 0.5 / sqrt(n))
	(multiplier = z, n_naive = (1.96 * 0.5 / 0.1)^2, n_80 = (2.8 * 0.5 / 0.1)^2, power_96 = power(96), power_196 = power(196))
end

# ╔═╡ e5d20c46-bd5b-4550-98ee-bbfa90e7f2d6
md" ###### Figure 16.2: the distribution of p̂ when p = 0.6 (left) and 20 possible 95% intervals (right), for n = 96 (top, 50% power) and n = 196 (bottom, 80% power). Intervals entirely above 0.5 are black."

# ╔═╡ 743989c3-dc55-470f-9258-dccdbaaf6539
let
	rng = StableRNG(162)
	f = Figure(; size=(1000, 650))
	for (i, n) in enumerate((96, 196))
		sd_p = sqrt(0.6 * 0.4 / n)
		x = LinRange(0.35, 0.85, 300)
		ax1 = Axis(f[i, 1]; xlabel="p̂", title="distribution of p̂ (based on n=$n)", yticksvisible=false, yticklabelsvisible=false)
		lines!(ax1, x, pdf.(Normal(0.6, sd_p), x); color=:black)
		vlines!(ax1, [0.5]; color=:grey, linestyle=:dash)
		ax2 = Axis(f[i, 2]; xlabel="p", title="possible 95% intervals (based on n=$n)", yticksvisible=false, yticklabelsvisible=false)
		p̂ = rand(rng, Binomial(n, 0.6), 20) ./ n
		lo, hi = p̂ .- 1.96 * 0.5 / sqrt(n), p̂ .+ 1.96 * 0.5 / sqrt(n)
		rangebars!(ax2, 1:20, lo, hi; direction=:x, color=[l > 0.5 ? :black : :grey for l in lo])
		vlines!(ax2, [0.5]; color=:grey, linestyle=:dash)
		xlims!(ax2, 0.35, 0.85)
	end
	f
end

# ╔═╡ e3882a62-4ad5-4879-ba17-add3f9ca2665
md" ###### Figure 16.3: for 80% power the estimate must exceed 1.96 standard errors (top: the central 95% of the estimates if the true effect were zero), so the true effect must be 2.8 standard errors from zero (bottom)."

# ╔═╡ 7998f2c3-bf66-4756-9d0f-cc475e4fb990
let
	x = LinRange(-4, 6, 400)
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; xlabel="standard deviations", yticksvisible=false, yticklabelsvisible=false)
	top = pdf.(Normal(0, 1), x) .+ 0.5
	lines!(ax, x, top; color=:black)
	mid = abs.(x) .<= 1.96
	band!(ax, x[mid], fill(0.5, sum(mid)), top[mid]; color=:lightgrey)
	text!(ax, 0, 0.6; text="95%", align=(:center, :center))
	bottom = pdf.(Normal(2.8, 1), x)
	lines!(ax, x, bottom; color=:black)
	band!(ax, x[x .>= 1.96], zeros(sum(x .>= 1.96)), bottom[x .>= 1.96]; color=:lightgrey)
	text!(ax, 4.5, 0.3; text="80%")
	vlines!(ax, [0, 1.96, 2.8]; color=:grey, linestyle=:dot)
	f
end

# ╔═╡ 0988f289-60a8-495d-9b4a-acb41dd008f7
md" ###### If the true p were only 0.56, a survey of 196 would put it just 1.6 standard errors from 0.5:"

# ╔═╡ 2fab39e8-e687-4ba0-83a6-db101fd9505f
0.06 / (0.5 / sqrt(196))

# ╔═╡ 39f369c0-466c-42ef-9636-5f26219182be
md" ###### Comparing two proportions with equal groups (s.e. ≤ 1/√n), for a difference of 10%, and with 20% exposed and 80% controls (s.e. ≤ 1.25/√n):"

# ╔═╡ 3512812a-ebe2-4f55-b3f0-1ba1f20213ec
let
	k = 0.5 * sqrt(1 / 0.2 + 1 / 0.8)
	n_unequal = (2.8 * k / 0.1)^2
	(n_equal = (2.8 / 0.1)^2, per_group = (2.8 / 0.1)^2 / 2, bound_unequal = k, n_unequal = n_unequal,
		cases = 0.2n_unequal, controls = 0.8n_unequal)
end

# ╔═╡ f9b99576-5bca-49b1-a0f5-d51cb406d13a
md" ### 16.3 Sample size and design calculations for continuous outcomes.

###### For very small studies, use the t distribution: with 10 degrees of freedom 2.8 becomes 3.1."

# ╔═╡ efcf904e-4ad7-4a25-8460-50c636d9fbdb
(normal = quantile(Normal(), 0.8) + quantile(Normal(), 0.975), t10 = quantile(TDist(10), 0.8) + quantile(TDist(10), 0.975))

# ╔═╡ 500a2c39-0e44-4751-b189-3cd0e4a88d14
md" ###### A zinc effect on growth of 0.5 standard deviations, with equal groups: n = (5.6σ/Δ)²:"

# ╔═╡ 7a90a923-324c-421d-9090-087d5680ee96
(5.6 / 0.5)^2

# ╔═╡ 356f3565-b3be-49b8-8986-55a49a8df836
md" ###### Figure 16.4 summarizes four zinc experiments; here are the book's calculations from them. Rosado et al. (1997): the effect averaged over the iron and no-iron groups, its standard error, the within-group sds from s.e. = σ/√n, and the sample size needed with Δ = 0.5. The book rounds the factor 2.34 to 2.4, which gives 180 instead of 172:"

# ╔═╡ 973f458a-ae7f-4fad-9740-eb7a62965a68
rosado = let
	Δ = (1.1 + 1.4) / 2 - (0.7 + 0.8) / 2
	se = sqrt((0.2^2 + 0.2^2) / 4 + (0.1^2 + 0.1^2) / 4)
	σ = (placebo = 0.2 * sqrt(56), iron = 0.2 * sqrt(54), zinc = 0.1 * sqrt(54), zinc_iron = 0.1 * sqrt(55))
	k = sqrt(2 * (1.5^2 + 0.7^2))   # s.e. of the difference = k/√n with n/2 per group
	(effect = Δ, se = se, sigmas = σ, se_factor = k, n = (2.8 * k / 0.5)^2)
end

# ╔═╡ cbaa5a6b-429d-4ef6-b337-ec32b73740ae
md" ###### Ruel et al. (1997): standard errors from the interval widths divided by 4, and the effect relative to the control rate, against that of Rosado et al.:"

# ╔═╡ beb7009c-a5ab-4366-a9db-ebfe4bae8e66
let
	se_placebo, se_zinc = (10.2 - 5.8) / 4, (8.9 - 4.2) / 4
	(se_placebo = se_placebo, se_zinc = se_zinc, effect = 8.1 - 6.3, se = sqrt(se_placebo^2 + se_zinc^2),
		relative = 1.8 / 8.1, relative_rosado = 0.5 / 1.25)
end

# ╔═╡ 769535c0-5e38-4fa9-992f-9af75a093462
md" ###### Lira et al. (1998), 5 mg zinc: the interval [0.49, 0.95] on the log scale, its standard error, the z-score of the estimate 0.68, and the factor by which to increase the sample size for 2.8 standard errors:"

# ╔═╡ 3a8d097e-d244-4568-a5e8-2fe0dbb92684
let
	lo, hi = log(0.49), log(0.95)
	se = (hi - lo) / 4
	z = -log(0.68) / se
	(log_interval = (lo, hi), se = se, log_effect = log(0.68), z = z, factor = (2.8 / z)^2)
end

# ╔═╡ d779475a-0ace-4549-8c7e-358cf3f3771e
md" ###### Muller et al. (2001): about 100 per group detects a 32% effect, so a 13% or a 10% effect would need:"

# ╔═╡ 78740e0c-a12f-42d7-b085-65fec611e815
(effect_13 = 100 * (0.32 / 0.13)^2, effect_10 = 100 * (0.32 / 0.10)^2)

# ╔═╡ 15771716-9371-4c54-b445-92134a700b35
md" ###### With pre-treatment predictors, σ becomes the residual sd: 0.14 instead of 0.2 means half the variance is explained."

# ╔═╡ 81e507a7-5fca-4ca8-8127-a8f921377459
(0.14 / 0.2)^2

# ╔═╡ c97d8551-64dd-47f8-bc89-49348f52629b
md" ###### The sex × height interaction for log earnings in chapter 12: 0.018 with standard error 0.015 from 1629 people. The sample size needed for an estimate of two standard errors, and for 80% power if the true value were 0.018:"

# ╔═╡ 54a0721f-de5d-4dd4-8560-46dd1518b32b
(n_two_se = 1629 * (0.015 / 0.009)^2, power_at_4500 = ccdf(Normal(0.018, 0.009), 1.96 * 0.009), n_80 = 1629 * (2.8 * 0.015 / 0.018)^2)

# ╔═╡ Cell order:
# ╠═b9ab3400-6f25-4282-a93c-1b7902abb811
# ╠═53cf3d48-dca7-4c59-ade2-478ed996d04d
# ╠═fbd5bc81-3e61-435b-9dc7-7e855740c3e0
# ╟─7e2a9712-00cf-4bbd-9291-08b5017920fa
# ╟─ce1bb700-ee91-4618-87c7-b802df333db1
# ╟─21025b6f-5513-4e79-8eb0-4878f2e40059
# ╟─de6480bc-3509-42a8-95d3-7a3e16e26a00
# ╠═fdccda09-e889-4c26-b51b-f769389c8af5
# ╟─eb0f7351-01a5-45d1-b8fa-409ce36342e4
# ╠═b2484f08-e8c9-45f5-b67c-36126d8425ab
# ╟─0a0c95ac-f32a-4ec1-bfbb-202da863c814
# ╠═28623e3f-bf85-4d68-b854-9ffd2074cca1
# ╟─d35905bb-a732-436c-a8f7-0b7efb438de6
# ╠═2d7540f2-5807-4c55-9573-fb5c0d02137c
# ╟─e5d20c46-bd5b-4550-98ee-bbfa90e7f2d6
# ╠═743989c3-dc55-470f-9258-dccdbaaf6539
# ╟─e3882a62-4ad5-4879-ba17-add3f9ca2665
# ╠═7998f2c3-bf66-4756-9d0f-cc475e4fb990
# ╟─0988f289-60a8-495d-9b4a-acb41dd008f7
# ╠═2fab39e8-e687-4ba0-83a6-db101fd9505f
# ╟─39f369c0-466c-42ef-9636-5f26219182be
# ╠═3512812a-ebe2-4f55-b3f0-1ba1f20213ec
# ╟─f9b99576-5bca-49b1-a0f5-d51cb406d13a
# ╠═efcf904e-4ad7-4a25-8460-50c636d9fbdb
# ╟─500a2c39-0e44-4751-b189-3cd0e4a88d14
# ╠═7a90a923-324c-421d-9090-087d5680ee96
# ╟─356f3565-b3be-49b8-8986-55a49a8df836
# ╠═973f458a-ae7f-4fad-9740-eb7a62965a68
# ╟─cbaa5a6b-429d-4ef6-b337-ec32b73740ae
# ╠═beb7009c-a5ab-4366-a9db-ebfe4bae8e66
# ╟─769535c0-5e38-4fa9-992f-9af75a093462
# ╠═3a8d097e-d244-4568-a5e8-2fe0dbb92684
# ╟─d779475a-0ace-4549-8c7e-358cf3f3771e
# ╠═78740e0c-a12f-42d7-b085-65fec611e815
# ╟─15771716-9371-4c54-b445-92134a700b35
# ╠═81e507a7-5fca-4ca8-8127-a8f921377459
# ╟─c97d8551-64dd-47f8-bc89-49348f52629b
# ╠═54a0721f-de5d-4dd4-8560-46dd1518b32b
