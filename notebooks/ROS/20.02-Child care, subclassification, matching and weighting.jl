### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 8de2769c-96f8-4dcc-9b71-ef8ec4c660aa
using Pkg

# ╔═╡ 263a871d-22a3-41f5-9f97-e760f41a5267
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ f9b4c0fd-0ecc-4cd0-ac18-bea2e1d844a4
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

# ╔═╡ a687e57b-f0df-4b20-80bd-ce744f5fa5d9
md"## See chapter 20 in Regression and Other Stories.

###### This notebook covers sections 20.5 to 20.9, the child care example. Notebook 20.01 covers sections 20.1 to 20.4.

###### The propensity scores are posterior modes of logistic regressions with rstanarm's default priors (as the book's `stan_glm(..., algorithm=\"optimizing\")`), and the outcome regressions are least squares fits, with robust standard errors when matching with replacement or weighting (as the book's `svyglm`)."

# ╔═╡ 944712b5-0856-4026-b616-335a241307db
md" ###### Widen the notebook."

# ╔═╡ f0ea7b9b-9474-4ff9-8c6f-cd60d769a8ab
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

# ╔═╡ 8e2b8c1a-1b72-4b33-8ec8-0e5deec33b55
md" ### 20.5 Example: evaluating a child care program.

###### The Infant Health and Development Program (IHDP) gave high-quality child care and other services to low-birth-weight, premature children. Here the 290 treated children are compared with 4091 children from the National Longitudinal Survey of Youth, a constructed observational study. The outcome is a test score at age 3 (`ppvtr_36`, called IQ in the book). Missing values were imputed once, and children at or below 1500 grams were excluded."

# ╔═╡ 7a5901a1-2c3b-4fd8-8a5e-c01012831da8
cc2 = let
	df = CSV.read(ros_datadir("Childcare", "cc2.csv"), DataFrame)
	rename!(df, [n => replace(n, "." => "_") for n in names(df)])
end;

# ╔═╡ 46fd6428-e04c-4c67-88f6-990ec70b4211
(children = nrow(cc2), treated = sum(cc2.treat), controls = sum(1 .- cc2.treat))

# ╔═╡ 33be8381-f5ac-4207-942b-d647bfbc80a2
md" ###### Balance diagnostics: the absolute difference in means of each covariate between treated and (weighted) control children, standardized by the treated group's standard deviation. Weights of 0 and 1 (or counts) represent a matched sample."

# ╔═╡ 49037001-8681-4252-bf66-bec55c67f8b0
covs = [:bw, :preterm, :dayskidh, :sex, :first, :age, :black, :hispanic, :white, :b_marr, :lths, :hs, :ltcoll, :college, :work_dur, :prenatal, :momage];

# ╔═╡ 11337324-e272-4387-a7e4-71472b316dff
cov_names = ["birth weight", "weeks preterm", "days in hospital", "male", "first born", "age", "black", "hispanic", "white",
	"unmarried at birth", "less than high school", "high school graduate", "some college", "college graduate",
	"worked during pregnancy", "had no prenatal care", "age at birth"];

# ╔═╡ 93ca97f7-9e92-4304-b0d8-662d48e9dd09
function balance(df, covs, w)
	t, c = df.treat .== 1, df.treat .== 0
	rows = map(covs) do v
		x = Float64.(df[!, v])
		sd_t = std(x[t])
		raw = mean(x[t]) - mean(x[c])
		matched = mean(x[t]) - sum(w[c] .* x[c]) / sum(w[c])
		(covariate = v, binary = length(unique(x)) <= 2, raw = raw, matched = matched,
			std_raw = abs(raw) / sd_t, std_matched = abs(matched) / sd_t)
	end
	DataFrame(rows)
end

# ╔═╡ dd7fd373-040a-4838-88af-adc691457ad0
function balance_plot!(ax, bal, names; standardized=true)
	K = nrow(bal)
	raw = standardized ? bal.std_raw : abs.(bal.raw)
	matched = standardized ? bal.std_matched : abs.(bal.matched)
	scatter!(ax, reverse(raw), 1:K; color=:white, strokecolor=:black, strokewidth=1)
	scatter!(ax, reverse(matched), 1:K; color=:black)
	vlines!(ax, [0]; color=:black, linestyle=:dash)
	ax.yticks = (1:K, reverse(names))
end

# ╔═╡ ff9f9408-e92d-4ec5-9e13-1efa089dbf89
md" ###### Figure 20.10: test scores against birth weight, treated (black) and comparison children (grey), with the regression lines of a model with a treatment indicator. Many comparison children have birth weights outside the range of the treated."

# ╔═╡ bbf995fb-dc71-4d5a-aec1-9f82ad9afaa7
let
	f = Figure(; size=(600, 450))
	ax = Axis(f[1, 1]; xlabel="birth weight", ylabel="test score at age 3")
	t, c = cc2.treat .== 1, cc2.treat .== 0
	scatter!(ax, cc2.bw[c], cc2.ppvtr_36[c]; color=:grey70, markersize=3)
	scatter!(ax, cc2.bw[t], cc2.ppvtr_36[t]; color=:black, markersize=3)
	b = coef(lm(@formula(ppvtr_36 ~ bw + treat), cc2))
	x = range(1500, 5000; length=20)
	lines!(ax, x, b[1] .+ b[2] .* x; color=:black, linestyle=:dash)
	lines!(ax, x, b[1] .+ b[3] .+ b[2] .* x; color=:black)
	xlims!(ax, 1500, 5000)
	f
end

# ╔═╡ 8358cf0e-cee2-4e0d-83a5-e55749eee3a9
md" ###### Figure 20.11: (a) mother's education (1 to 4) shows complete overlap but imbalance; (b) the age of the child shows similar averages but incomplete overlap. Treated in black, controls in grey."

# ╔═╡ 7d728c02-bff3-44de-988c-9a142a0dc645
let
	f = Figure(; size=(900, 350))
	t, c = cc2.treat .== 1, cc2.treat .== 0
	ax = Axis(f[1, 1]; xlabel="mother's education", ylabel="frequency")
	hist!(ax, cc2.educ[c]; bins=0.5:1:4.5, color=(:grey, 0.4), strokewidth=1, strokecolor=:grey)
	hist!(ax, cc2.educ[t]; bins=0.5:1:4.5, color=(:black, 0.6), strokewidth=1, strokecolor=:black)
	ax = Axis(f[1, 2]; xlabel="age of child (months)", ylabel="frequency")
	hist!(ax, cc2.age[c]; bins=0:10:110, color=(:grey, 0.4), strokewidth=1, strokecolor=:grey)
	hist!(ax, cc2.age[t]; bins=0:10:110, color=(:black, 0.6), strokewidth=1, strokecolor=:black)
	f
end

# ╔═╡ 47a2a853-f42e-47ff-a307-4f99aa639b35
md" ### 20.6 Subclassification and average treatment effects.

###### Figure 20.12: the difference in mean test scores within each level of mother's education, as if it were the only confounder:"

# ╔═╡ 2b64fcae-7bd5-43ae-9097-fce6ac1bb63f
subclasses = let
	y = cc2.ppvtr_36
	rows = map([(:lths, "Not a high school graduate"), (:hs, "High school graduate"), (:ltcoll, "Some college"), (:college, "College graduate")]) do (v, name)
		t = (cc2[!, v] .== 1) .& (cc2.treat .== 1)
		c = (cc2[!, v] .== 1) .& (cc2.treat .== 0)
		(education = name, effect = mean(y[t]) - mean(y[c]), se = sqrt(var(y[t]) / sum(t) + var(y[c]) / sum(c)), treated = sum(t), controls = sum(c))
	end
	DataFrame(rows)
end;

# ╔═╡ 7803e0cf-b25e-4f68-b747-e2a199b435bd
DataFrame(education = subclasses.education, effect = round.(subclasses.effect; digits=1), se = round.(subclasses.se; digits=1), treated = subclasses.treated, controls = subclasses.controls)

# ╔═╡ 812f0333-64e3-4f00-934b-fbc0ec0c33a0
md" ###### Weighting the subclass estimates by the number of children gives the average treatment effect (ATE, book: 6.5, se 1.04); by the number of treated children the average effect on the treated (ATT, book: 7.0, se 0.9); by the number of controls the effect on the controls (ATC, book: 6.4):"

# ╔═╡ ee1ba030-d18b-485e-aa15-9ad08e61ac9b
let
	combine_by(n) = (estimate = sum(subclasses.effect .* n) / sum(n), se = sqrt(sum(subclasses.se .^ 2 .* n .^ 2)) / sum(n))
	(ATE = combine_by(subclasses.treated .+ subclasses.controls), ATT = combine_by(subclasses.treated), ATC = combine_by(subclasses.controls))
end

# ╔═╡ f19c6ec8-ab87-4a51-a65a-bba3e4fa1fc8
md" ###### The intervention was designed for low-birth-weight, premature children, so the effect on the treated is the estimand of most interest.

### 20.7 Propensity score matching for the child care example.

###### Step 1: the confounders are all the available covariates, and the estimand is the ATT, so the treated group stays intact and matches are found among the controls.

###### Step 2: the propensity score, from a logistic regression of treatment on the covariates. `logit_pscores` returns the linear predictor at the posterior mode; columns can be variables or functions of the data (for interactions)."

# ╔═╡ 41ede955-05a1-40e7-8d26-875bf1af4167
function logit_pscores(df, cols; prior_scale=2.5)
	X = hcat([Float64.(c isa Function ? c(df) : df[!, c]) for c in cols]...)
	Xs = [ones(size(X, 1)) (X .- mean(X; dims=1)) ./ std(X; dims=1)]
	z = Float64.(df.treat)
	β = zeros(size(Xs, 2))
	P = isinf(prior_scale) ? zeros(length(β), length(β)) : Diagonal(fill(1 / prior_scale^2, length(β)))
	for _ in 1:100   # Newton's method for the posterior mode
		p = 1 ./ (1 .+ exp.(-Xs * β))
		δ = (Xs' * ((p .* (1 .- p)) .* Xs) + P) \ (Xs' * (z .- p) .- P * β)
		β += δ
		maximum(abs.(δ)) < 1e-10 && break
	end
	Xs * β
end

# ╔═╡ 8702395a-92f1-4f65-b30b-840e8f53092e
ps_vars = [:bw, :bwg, :hispanic, :black, :b_marr, :lths, :hs, :ltcoll, :work_dur, :prenatal, :sex, :first, :preterm, :momage, :dayskidh, :income];

# ╔═╡ 9ce59c30-d00a-482b-b886-9a7b85965922
pscores = logit_pscores(cc2, ps_vars);

# ╔═╡ c6d31e71-9753-4cb5-8616-36ad9f66e94c
md" ###### Step 3: nearest-neighbor matching on the propensity score. Without replacement each control is used at most once (treated children are matched in data order); with replacement a control can be the match of several treated children. Both return counts: 1 for each treated child and the number of times each control is used."

# ╔═╡ 8ca0bcef-e13e-46da-b8a9-7866bfcf96d2
function matching(z, score; replace=false)
	cnts = Float64.(z)
	ctrl = findall(==(0), z)
	available = trues(length(ctrl))
	for i in findall(==(1), z)
		cand = replace ? eachindex(ctrl) : findall(available)
		k = cand[argmin(abs.(score[ctrl[cand]] .- score[i]))]
		cnts[ctrl[k]] += 1
		replace || (available[k] = false)
	end
	cnts
end

# ╔═╡ 35faa4a5-6cf4-41be-a0cb-c21b8f12a689
begin
	matches = matching(cc2.treat, pscores)
	matches_wr = matching(cc2.treat, pscores; replace=true)
	(matched_controls = count(>(0), matches[cc2.treat .== 0]), distinct_controls_wr = count(>(0), matches_wr[cc2.treat .== 0]))
end

# ╔═╡ 1b40148a-5848-406d-b7fd-fc3d6c0ca548
md" ###### Step 4: balance and overlap. Figure 20.9: standardized differences before (open circles) and after matching without replacement (solid circles)."

# ╔═╡ 46ec5f7c-cad0-435f-9ea8-ca5e8d8005de
let
	bal = balance(cc2, covs, matches)
	f = Figure(; size=(700, 500))
	ax = Axis(f[1, 1]; title="Absolute Standardized Difference in Means")
	balance_plot!(ax, bal, cov_names)
	f
end

# ╔═╡ 4541b5cf-31df-4344-a520-7897929cd883
md" ###### Figure 20.13: matching with replacement; binary covariates as absolute differences in means, continuous ones standardized."

# ╔═╡ c87d1e47-07b1-4259-94a5-b86fd98676d2
let
	bal = balance(cc2, covs, matches_wr)
	b, c = bal[bal.binary, :], bal[.!bal.binary, :]
	f = Figure(; size=(1000, 450))
	ax = Axis(f[1, 1]; title="Absolute Difference in Means")
	balance_plot!(ax, b, cov_names[bal.binary]; standardized=false)
	ax = Axis(f[1, 2]; title="Absolute Standardized Difference in Means")
	balance_plot!(ax, c, cov_names[.!bal.binary])
	f
end

# ╔═╡ a50aaca9-8be0-4145-99bf-b7b8bc73ac59
md" ###### Figure 20.14: logit propensity scores for treated (black) and control children (grey), (a) before matching, omitting controls below −20, and (b) after matching with replacement."

# ╔═╡ 65695a9a-cf31-4114-b2d5-42d1de26803a
let
	f = Figure(; size=(1000, 380))
	t, c = cc2.treat .== 1, cc2.treat .== 0
	ax = Axis(f[1, 1]; title="before matching", xlabel="logit propensity scores", ylabel="Density")
	keep = c .& (pscores .> -20)
	hist!(ax, pscores[keep]; bins=-20:1:6, normalization=:pdf, color=(:grey, 0.4), strokewidth=1, strokecolor=:grey)
	hist!(ax, pscores[t]; bins=-20:1:6, normalization=:pdf, color=(:black, 0.0), strokewidth=1.5, strokecolor=:black)
	ax = Axis(f[1, 2]; title="after matching", xlabel="logit propensity scores", ylabel="Density")
	mc = c .& (matches_wr .> 0)
	hist!(ax, pscores[mc]; bins=-20:1:6, weights=matches_wr[mc], normalization=:pdf, color=(:grey, 0.4), strokewidth=1, strokecolor=:grey)
	hist!(ax, pscores[t]; bins=-20:1:6, normalization=:pdf, color=(:black, 0.0), strokewidth=1.5, strokecolor=:black)
	f
end

# ╔═╡ f6f77240-6651-48ce-89a4-55e5d676e349
md" ###### The number of treated children with propensity scores above the largest control score (12 in the book), and of controls below −20:"

# ╔═╡ 7c13e7e5-6852-4a42-9cba-c4f15990533f
(treated_above_controls = sum(pscores[cc2.treat .== 1] .> maximum(pscores[cc2.treat .== 0])), controls_below_minus_20 = sum(pscores[cc2.treat .== 0] .< -20))

# ╔═╡ 824192ff-d98f-46e2-bb75-2e6418a471ed
md" ###### Repeating steps 2 to 4: the book settled on a messier propensity model with transformed variables (`bwT`, `pretermT`, `dayskidT`, already in the data) and interactions:"

# ╔═╡ 242760f5-1f8a-4357-8b89-2ce281ce7c6f
ps_vars_2 = Any[:bw, :preterm, :dayskidh, :sex, :hispanic, :b_marr, :lths, :hs, :ltcoll, :work_dur, :prenatal, :momage, :income, :bwT, :pretermT,
	d -> d.black .* d.dayskidT, d -> d.b_marr .* d.bw, d -> d.b_marr .* d.preterm, d -> d.b_marr .* d.dayskidT, d -> d.bw .* d.income];

# ╔═╡ 1474b537-b2ce-4f83-83f2-f20ac58d0b5b
begin
	pscores_2 = logit_pscores(cc2, ps_vars_2)
	matches_2 = matching(cc2.treat, pscores_2)
	matches_2_wr = matching(cc2.treat, pscores_2; replace=true)
end;

# ╔═╡ fafd90e0-24da-40d3-bfab-34586d6ef15b
md" ###### Step 5: the treatment effect from a regression of the outcome on treatment and all the confounders, fit to the restructured data (weights are the matching counts). `wls` returns the coefficient of treatment and its standard error, robust when the weights are counts or inverse probabilities."

# ╔═╡ 91a7cf67-d373-43c1-aa15-4161b30c15dc
function wls(df, xs, w; robust=false)
	keep = w .> 0
	X = [ones(sum(keep)) Matrix{Float64}(df[keep, xs])]
	y = Float64.(df.ppvtr_36[keep])
	ww = w[keep]
	XtWX = X' * (ww .* X)
	β = XtWX \ (X' * (ww .* y))
	e = y .- X * β
	V = if robust
		m = sum(keep)
		inv(XtWX) * (X' * ((ww .^ 2 .* e .^ 2) .* X)) * inv(XtWX) * m / (m - 1)
	else
		sum(ww .* e .^ 2) / (sum(ww) - size(X, 2)) * inv(XtWX)
	end
	(estimate = round(β[2]; digits=1), se = round(sqrt(V[2, 2]); digits=1))
end

# ╔═╡ 0166c9cd-8ec7-47ae-9966-0d6871158165
te_vars = [:treat; ps_vars];

# ╔═╡ cd115b91-7b3d-4e67-a5cd-2a714e306434
md" ###### Book: 10.1 ± 1.5 matching without replacement, 10.6 ± 2.3 with replacement, and 11.4 ± 1.2 for the regression on the full data:"

# ╔═╡ 759796eb-2779-41ca-9bbf-7b804950e76f
(without_replacement = wls(cc2, te_vars, matches_2), with_replacement = wls(cc2, te_vars, matches_2_wr; robust=true),
	full_data = wls(cc2, te_vars, ones(nrow(cc2))))

# ╔═╡ 5e1f3c0b-b921-43d5-bb77-eebd08d56dc0
md" ###### Matching with replacement relies on few controls and is sensitive to small changes in the propensity scores. With the same model fit by maximum likelihood (no prior), the estimates are:"

# ╔═╡ 435ed820-fde0-4468-9cc8-d52aaf7b61ff
let
	ps = logit_pscores(cc2, ps_vars_2; prior_scale=Inf)
	(without_replacement = wls(cc2, te_vars, matching(cc2.treat, ps)), with_replacement = wls(cc2, te_vars, matching(cc2.treat, ps; replace=true); robust=true))
end

# ╔═╡ c486cde9-ca0a-4051-b9a4-4a10d3e0652c
md" ###### Geographic information: state indicators in the propensity model (the first model) and in the outcome regression (book: 8.0 ± 2.0 and 6.7 ± 2.4 for matching without and with replacement; 11.3 ± 1.4 for the full data):"

# ╔═╡ e76005a2-2ddb-442b-9f78-fa9d3bc44f31
states = [:st5, :st9, :st12, :st25, :st36, :st42, :st48, :st53];

# ╔═╡ 47c92d3c-e49e-4429-aa90-66d2c1adeff0
let
	ps = logit_pscores(cc2, [ps_vars; states])
	(without_replacement = wls(cc2, [te_vars; states], matching(cc2.treat, ps)),
		with_replacement = wls(cc2, [te_vars; states], matching(cc2.treat, ps; replace=true); robust=true),
		full_data = wls(cc2, [te_vars; states], ones(nrow(cc2))))
end

# ╔═╡ 5c878bb9-105a-4748-9696-57c4a10b6c6a
md" ###### The IHDP was in fact a randomized experiment, with an experimental estimate of 7.4 for this sample. The estimates that adjust for geography come closer to it than the unadjusted regression. Subclassifying on mother's education alone gave 7.0, but only because the biases from the other imbalances happen to cancel.

### 20.8 Restructuring to create balanced treatment and control groups.

###### Weighting by the inverse probability of treatment. Figure 20.15: a hypothetical study where low birth weight (LBW) is the only confounder; the effect is 0 for low-birth-weight and 10 for typical children (ATE 5). Weights 1/p for the treated and 1/(1 − p) for the controls, normed to average 1, create a balanced pseudo-population:"

# ╔═╡ 8d89a658-6c01-472a-aa4d-045822dc6df8
fig_20_15 = let
	d = DataFrame(n = [80, 50, 20, 50], lbw = [0, 1, 0, 1], z = [0, 0, 1, 1], y0 = [110, 90, 110, 90], y1 = [120, 90, 120, 90])
	d.y = ifelse.(d.z .== 1, d.y1, d.y0)
	d.p = [sum(d.n[(d.lbw .== x) .& (d.z .== 1)]) / sum(d.n[d.lbw .== x]) for x in d.lbw]
	w = ifelse.(d.z .== 1, 1 ./ d.p, 1 ./ (1 .- d.p))
	d.weight = w ./ (sum(d.n .* w) / sum(d.n))
	d.pseudo_n = d.n .* d.weight
	d
end

# ╔═╡ e16b22f7-dd99-4320-b362-5955b5e09ce5
let
	d = fig_20_15
	m(z; wt) = sum((d.n .* wt .* d.y)[d.z .== z]) / sum((d.n .* wt)[d.z .== z])
	(naive_treated = m(1; wt=1), naive_control = m(0; wt=1), weighted_difference = m(1; wt=d.weight) - m(0; wt=d.weight))
end

# ╔═╡ 6ee40d80-51da-41f1-98e0-6037568290dc
md" ###### For the ATT the treated get weight 1 and the controls p/(1 − p), normed among the controls. In the child care example, with the first propensity model (book: 8.6):"

# ╔═╡ 2335a497-df21-4195-ad77-f43dad707bfe
let
	p = 1 ./ (1 .+ exp.(-pscores))
	c = cc2.treat .== 0
	w = p ./ (1 .- p)
	w[c] .*= sum(c) / sum(w[c])
	w[.!c] .= 1
	wls(cc2, te_vars, w; robust=true)
end

# ╔═╡ f2d99ab0-f8b1-4a18-98c5-7236317d6995
md" ###### Figure 20.16: overlap of propensity scores from a poor model, using only the local unemployment rate. The overlap looks fine, but the model has little predictive power and leaves out the important confounders, so this overlap says nothing about the multivariate overlap of the groups."

# ╔═╡ 827c8221-ff66-4088-951d-8d72d76081b8
let
	ps3 = predict(glm(@formula(treat ~ unemp_rt), cc2, Binomial(), LogitLink()))
	ps3 = log.(ps3 ./ (1 .- ps3))
	t, c = cc2.treat .== 1, cc2.treat .== 0
	f = Figure(; size=(600, 380))
	ax = Axis(f[1, 1]; xlabel="logit propensity scores", ylabel="Density")
	edges = range(extrema(ps3)...; length=25)
	hist!(ax, ps3[c]; bins=edges, normalization=:pdf, color=(:grey, 0.4), strokewidth=1, strokecolor=:grey)
	hist!(ax, ps3[t]; bins=edges, normalization=:pdf, color=(:black, 0.0), strokewidth=1.5, strokecolor=:black)
	f
end

# ╔═╡ 2a64f7bf-a9fd-4aa2-804a-6b29a7d984fb
md" ###### Beyond balance in means: the ratio of standard deviations, treated over (matched) controls, for the continuous variables, unmatched, matched without (MwoR) and with replacement (MwR). The unmatched ratios are the book's (0.50, 0.95, 2.07, 1.86, 0.27, 0.07); the matched ones depend on the particular matches, which differ a little from the book's:"

# ╔═╡ 1101ad66-5292-4630-ad65-06a75ea51369
let
	vars = [:bw, :preterm, :dayskidh, :momage, :income, :age]
	t, c = cc2.treat .== 1, cc2.treat .== 0
	wsd(x, w) = sqrt(sum(w .* (x .- sum(w .* x) / sum(w)) .^ 2) / (sum(w) - 1))
	ratio(v, w) = round(std(cc2[t, v]) / wsd(Float64.(cc2[c, v]), w[c]); digits=2)
	DataFrame(variable = vars, unmatched = [ratio(v, ones(nrow(cc2))) for v in vars],
		MwoR = [ratio(v, matches) for v in vars], MwR = [ratio(v, matches_wr) for v in vars])
end

# ╔═╡ 46530501-f0ca-4db9-9d3e-e71c64c14a30
md" ### 20.9 Additional considerations with observational studies.

###### The chapter ends with a discussion of when observational studies can approximate experiments, defining the treatment and the time of assignment, and the remaining risk that ignorability fails; see the book."

# ╔═╡ Cell order:
# ╠═8de2769c-96f8-4dcc-9b71-ef8ec4c660aa
# ╠═263a871d-22a3-41f5-9f97-e760f41a5267
# ╠═f9b4c0fd-0ecc-4cd0-ac18-bea2e1d844a4
# ╟─a687e57b-f0df-4b20-80bd-ce744f5fa5d9
# ╟─944712b5-0856-4026-b616-335a241307db
# ╟─f0ea7b9b-9474-4ff9-8c6f-cd60d769a8ab
# ╟─8e2b8c1a-1b72-4b33-8ec8-0e5deec33b55
# ╠═7a5901a1-2c3b-4fd8-8a5e-c01012831da8
# ╠═46fd6428-e04c-4c67-88f6-990ec70b4211
# ╟─33be8381-f5ac-4207-942b-d647bfbc80a2
# ╠═49037001-8681-4252-bf66-bec55c67f8b0
# ╠═11337324-e272-4387-a7e4-71472b316dff
# ╠═93ca97f7-9e92-4304-b0d8-662d48e9dd09
# ╠═dd7fd373-040a-4838-88af-adc691457ad0
# ╟─ff9f9408-e92d-4ec5-9e13-1efa089dbf89
# ╠═bbf995fb-dc71-4d5a-aec1-9f82ad9afaa7
# ╟─8358cf0e-cee2-4e0d-83a5-e55749eee3a9
# ╠═7d728c02-bff3-44de-988c-9a142a0dc645
# ╟─47a2a853-f42e-47ff-a307-4f99aa639b35
# ╠═2b64fcae-7bd5-43ae-9097-fce6ac1bb63f
# ╠═7803e0cf-b25e-4f68-b747-e2a199b435bd
# ╟─812f0333-64e3-4f00-934b-fbc0ec0c33a0
# ╠═ee1ba030-d18b-485e-aa15-9ad08e61ac9b
# ╟─f19c6ec8-ab87-4a51-a65a-bba3e4fa1fc8
# ╠═41ede955-05a1-40e7-8d26-875bf1af4167
# ╠═8702395a-92f1-4f65-b30b-840e8f53092e
# ╠═9ce59c30-d00a-482b-b886-9a7b85965922
# ╟─c6d31e71-9753-4cb5-8616-36ad9f66e94c
# ╠═8ca0bcef-e13e-46da-b8a9-7866bfcf96d2
# ╠═35faa4a5-6cf4-41be-a0cb-c21b8f12a689
# ╟─1b40148a-5848-406d-b7fd-fc3d6c0ca548
# ╠═46ec5f7c-cad0-435f-9ea8-ca5e8d8005de
# ╟─4541b5cf-31df-4344-a520-7897929cd883
# ╠═c87d1e47-07b1-4259-94a5-b86fd98676d2
# ╟─a50aaca9-8be0-4145-99bf-b7b8bc73ac59
# ╠═65695a9a-cf31-4114-b2d5-42d1de26803a
# ╟─f6f77240-6651-48ce-89a4-55e5d676e349
# ╠═7c13e7e5-6852-4a42-9cba-c4f15990533f
# ╟─824192ff-d98f-46e2-bb75-2e6418a471ed
# ╠═242760f5-1f8a-4357-8b89-2ce281ce7c6f
# ╠═1474b537-b2ce-4f83-83f2-f20ac58d0b5b
# ╟─fafd90e0-24da-40d3-bfab-34586d6ef15b
# ╠═91a7cf67-d373-43c1-aa15-4161b30c15dc
# ╠═0166c9cd-8ec7-47ae-9966-0d6871158165
# ╟─cd115b91-7b3d-4e67-a5cd-2a714e306434
# ╠═759796eb-2779-41ca-9bbf-7b804950e76f
# ╟─5e1f3c0b-b921-43d5-bb77-eebd08d56dc0
# ╠═435ed820-fde0-4468-9cc8-d52aaf7b61ff
# ╟─c486cde9-ca0a-4051-b9a4-4a10d3e0652c
# ╠═e76005a2-2ddb-442b-9f78-fa9d3bc44f31
# ╠═47c92d3c-e49e-4429-aa90-66d2c1adeff0
# ╟─5c878bb9-105a-4748-9696-57c4a10b6c6a
# ╠═8d89a658-6c01-472a-aa4d-045822dc6df8
# ╠═e16b22f7-dd99-4320-b362-5955b5e09ce5
# ╟─6ee40d80-51da-41f1-98e0-6037568290dc
# ╠═2335a497-df21-4195-ad77-f43dad707bfe
# ╟─f2d99ab0-f8b1-4a18-98c5-7236317d6995
# ╠═827c8221-ff66-4088-951d-8d72d76081b8
# ╟─2a64f7bf-a9fd-4aa2-804a-6b29a7d984fb
# ╠═1101ad66-5292-4630-ad65-06a75ea51369
# ╟─46530501-f0ca-4db9-9d3e-e71c64c14a30
