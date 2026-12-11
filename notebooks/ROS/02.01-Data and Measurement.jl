### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5084b8f0-65ac-4704-b1fc-2a9008132bd7
using Pkg

# ╔═╡ b7807e15-a5ca-4338-ba65-7df3e7e2aee3
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ f71640c9-3918-475e-b32b-c85424bbcf5e
begin
	# Specific to this notebook
    using GLM

	# Graphics related
    using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ eb7ea04a-da52-4e69-ac3e-87dc7f014652
md"## See chapter 2 in Regression and Other Stories."

# ╔═╡ d7543b63-52d3-449b-8ce3-d979c23f8b95
md" ###### Widen the notebook."

# ╔═╡ ed172871-fa4d-4111-ac0a-341898917948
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

# ╔═╡ 4755dab0-d228-41d3-934a-56f2863a5652
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ ab84df44-ddde-4b7e-9370-b22646fe0a3b
md" ### 2.1 Examining where data come from."

# ╔═╡ 6c2043f4-dcbd-4535-a5ae-61c109519879
hdi = CSV.read(ros_datadir("HDI", "hdi.csv"), DataFrame)

# ╔═╡ d7b5bfec-3ca7-46fe-aed5-094ee266016b
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title = "HDI",
		xlabel = "HDI rank of state", ylabel = "HDI index")
	limits!(ax, 0, 60, 0.7, 1)
	scatter!(hdi.rank, hdi.hdi)
	selection = 1:20:50
	scatter!(hdi.rank[selection], hdi.hdi[selection]; color=:darkred)
	for i in selection
		lines!([hdi.rank[i], hdi.rank[i] + 3], 
			[hdi.hdi[i], hdi.hdi[i] + 0.015]; color=:grey)
		text!(hdi.rank[i] + 3, hdi.hdi[i] + 0.015; text=hdi.state[i], fontsize = 10)
	end
	selection = [4, 51]
	scatter!(hdi.rank[selection], hdi.hdi[selection]; color=:darkred)
	for i in selection
		lines!([hdi.rank[i], hdi.rank[i] + 3], 
			[hdi.hdi[i], hdi.hdi[i] - 0.015]; color=:grey)
		text!(hdi.rank[i] + 3, hdi.hdi[i] - 0.023; text=hdi.state[i], fontsize = 10)
	end
	selection = 45:3:50
	scatter!(hdi.rank[selection], hdi.hdi[selection]; color=:darkred)
	for i in selection
		lines!([hdi.rank[i], hdi.rank[i] + 3], 
			[hdi.hdi[i], hdi.hdi[i] + 0.015]; color=:grey)
		text!(hdi.rank[i] + 3, hdi.hdi[i] + 0.015; text=hdi.state[i], fontsize = 10)
	end
	f
end

# ╔═╡ 2dd08df7-a6dd-4a19-a673-a98c43e4d552
begin
	votes = CSV.read(ros_datadir("HDI", "votes.csv"), DataFrame; 
		delim=",", stringtype=String, pool=false)
	votes[votes.st_year .== 2000, [:st_state, :st_stateabb, :st_income]]
end

# ╔═╡ c4d6df3e-3cc9-4588-84e6-fe7265f01027
let
	tmp = votes[votes.st_year .== 2000, [:st_state, :st_stateabb, :st_income]]
	votes2 = DataFrame(state=tmp.st_state, abbr=tmp.st_stateabb,
		income=tmp.st_income)
	global hdivotes = innerjoin(hdi, votes2, on = :state)
end

# ╔═╡ 696eb9b0-f239-425b-8b71-802dfd9d8a42
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title = "HDI ~ income",
		xlabel = "Average state income in 2000",
		ylabel = "Human Development Index")
	for i in 1:size(hdivotes, 1)
		if length(hdivotes.abbr[i]) > 0
			text!(hdivotes.income[i], hdivotes.hdi[i]; text=hdivotes.abbr[i], fontsize = 10)
		end
	end
	hdivotes.rank_hdi = tiedrank(hdivotes.hdi)
	global hdivotes2 = sort(hdivotes, :income)
	ax = Axis(f[1, 2]; title = "Ranked HDI ~ ranked income",
		xlabel = "Rank of average state income in 2000",
		ylabel = "Rank of Human Development Index")
	for i in 1:size(hdivotes2, 1)
		if length(hdivotes2.abbr[i]) > 0
			text!(i, hdivotes2.rank_hdi[i]; text=hdivotes2.abbr[i], fontsize = 10)
		end
	end
	current_figure()
end

# ╔═╡ 1cebb5eb-0ae1-4ee4-bf0f-7695b653f721
hdivotes2

# ╔═╡ b0f4c1de-5b1d-4595-b891-31c3a0396c0c
stan2_1 = "
data {
	int N;
	vector[N] rank_hdi;
	vector[N] rank_income;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	mu = a + b * rank_income;
	a ~ normal(0, 5);
	b ~ normal(0, 5);
	sigma ~ exponential(1);
	rank_hdi ~ normal(mu, sigma);
}";

# ╔═╡ 63641488-f75f-4380-a187-a127dc4a84fb
let
	data = (N = size(hdivotes2, 1), rank_income = collect(1:size(hdivotes2, 1)), rank_hdi = hdivotes2.rank_hdi)
	global m2_1s = StanModel("hdi", stan2_1)
	global fit2_1s = stan(m2_1s, Sample(); data)
	fit_summary(fit2_1s, [:lp__, :a, :b, :sigma])
end

# ╔═╡ a96a5658-33c6-4f73-8e5e-bb74b2e7fec1
begin
	post2_1s_df = posterior_df(fit2_1s)
	ms2_1s = model_summary(post2_1s_df, [:a, :b, :sigma])
end

# ╔═╡ 1bcc7dde-85ef-48b7-b7ff-9d9560bdc16d
let
	ā, b̄, σ = ms2_1s[:, :median]
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title = "HDI ~ income",
		xlabel = "Average state income in 2000",
		ylabel = "Human Development Index")
	for i in 1:size(hdivotes, 1)
		if length(hdivotes.abbr[i]) > 0
			text!(hdivotes.income[i], hdivotes.hdi[i]; text=hdivotes.abbr[i], fontsize = 10)
		end
	end
	ax = Axis(f[1, 2]; title = "Ranked HDI ~ ranked income",
		xlabel = "Rank of average state income in 2000",
		ylabel = "Rank of Human Development Index")
	for i in 1:size(hdivotes2, 1)
		if length(hdivotes2.abbr[i]) > 0
			text!(i, hdivotes2.rank_hdi[i]; text=hdivotes2.abbr[i], fontsize = 10)
		end
	end
	x = 0:52
	lines!(x, ā .+ b̄ .* x; color=:red)
	f
end

# ╔═╡ b95f75e1-5eb8-4862-9f52-1adebc4ec533
md" ### 2.2 Validity and reliability."

# ╔═╡ c21d2adf-d210-4f5d-8d1f-6a0c83d8679d
begin
	pew_pre_raw = CSV.read(ros_datadir("Pew", "pew.csv"), DataFrame; missingstring="NA", pool=false)
	pew_pre = pew_pre_raw[:, [:survey, :regicert,  :party, :state, :heat2, :heat4, :income2, :party4, :date,
		:weight, :voter_weight2, :pid, :ideology, :inc]]
end

# ╔═╡ add96785-f500-4981-a552-87cde06677e6
pid_incprob = CSV.read(ros_datadir("Pew", "pid_incprop.csv"), DataFrame; missingstring="NA", pool=false)

# ╔═╡ cd09e1ca-0b6c-437c-9eba-c571347a0832
ideo_incprob = CSV.read(ros_datadir("Pew", "ideo_incprop.csv"), DataFrame; missingstring="NA", pool=false)

# ╔═╡ 68ffb634-7521-44ab-804b-b92a603d6aae
begin
	party_incprob_df = CSV.read(ros_datadir("Pew", "party_incprop.csv"), DataFrame; missingstring="NA", pool=false)
	party_incprob = reshape(Array(party_incprob_df)[:, 2:end], :, 3, 9)
	party_incprob[:, :, 9]
end

# ╔═╡ f19cabdb-3af5-4ab7-981e-601c15e9829b
let
	x1 = 1.0:1.0:9.0
	f = Figure(; size= default_figure_resolution)
	ax = Axis(f[1, 1], title = "Self-declared political ideology by income",
		xlabel = "Income category", ylabel = "Vote fraction")
	limits!(ax, 1, 9, 0, 1)
	for i in 1:6
		sca1 = scatter!(x1, Array(ideo_incprob[i, 2:end]))
		lin = lines!(x1, Array(ideo_incprob[i, 2:end]))
		band!(x1, fill(0, length(x1)), Array(ideo_incprob[i, 2:end]);
			color = (:blue, 0.25), label = "Label")
	end
	text!(3.2, 0.945; text="Very conservative", fontsize=15)
	text!(3.9, 0.78; text="Conservative", fontsize=15)
	text!(4.0, 0.4; text="Moderate", fontsize=15)
	text!(4.2, 0.1; text="Liberal", fontsize=15)
	text!(3.8, 0.0075; text="Very liberal", fontsize=15)
	ax = Axis(f[1, 2], title = "Self-declared party identification by income",
		xlabel = "Income category", ylabel = "Vote fraction")
	limits!(ax, 1, 9, 0, 1)
	for i in 1:6
		sca1 = scatter!(x1, Array(pid_incprob[i, 2:end]))
		lin = lines!(x1, Array(pid_incprob[i, 2:end]))
		band!(x1, fill(0, length(x1)), Array(pid_incprob[i, 2:end]);
			color = (:blue, 0.25), label = "Label")
	end
	text!(4.0, 0.87; text="Republican", fontsize=15)
	text!(4.15, 0.675; text="Lean Rep", fontsize=15)
	text!(3.95, 0.53; text="Independent", fontsize=15)
	text!(4.2, 0.4; text="Lean Dem", fontsize=15)
	text!(4.1, 0.19; text="Democrat", fontsize=15)
	current_figure()
end

# ╔═╡ 20b7fa5b-0272-443f-afee-e945584d8bfc
md" ### 2.3 All graphs are comparisons."

# ╔═╡ 3a5363ed-e6c9-4c85-9c6e-8f74e99be6be
health = CSV.read(ros_datadir("HealthExpenditure", "healthdata.csv"), DataFrame; missingstring="NA", pool=false)

# ╔═╡ e0b04e8a-5d51-4331-8483-4c4f038aa5e7
expm = lm(@formula(lifespan ~ spending), health)

# ╔═╡ 391822fa-dc53-4f02-b7de-fcf627c6fd8a
â, b̂ = coef(expm)

# ╔═╡ 4dc4adec-a059-4332-81fd-e77a675eb40b
let
	x = 0:8000
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1], title = "Health expenditure of 30 `western` countries",
		xlabel = "Spending [PPP US\$]", ylabel = "Life expectancy [years]")
	limits!(ax, 0, 8100, 73, 83)
	sca = scatter!(health.spending, health.lifespan; color=:darkred)
	lin = lines!(x, â .+ b̂ * x; color=:lightblue)
	for i in 1:nrow(health)
		if health.country[i] == "UK"
			text!(health.spending[i]+40, health.lifespan[i]-0.25; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Finland"
			text!(health.spending[i]-100, health.lifespan[i]+0.1; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Greece"
			text!(health.spending[i]-300, health.lifespan[i]-0.25; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Sweden"
			text!(health.spending[i]-180, health.lifespan[i]-0.25; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Ireland"
			text!(health.spending[i]-150, health.lifespan[i]-0.25; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Netherlands"
			text!(health.spending[i]+50, health.lifespan[i]+0.01; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Germany"
			text!(health.spending[i]-350, health.lifespan[i]+0.08; text=health.country[i], fontsize=8)
		elseif health.country[i] == "Austria"
			text!(health.spending[i]+30, health.lifespan[i]-0.2; text=health.country[i], fontsize=8)
		else
			text!(health.spending[i]+60, health.lifespan[i]-0.1; text=health.country[i], fontsize=8)
		end
	end
	current_figure()
end

# ╔═╡ caf0483a-eab8-419a-b04a-57fce2c261a8
md" #### Names example."

# ╔═╡ 149ad128-8194-48ac-90ce-b7d09f2c1272
cleannames = CSV.read(ros_datadir("Names", "allnames_clean.csv"), DataFrame)

# ╔═╡ 08306ca7-8411-410a-a1d7-8e9cf7ed9c4d
size(cleannames)

# ╔═╡ 3ae0c23a-c447-483f-b580-95fec4b6b922
names(cleannames)

# ╔═╡ 86ce4828-82aa-43a4-809f-4172090166ee
df = cleannames[cleannames.sex .== "M", ["name", "sex", "X1906", "X1956", "X2006"]]

# ╔═╡ 4e743208-1a83-49cc-bfbf-70e2d0fb4103
letters = 'a':'z';

# ╔═╡ 649b44be-4243-4a43-b0ae-ccdb6f10b4df
function count_letters(df::DataFrame, years::Vector{String})
	letter_counts = DataFrame()
	for year in Symbol.(years)
		
		!(year in Symbol.(names(df))) && begin
			@warn "The year $(year) is not present in df."
			continue
		end
		
		tmpdf = df[:, [:name, year]]
		
		yrcounts = zeros(Int, length(letters))
		for (ind, letter) in enumerate(letters)
			yrcounts[ind] = sum(filter(row -> row.name[end] == letter, tmpdf)[:, 2])
		end
		letter_counts[!, year] = 100 * yrcounts / sum(yrcounts)
	end
	letter_counts
end

# ╔═╡ bfe5d5ae-f335-4ef2-ba77-16047a527211
letter_count = count_letters(df, ["X1906", "X1956", "X2006"])

# ╔═╡ b48058d6-a7bd-4e35-9382-4b89172b612b
sum.(eachcol(letter_count))

# ╔═╡ ed3e4a1a-986a-48e3-b333-9d9cd5f03591
let
	f = Figure(;size=default_figure_resolution)
	for (ind, year) in enumerate(["X1906", "X1956", "X2006"])
		ax = Axis(f[ind, 1], title="Last letters in boy's names in $(year[2:end])",
			ylabel="Perc of names")
		ax.xticks = (0:27, vcat(" ", string.(letters), " "))
		barplot!(f[ind, 1], 1:26, letter_count[:, Symbol(year)], width=0.8, gap=0.01)
	end
	f
end

# ╔═╡ 738c9b8c-1b2c-4f70-92c5-fe8fb1e252cc
all_letter_count = count_letters(cleannames[cleannames.sex .== "M", :], names(cleannames[:, vcat(4:end)]))

# ╔═╡ 4ef9003a-84fa-4b2f-baa6-d43fd059ed89
all_letter_count[:, "X1906"]

# ╔═╡ 243ee045-12b7-40e5-a1a6-3a0a598d7cdd
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1], title="Last letters in boys' names over time",
		ylabel="Perc of all boys' names that year")
	years = 1880:2010
	ax.xticks = 1900:25:2000

	for l in 1:length(letters)
		col = :lightgrey
		if letters[l] == 'n'
			col = :darkblue
		elseif letters[l] == 'd'
			col = :darkred
		elseif letters[l] == 'y'
			col = :darkgreen
		end
		if maximum(Array(all_letter_count)[l,:]) > 1
			lines!(years, Array(all_letter_count)[l,:], color=col)
		end
		text!(1985, 25; text="n", fontsize=15)
		text!(1935, 18; text="d", fontsize=15)
		text!(1985, 11; text="y", fontsize=15)

	end
	current_figure()
end

# ╔═╡ 6b5e6ea1-a66f-4c4b-b220-ebc05f96ea5e
md" ### 2.4 Data and adjustment."

# ╔═╡ 03c99851-14fb-4a2e-8277-e29a6ec84014
md" #### Concentration of names (figure 2.9)."

# ╔═╡ c63c7e7a-803e-4fd4-9d48-da39e431ae40
topten = let
	years = 1880:2010
	df = DataFrame(year=years, boys=0.0, girls=0.0)
	for (i, y) in enumerate(years)
		for (sex, col) in (("M", :boys), ("F", :girls))
			counts = cleannames[cleannames.sex .== sex, "X$y"]
			df[i, col] = 100 * sum(partialsort(counts, 1:10; rev=true)) / sum(counts)
		end
	end
	df
end

# ╔═╡ c8e09cf4-90f4-470c-99bd-b7e282470b37
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Total popularity of top 10 names each year, by sex",
		xlabel="Year", ylabel="Percentage of all names that year", xticks=1900:50:2000)
	ylims!(ax, 0, 45)
	lines!(topten.year, topten.boys; color=:darkblue)
	lines!(topten.year, topten.girls; color=:darkred)
	text!(1902, 35; text="Boys", fontsize=15)
	text!(1911, 20; text="Girls", fontsize=15)
	f
end

# ╔═╡ 2c8c52c6-0151-4055-ba7a-79b45a94a6b4
md" #### Swings in congressional elections (figure 2.10)."

# ╔═╡ f4499516-705a-4e13-94d5-f08ebd5d40df
congress = CSV.read(ros_datadir("Congress", "congress_swings.csv"), DataFrame)

# ╔═╡ b75d0cd7-95ab-4230-a57b-9ac84d2ae0e7
let
	regions = ["Northeast", "Midwest", "South", "West"]
	f = Figure(; size=(1000, 750))
	for (row, year) in enumerate([1948, 1968, 1988])
		c1 = congress[congress.year .== year, :]
		c2 = congress[congress.year .== year + 2, :]
		region = c1.state .÷ 20 .+ 1
		dvote1 = c1.dvote ./ (c1.dvote .+ c1.rvote)
		dvote2 = c2.dvote ./ (c2.dvote .+ c2.rvote)
		contested = (abs.(dvote1 .- 0.5) .< 0.3) .& (abs.(dvote2 .- 0.5) .< 0.3)
		Label(f[row, 0], "$year\nto\n$(year + 2)"; tellheight=false)
		for j in 1:4
			ax = Axis(f[row, j]; title = row == 1 ? regions[j] : "",
				ylabel = j == 1 ? "Vote swing" : "",
				xlabel = row == 3 ? "Dem. vote in election 1" : "",
				xticks = ([0.25, 0.5, 0.75], ["25%", "50%", "75%"]),
				yticks = ([-0.25, 0, 0.25], ["-25%", "0", "25%"]),
				xticklabelsvisible = row == 3,
				xgridvisible=false, ygridvisible=false)
			limits!(ax, 0.15, 0.85, -0.4, 0.35)
			hlines!(ax, 0; color=:black, linewidth=1)
			# Gray: incumbents running for reelection; black: open seats
			for (inc, col, ms) in ((1, :gray60, 4), (0, :black, 7))
				ok = contested .& (abs.(c1.inc) .== inc) .& (region .== j)
				scatter!(ax, dvote1[ok], dvote2[ok] .- dvote1[ok]; color=col, markersize=ms)
			end
		end
	end
	f
end

# ╔═╡ 58ee119b-786d-4d60-9dbb-aca80ca8c4ef
md" Figure 2.5 (redistricting) is not included: ROS-Examples has the plot, but not its data."

# ╔═╡ 3edd379f-ffe8-4b85-a5ff-55e9634fb00a
md" #### Age adjustment of death rates (figures 2.11 and 2.12)."

# ╔═╡ 5aa01ba0-30f7-4b38-94cf-e31e3c1dafb6
deaths = CSV.read(ros_datadir("AgePeriodCohort", "white_nonhisp_death_rates_by_sex.csv"), DataFrame)

# ╔═╡ 61473377-ac70-462d-8367-fe4764d03c17
mortality = let
	d = deaths[45 .<= deaths.Age .<= 54, :]
	both = combine(groupby(d, [:Year, :Age]), :Deaths => sum => :Deaths,
		:Population => sum => :Population)
	sort!(both, [:Year, :Age])
	pop(y) = both[both.Year .== y, :Population]
	rate(y) = both[both.Year .== y, :Deaths] ./ pop(y)
	wmean(x, w) = sum(x .* w) / sum(w)
	years = 1999:2013
	df = DataFrame(year=years)
	df.raw = [sum(both[both.Year .== y, :Deaths]) / sum(pop(y)) for y in years]
	df.avg_age = [wmean(45:54, pop(y)) for y in years]
	# Expected if the age-specific rates had stayed at their 2013 level
	df.expected = [wmean(rate(2013), pop(y)) for y in years]
	# Age adjusted: uniform, 1999 and 2013 age distributions
	df.adj_flat = [mean(rate(y)) for y in years]
	df.adj_1999 = [wmean(rate(y), pop(1999)) for y in years]
	df.adj_2013 = [wmean(rate(y), pop(2013)) for y in years]
	for (male, col) in ((0, :women), (1, :men))
		s = d[d.Male .== male, :]
		df[!, col] = [mean(s[s.Year .== y, :Rate]) for y in years]
	end
	df
end

# ╔═╡ eff4d640-d6ec-431c-83f8-ad4247f7b94d
let
	m = mortality
	f = Figure(; size=(1200, 450))
	ax = Axis(f[1, 1]; title="Raw death rates\nfor 45-54-year-old non-Hisp whites",
		ylabel="Death rate among non-Hisp whites 45-54")
	lines!(ax, m.year, m.raw; color=:black)
	ax = Axis(f[1, 2]; title="But the average age in this group is going up!",
		ylabel="Avg age among non-Hisp whites 45-54")
	lines!(ax, m.year, m.avg_age; color=:black)
	ax = Axis(f[1, 3]; title="The trend in raw death rates since 2005\ncan be explained by age-aggregation bias",
		ylabel="Death rate for 45-54 non-Hisp whites")
	lines!(ax, m.year, m.raw; color=:black)
	lines!(ax, m.year, m.expected; color=:green4)
	text!(ax, 2005.5, 0.00395; text="Raw death rate", align=(:center, :center))
	text!(ax, 2001.5, 0.00408; text="Expected just from\nage shift", color=:green4,
		align=(:center, :center))
	f
end

# ╔═╡ 6632c7eb-d1a2-4865-8b8c-5187cb2bf31f
let
	m = mortality
	rel(x) = x ./ x[1]
	f = Figure(; size=(1200, 450))
	ax = Axis(f[1, 1]; title="Trend in age-adjusted death rate\nfor 45-54-year-old non-Hisp whites",
		ylabel="Age-adj death rate, relative to 1999")
	lines!(ax, m.year, rel(m.adj_flat); color=:black)
	ax = Axis(f[1, 2]; title="It doesn't matter too much what age adjustment\nyou use for 45-54-year-old non-Hisp whites",
		ylabel="Age-adj death rate, relative to 1999")
	lines!(ax, m.year, rel(m.adj_flat); color=:black)
	lines!(ax, m.year, rel(m.adj_1999); color=:black, linestyle=:dash)
	lines!(ax, m.year, rel(m.adj_2013); color=:black, linestyle=:dot)
	text!(ax, 2003, 1.055; text="Using 1999\nage dist", align=(:center, :center))
	text!(ax, 2004, 1.030; text="Using 2013\nage dist", align=(:center, :center))
	ax = Axis(f[1, 3]; title="Age-adjusted death rates for non-Hispanic whites\naged 45-54: Trends for women and men",
		ylabel="Death rate relative to 1999")
	ylims!(ax, 1, 1.1)
	lines!(ax, m.year, rel(m.women); color=:red)
	lines!(ax, m.year, rel(m.men); color=:blue)
	text!(ax, 2011.5, 1.068; text="Women", color=:red, align=(:center, :center))
	text!(ax, 2010.5, 1.014; text="Men", color=:blue, align=(:center, :center))
	f
end

# ╔═╡ 9e210c47-46ba-4355-a302-586018adcad3
md" Figure 2.13 (death rates by region) is not included: its data are not in ROS-Examples."

# ╔═╡ Cell order:
# ╟─eb7ea04a-da52-4e69-ac3e-87dc7f014652
# ╟─d7543b63-52d3-449b-8ce3-d979c23f8b95
# ╠═ed172871-fa4d-4111-ac0a-341898917948
# ╠═5084b8f0-65ac-4704-b1fc-2a9008132bd7
# ╠═b7807e15-a5ca-4338-ba65-7df3e7e2aee3
# ╟─4755dab0-d228-41d3-934a-56f2863a5652
# ╠═f71640c9-3918-475e-b32b-c85424bbcf5e
# ╟─ab84df44-ddde-4b7e-9370-b22646fe0a3b
# ╠═6c2043f4-dcbd-4535-a5ae-61c109519879
# ╠═d7b5bfec-3ca7-46fe-aed5-094ee266016b
# ╠═2dd08df7-a6dd-4a19-a673-a98c43e4d552
# ╠═c4d6df3e-3cc9-4588-84e6-fe7265f01027
# ╠═696eb9b0-f239-425b-8b71-802dfd9d8a42
# ╠═1cebb5eb-0ae1-4ee4-bf0f-7695b653f721
# ╠═b0f4c1de-5b1d-4595-b891-31c3a0396c0c
# ╠═63641488-f75f-4380-a187-a127dc4a84fb
# ╠═a96a5658-33c6-4f73-8e5e-bb74b2e7fec1
# ╠═1bcc7dde-85ef-48b7-b7ff-9d9560bdc16d
# ╟─b95f75e1-5eb8-4862-9f52-1adebc4ec533
# ╠═c21d2adf-d210-4f5d-8d1f-6a0c83d8679d
# ╠═add96785-f500-4981-a552-87cde06677e6
# ╠═cd09e1ca-0b6c-437c-9eba-c571347a0832
# ╠═68ffb634-7521-44ab-804b-b92a603d6aae
# ╠═f19cabdb-3af5-4ab7-981e-601c15e9829b
# ╟─20b7fa5b-0272-443f-afee-e945584d8bfc
# ╠═3a5363ed-e6c9-4c85-9c6e-8f74e99be6be
# ╠═e0b04e8a-5d51-4331-8483-4c4f038aa5e7
# ╠═391822fa-dc53-4f02-b7de-fcf627c6fd8a
# ╠═4dc4adec-a059-4332-81fd-e77a675eb40b
# ╟─caf0483a-eab8-419a-b04a-57fce2c261a8
# ╠═149ad128-8194-48ac-90ce-b7d09f2c1272
# ╠═08306ca7-8411-410a-a1d7-8e9cf7ed9c4d
# ╠═3ae0c23a-c447-483f-b580-95fec4b6b922
# ╠═86ce4828-82aa-43a4-809f-4172090166ee
# ╠═4e743208-1a83-49cc-bfbf-70e2d0fb4103
# ╠═649b44be-4243-4a43-b0ae-ccdb6f10b4df
# ╠═bfe5d5ae-f335-4ef2-ba77-16047a527211
# ╠═b48058d6-a7bd-4e35-9382-4b89172b612b
# ╠═ed3e4a1a-986a-48e3-b333-9d9cd5f03591
# ╠═738c9b8c-1b2c-4f70-92c5-fe8fb1e252cc
# ╠═4ef9003a-84fa-4b2f-baa6-d43fd059ed89
# ╠═243ee045-12b7-40e5-a1a6-3a0a598d7cdd
# ╟─03c99851-14fb-4a2e-8277-e29a6ec84014
# ╠═c63c7e7a-803e-4fd4-9d48-da39e431ae40
# ╠═c8e09cf4-90f4-470c-99bd-b7e282470b37
# ╟─2c8c52c6-0151-4055-ba7a-79b45a94a6b4
# ╠═f4499516-705a-4e13-94d5-f08ebd5d40df
# ╠═b75d0cd7-95ab-4230-a57b-9ac84d2ae0e7
# ╟─58ee119b-786d-4d60-9dbb-aca80ca8c4ef
# ╟─6b5e6ea1-a66f-4c4b-b220-ebc05f96ea5e
# ╟─3edd379f-ffe8-4b85-a5ff-55e9634fb00a
# ╠═5aa01ba0-30f7-4b38-94cf-e31e3c1dafb6
# ╠═61473377-ac70-462d-8367-fe4764d03c17
# ╠═eff4d640-d6ec-431c-83f8-ad4247f7b94d
# ╠═6632c7eb-d1a2-4865-8b8c-5187cb2bf31f
# ╟─9e210c47-46ba-4355-a302-586018adcad3
