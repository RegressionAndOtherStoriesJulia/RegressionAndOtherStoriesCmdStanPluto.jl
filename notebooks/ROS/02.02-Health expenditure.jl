### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7818eaf3-5201-4306-b140-9e980535d609
using Pkg

# ╔═╡ 9a8e5250-cf21-4791-89e2-a8d70e6d5e21
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 453fad25-9721-4a38-850d-3cc4548a0d86
begin
	using CairoMakie
	using AlgebraOfGraphics

	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ 816ea79a-1d47-46ba-9c85-f1d9860e6c55
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 2000px;
    	padding-left: max(160px, 5%);
    	padding-right: max(160px, 10%);
	}
</style>
"""

# ╔═╡ 6e7bc15b-2bf4-4151-a346-748e77cf7fca
md"""
## Health expenditure

Discovery through graphs of data and models: health care spending and life expectancy in 30 countries.
See chapter 2 in Regression and Other Stories, and `HealthExpenditure/healthexpenditure.R` in
[ROS-Examples](https://github.com/avehtari/ROS-Examples).
"""

# ╔═╡ 2061e74c-0759-46f9-9f67-08eeebd704ef
md" #### Load data."

# ╔═╡ 1cd7c8d4-4f68-4369-9706-82c26993f35c
health = CSV.read(ros_datadir("HealthExpenditure", "healthdata.csv"), DataFrame)

# ╔═╡ cfc1b157-133e-4276-94cd-3a1b49c1366e
first(health, 6)

# ╔═╡ ff4a9d72-caa1-4dd2-b566-00510d065440
md" USA and Mexico are shown in red."

# ╔═╡ 08e9acfe-bb8a-4586-a6c0-afa8b8ec613d
color = [c in ("USA", "Mexico") ? :red : :black for c in health.country];

# ╔═╡ ad98f682-e688-42c9-9a5f-02dfbb561df2
md" #### Scatterplot, all countries."

# ╔═╡ 9ab52545-a6db-4224-a7ac-95cfc9d97171
let
	f = Figure(; size=(700, 600))
	ax = Axis(f[1, 1]; xlabel="Health care spending (PPP US\$)",
		ylabel="Life expectancy (years)")
	xlims!(ax, 0, 1.05 * maximum(health.spending))
	text!(ax, health.spending, health.lifespan; text=health.country,
		color, align=(:center, :center), fontsize=12)
	f
end

# ╔═╡ 7f329a5a-4a60-4c31-8ec2-f8195cf82cb2
md" #### Scatterplot, excluding some countries for improved clarity."

# ╔═╡ 672bd9fd-0f88-4b69-8110-58276246e6b7
removec = health.country .∈ Ref(["Netherlands", "Belgium", "Germany",
	"Ireland", "Iceland", "Greece", "Italy", "Sweden", "UK"]);

# ╔═╡ e267bae0-64cd-4541-81a1-bcbea73bf3a0
let
	h = health[.!removec, :]
	f = Figure(; size=(700, 600))
	ax = Axis(f[1, 1]; xlabel="Health care spending (PPP US\$)",
		ylabel="Life expectancy (years)", xticks=0:2000:8000, yticks=74:2:82,
		xgridcolor=:gray, ygridcolor=:gray, xgridwidth=0.5, ygridwidth=0.5,
		topspinevisible=false, rightspinevisible=false,
		xlabelsize=18, ylabelsize=18, xticklabelsize=16, yticklabelsize=16)
	xlims!(ax, 0, 1.05 * maximum(health.spending))
	text!(ax, h.spending, h.lifespan; text=h.country,
		color=color[.!removec], align=(:center, :center), fontsize=16)
	f
end

# ╔═╡ 5525bafc-28d5-46e0-b4ed-88ea3d06ab7f
md"""
Figure 2.4 in the book: in black and with smaller labels. The book shows the UK and leaves out Finland,
while the R script (and the plot above) does the opposite.
"""

# ╔═╡ b7a47180-7983-45cf-bc4c-948e49898b61
let
	removec_book = health.country .∈ Ref(["Netherlands", "Belgium", "Germany",
		"Ireland", "Iceland", "Greece", "Italy", "Sweden", "Finland"])
	h = health[.!removec_book, :]
	f = Figure(; size=(550, 400))
	ax = Axis(f[1, 1]; xlabel="Health care spending (PPP US\$)",
		ylabel="Life expectancy (years)", xticks=0:2000:6000,
		xgridvisible=false, ygridvisible=false,
		topspinevisible=false, rightspinevisible=false)
	xlims!(ax, 0, 1.05 * maximum(health.spending))
	text!(ax, h.spending, h.lifespan; text=h.country,
		align=(:center, :center), fontsize=10)
	f
end

# ╔═╡ a854930b-45c4-4325-aa40-7e89c1f41e41
md"""
#### AlgebraOfGraphics versions.

The R script ends with `ggplot2` versions of the first two plots. AlgebraOfGraphics is the closest Julia equivalent.

All countries:
"""

# ╔═╡ f7ce7d0c-1c6a-4fb9-b08b-1a8d66368f5c
let
	df = transform(health, :country => ByRow(c -> c in ("USA", "Mexico") ? "USA or Mexico" : "other") => :group)
	plt = data(df) *
		mapping(:spending => "Health care spending (PPP US\$)", :lifespan => "Life expectancy (years)";
			text=:country => verbatim, color=:group => "") *
		visual(Makie.Text; align=(:center, :center), fontsize=12)
	draw(plt, scales(Color=(; palette=["other" => :black, "USA or Mexico" => :red]));
		figure=(; size=(700, 600)), axis=(; limits=((0, 1.05 * maximum(health.spending)), nothing)),
		legend=(; show=false))
end

# ╔═╡ 5793b282-af62-4c5a-a096-16afc51aa152
md" Selected countries:"

# ╔═╡ dea9e65e-147a-4df5-bd3b-fdc6967c5f6d
let
	df = transform(health[.!removec, :], :country => ByRow(c -> c in ("USA", "Mexico") ? "USA or Mexico" : "other") => :group)
	plt = data(df) *
		mapping(:spending => "Health care spending (PPP US\$)", :lifespan => "Life expectancy (years)";
			text=:country => verbatim, color=:group => "") *
		visual(Makie.Text; align=(:center, :center), fontsize=12)
	draw(plt, scales(Color=(; palette=["other" => :black, "USA or Mexico" => :red]));
		figure=(; size=(700, 600)), axis=(; limits=((0, 1.05 * maximum(health.spending)), nothing)),
		legend=(; show=false))
end

# ╔═╡ Cell order:
# ╠═7818eaf3-5201-4306-b140-9e980535d609
# ╠═9a8e5250-cf21-4791-89e2-a8d70e6d5e21
# ╠═453fad25-9721-4a38-850d-3cc4548a0d86
# ╟─816ea79a-1d47-46ba-9c85-f1d9860e6c55
# ╟─6e7bc15b-2bf4-4151-a346-748e77cf7fca
# ╟─2061e74c-0759-46f9-9f67-08eeebd704ef
# ╠═1cd7c8d4-4f68-4369-9706-82c26993f35c
# ╠═cfc1b157-133e-4276-94cd-3a1b49c1366e
# ╟─ff4a9d72-caa1-4dd2-b566-00510d065440
# ╠═08e9acfe-bb8a-4586-a6c0-afa8b8ec613d
# ╟─ad98f682-e688-42c9-9a5f-02dfbb561df2
# ╠═9ab52545-a6db-4224-a7ac-95cfc9d97171
# ╟─7f329a5a-4a60-4c31-8ec2-f8195cf82cb2
# ╠═672bd9fd-0f88-4b69-8110-58276246e6b7
# ╠═e267bae0-64cd-4541-81a1-bcbea73bf3a0
# ╟─5525bafc-28d5-46e0-b4ed-88ea3d06ab7f
# ╠═b7a47180-7983-45cf-bc4c-948e49898b61
# ╟─a854930b-45c4-4325-aa40-7e89c1f41e41
# ╠═f7ce7d0c-1c6a-4fb9-b08b-1a8d66368f5c
# ╟─5793b282-af62-4c5a-a096-16afc51aa152
# ╠═dea9e65e-147a-4df5-bd3b-fdc6967c5f6d
