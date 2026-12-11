### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9907d073-9cfb-4b88-8bfe-b29849cd69ed
using Pkg

# ╔═╡ 80adac34-3d48-4ea5-bb0e-a45f39c9fcd4
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))

# ╔═╡ 202cf1a6-a69f-4c54-9ecc-66e98f24f626
begin
	# Graphics related
	using CairoMakie

	# Common data files and functions
	using RegressionAndOtherStoriesCmdStanPlutoSupport
end

# ╔═╡ d4446f77-25ef-4ba6-a686-984266b04531
md"## See chapter 12 in Regression and Other Stories.

###### This notebook covers sections 12.6 and 12.7. Notebook 12.01 covers sections 12.1 to 12.5."

# ╔═╡ ad07cfdb-84cd-4077-b80d-d60da248ac50
md" ###### Widen the notebook."

# ╔═╡ c9769202-98a9-4482-9709-ed2a5461df2f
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

# ╔═╡ d9b38c4f-7984-43a6-9a1b-40c96051e58e
md" ###### All fits use one Stan model for linear regression. The intercept and σ get rstanarm's default priors; the coefficients get either independent normal priors (by default rstanarm's, 2.5 sd(y)/sd(xₖ)) or the regularized horseshoe prior. The model also takes a test set and returns the log likelihood of each test observation, which is used for LOO (test set = the data) and for K-fold cross validation."

# ╔═╡ a63a2cf5-59eb-43db-9b17-afb6ede2ab25
stan12_reg = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	vector[N] y;
	int<lower=0, upper=1> use_hs;     // 0: normal priors, 1: regularized horseshoe
	vector<lower=0>[K] beta_scale;    // scales of the normal priors
	real<lower=0> global_scale;       // horseshoe: global scale (multiplied by sigma)
	real<lower=0> slab_scale;         // horseshoe: slab scale
	real<lower=0> slab_df;            // horseshoe: slab degrees of freedom
	int<lower=1> N_test;
	matrix[N_test, K] X_test;
	vector[N_test] y_test;
}
transformed data {
	real my = mean(y);
	real sy = sd(y);
	vector[K] mx;
	for (k in 1:K) mx[k] = mean(col(X, k));
	int Kn = use_hs ? 0 : K;
	int Kh = use_hs ? K : 0;
}
parameters {
	real alpha;
	real<lower=0> sigma;
	vector[Kn] beta_n;
	vector[Kh] z;
	vector<lower=0>[Kh] lambda;
	array[use_hs] real<lower=0> tau;
	array[use_hs] real<lower=0> caux;
}
transformed parameters {
	vector[K] beta;
	if (use_hs) {
		real c = slab_scale * sqrt(caux[1]);
		vector[K] lambda_tilde = sqrt(c^2 * square(lambda) ./ (c^2 + tau[1]^2 * square(lambda)));
		beta = z .* lambda_tilde * tau[1];
	} else {
		beta = beta_n;
	}
}
model {
	// the intercept prior applies at the means of the predictors
	target += normal_lpdf(alpha + dot_product(mx, beta) | my, 2.5 * sy);
	sigma ~ exponential(1 / sy);
	if (use_hs) {
		z ~ std_normal();
		lambda ~ student_t(1, 0, 1);
		tau[1] ~ student_t(1, 0, global_scale * sigma);
		caux[1] ~ inv_gamma(0.5 * slab_df, 0.5 * slab_df);
	} else {
		beta_n ~ normal(0, beta_scale);
	}
	y ~ normal(alpha + X * beta, sigma);
}
generated quantities {
	vector[N_test] log_lik;
	for (n in 1:N_test)
		log_lik[n] = normal_lpdf(y_test[n] | alpha + X_test[n] * beta, sigma);
}";

# ╔═╡ aad5b065-d0ed-4033-a243-13f6e7654e68
m12_reg = StanModel("m12_reg", stan12_reg);

# ╔═╡ 04d297bc-5780-4a16-bd54-0f2251579a75
function fit_reg(df, y::Symbol, xs::Vector{Symbol}; train=trues(nrow(df)), test=train,
		prior=:default, beta_scale=nothing, global_scale=1.0, slab_scale=1.0, slab_df=4.0, seed=nothing)
	X = Matrix{Float64}(df[:, xs])
	yv = Float64.(df[:, y])
	Xtr, ytr = X[train, :], yv[train]
	scale = prior == :default ? 2.5 * std(ytr) ./ vec(std(Xtr; dims=1)) :
		prior == :normal ? fill(Float64(beta_scale), length(xs)) : ones(length(xs))
	data = (N=size(Xtr, 1), K=length(xs), X=Xtr, y=ytr, use_hs=Int(prior == :hs), beta_scale=scale,
		global_scale, slab_scale, slab_df, N_test=count(test), X_test=X[test, :], y_test=yv[test])
	post = posterior_df(stan(m12_reg, Sample(delta=0.95); data, seed))
	rename!(post, ["alpha" => "Intercept"; ["beta.$k" => string(xs[k]) for k in eachindex(xs)]])
	pars = ["Intercept"; string.(xs); "sigma"]
	(post = post[:, pars], ms = model_summary(post, pars), mu = post.Intercept .+ Matrix(post[:, string.(xs)]) * Xtr',
		log_lik = Matrix(post[:, r"^log_lik"]))
end

# ╔═╡ 8f5edabf-fd9f-4c00-8313-f85cc7ab0d7b
md" ###### Summaries used throughout: Bayesian R² (section 11.6), PSIS-LOO with its LOO R² (section 11.8, the LOO predictions use the importance weights 1/p(yᵢ|θ)), the comparison of two sets of pointwise log scores, and K-fold cross validation."

# ╔═╡ ba9c1a79-c549-4829-99df-bc3f7062e588
bayes_R2(mu, sigma) = [var(r) / (var(r) + s^2) for (r, s) in zip(eachrow(mu), sigma)]

# ╔═╡ 0ad6d355-19d5-4bc2-82b0-989d205166d1
function loo_summary(fit, y)
	ll = fit.log_lik
	elpd, loos, ks = psisloo(ll)
	lpd = sum(lppd(ll))
	n = length(loos)
	w = exp.(-ll .- maximum(-ll; dims=1))
	loo_mu = vec(sum(w .* fit.mu; dims=1) ./ sum(w; dims=1))
	(elpd_loo = elpd, se = sqrt(n * var(loos)), p_loo = lpd - elpd,
		R2 = median(bayes_R2(fit.mu, fit.post.sigma)), LOO_R2 = 1 - var(y .- loo_mu) / var(y),
		pareto_k = pk_qualify(ks), loos = loos)
end

# ╔═╡ 58e65e87-c0f6-425c-865f-30e9edbfe0d1
loo_table(l) = (; (k => (v isa Real ? round(v; digits=3) : v) for (k, v) in pairs(l) if k != :loos)...)

# ╔═╡ 068b64af-4c1c-4b3b-8bb3-546f4d0f68db
compare_loos(a, b) = (elpd_diff = sum(b .- a), se = sqrt(length(a) * var(b .- a)))

# ╔═╡ bc837b9d-3fd9-4d3f-a3ce-48098a2dcd90
function kfold(df, y, xs; K=10, seed=1, kwargs...)
	n = nrow(df)
	folds = shuffle(MersenneTwister(seed), repeat(1:K, cld(n, K))[1:n])
	lpd = zeros(n)
	for k in 1:K
		test = folds .== k
		ll = fit_reg(df, y, xs; train=.!test, test, seed=k, kwargs...).log_lik
		m = maximum(ll; dims=1)
		lpd[test] = vec(m .+ log.(mean(exp.(ll .- m); dims=1)))
	end
	(elpd_kfold = sum(lpd), se = sqrt(n * var(lpd)), lpd = lpd)
end

# ╔═╡ 8c077e0f-aa15-4f96-877f-d6c92f57c1ea
function ppc_dens!(ax, y, fit; n=100)
	p = fit.post
	for s in rand(1:nrow(p), n)
		k = kde(fit.mu[s, :] .+ p.sigma[s] .* randn(length(y)))
		lines!(ax, k.x, k.density; color=(:grey, 0.3), linewidth=0.5)
	end
	k = kde(Float64.(y))
	lines!(ax, k.x, k.density; color=:black, linewidth=2)
end

# ╔═╡ 4d1653f8-52dc-4200-85d0-56a2d54c2043
md" ### 12.6 Building and comparing regression models for prediction.

###### Predicting the leaf weight of 46 mesquite bushes, measured in two groups (MCD and ALS). `group_MCD` is 1 for the MCD group, as `groupMCD` in R."

# ╔═╡ a29a15fb-311e-4807-8ac9-ed4f240c0f5e
mesquite = let
	df = CSV.read(ros_datadir("Mesquite", "mesquite.csv"), DataFrame)
	df.group_MCD = Float64.(df.group .== "MCD")
	df.canopy_volume = df.diam1 .* df.diam2 .* df.canopy_height
	df.canopy_area = df.diam1 .* df.diam2
	df.canopy_shape = df.diam1 ./ df.diam2
	for v in [:weight, :diam1, :diam2, :canopy_height, :total_height, :density, :canopy_volume, :canopy_area, :canopy_shape]
		df[!, "log_$v"] = log.(df[!, v])
	end
	df
end;

# ╔═╡ dbfc5311-7fb2-409e-bbbb-38a761251723
mesq_x1 = [:diam1, :diam2, :canopy_height, :total_height, :density, :group_MCD];

# ╔═╡ fa40130a-81a6-4afa-908e-62609bdc944f
mesq_fit_1 = fit_reg(mesquite, :weight, mesq_x1);

# ╔═╡ fe98f70c-03a1-40f1-ac8e-2a3cebe31148
mesq_fit_1.ms

# ╔═╡ cc06bb0c-833d-4f4f-9a17-4a5cfc965659
md" ###### LOO flags unstable points (large Pareto k), and p_loo is larger than the number of parameters:"

# ╔═╡ d6a31d11-55f1-4ccd-91ac-c6be0dc9a3a7
mesq_loo_1 = loo_summary(mesq_fit_1, mesquite.weight);

# ╔═╡ 9b87f182-a53a-4065-bbb3-996e5413052a
loo_table(mesq_loo_1)

# ╔═╡ 6168dc10-dbad-4fd8-8c2d-31efc0cbbe53
md" ###### So use 10-fold cross validation, which is more pessimistic:"

# ╔═╡ ef68f13c-d745-4171-a83a-387a1705063f
mesq_kfold_1 = kfold(mesquite, :weight, mesq_x1);

# ╔═╡ 26e3c739-9b38-42a7-8fca-ae27ada450cd
(elpd_kfold = mesq_kfold_1.elpd_kfold, se = mesq_kfold_1.se)

# ╔═╡ bfe6469d-b382-45f8-897a-d63867b1b878
md" ###### The range of each variable:"

# ╔═╡ 93727a04-12aa-4b4d-ad4c-eead9d95fa84
let
	vars = [mesq_x1; :weight]
	DataFrame(variable = string.(vars),
		min = [minimum(mesquite[!, v]) for v in vars], q25 = [quantile(mesquite[!, v], 0.25) for v in vars],
		median = [median(mesquite[!, v]) for v in vars], q75 = [quantile(mesquite[!, v], 0.75) for v in vars],
		max = [maximum(mesquite[!, v]) for v in vars], IQR = [iqr(mesquite[!, v]) for v in vars])
end

# ╔═╡ 1b930a0c-11a5-41f4-99d0-83a22c888ff0
md" ###### All predictors on the log scale (group stays an indicator):"

# ╔═╡ aedcad8b-8e76-41e4-9cc4-02e1edadb0b5
mesq_x2 = [:log_diam1, :log_diam2, :log_canopy_height, :log_total_height, :log_density, :group_MCD];

# ╔═╡ cdbb6731-596d-4faf-8e8d-09c037e989bc
mesq_fit_2 = fit_reg(mesquite, :log_weight, mesq_x2);

# ╔═╡ 2fa3cd4b-d2cd-47eb-a8a6-1fbf52c76f9f
mesq_fit_2.ms

# ╔═╡ c3c6ee53-e508-4894-a3d4-0576e5dec583
mesq_loo_2 = loo_summary(mesq_fit_2, mesquite.log_weight);

# ╔═╡ d79d2415-51a1-4e8d-b194-3ca22973768d
loo_table(mesq_loo_2)

# ╔═╡ 6c8bfa12-ad5a-4820-af8c-3516bc7e27f0
md" ###### The two elpd values are on different scales. Adding the log of the Jacobian of the log transformation, −log(weight), to each LOO log score of the log model makes it comparable with the K-fold scores of the model for weight; a positive difference favours the log model."

# ╔═╡ adb71999-abfd-4ffe-97f9-0eb5d0bcd12d
let
	loos_2j = mesq_loo_2.loos .- mesquite.log_weight
	(elpd_loo_2_with_jacobian = sum(loos_2j), compare = compare_loos(mesq_kfold_1.lpd, loos_2j))
end

# ╔═╡ fabad0df-8f00-4294-836c-1c5c221105e4
md" ###### Figure 12.8: posterior predictive checks of the two models."

# ╔═╡ df0b65e5-dabd-4660-af97-a7a4ced0da22
let
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; title="Model for weight", xlabel="weight")
	ppc_dens!(ax1, mesquite.weight, mesq_fit_1)
	ax2 = Axis(f[1, 2]; title="Model for log(weight)", xlabel="log(weight)")
	ppc_dens!(ax2, mesquite.log_weight, mesq_fit_2)
	f
end

# ╔═╡ c33658bb-adbf-45eb-95dc-ed508f8a37f0
md" ###### Figure 12.9: the marginal posteriors of the coefficients, and the joint posterior of the two strongly correlated height coefficients."

# ╔═╡ 254a3042-4e0b-4d3c-b5a1-fc885888d89b
let
	p = mesq_fit_2.post
	f = Figure(; size=default_figure_resolution)
	ax1 = Axis(f[1, 1]; yticks=(1:6, string.(mesq_x2)), yreversed=true)
	for (i, v) in enumerate(string.(mesq_x2))
		k = kde(p[:, v])
		lines!(ax1, k.x, i .- 0.8 .* k.density ./ maximum(k.density); color=:black)
	end
	vlines!(ax1, [0]; color=:grey, linestyle=:dash)
	ax2 = Axis(f[1, 2]; xlabel="coef of log(canopy_height)", ylabel="coef of log(total_height)")
	scatter!(ax2, p.log_canopy_height, p.log_total_height; markersize=2, color=(:black, 0.3))
	f
end

# ╔═╡ 958ea177-477a-4570-946c-0d5dda732315
md" ###### A simpler model: the log of the canopy volume (diam1 × diam2 × canopy_height) only."

# ╔═╡ d41903f0-0059-4062-adc7-9afea3e58d1d
mesq_fit_3 = fit_reg(mesquite, :log_weight, [:log_canopy_volume]);

# ╔═╡ a1737592-a509-405a-97a3-470e7cc9c0cf
mesq_fit_3.ms

# ╔═╡ 444b979f-e42c-4d53-8817-372d24ee5f52
mesq_loo_3 = loo_summary(mesq_fit_3, mesquite.log_weight);

# ╔═╡ b1a4a288-e0f8-4098-a314-4af9ae22d1ab
(loo_2_vs_3 = compare_loos(mesq_loo_2.loos, mesq_loo_3.loos), LOO_R2_2 = mesq_loo_2.LOO_R2, LOO_R2_3 = mesq_loo_3.LOO_R2)

# ╔═╡ d381aaba-73f6-44ac-8619-37c07a15fd3c
md" ###### Canopy volume, area and shape: a reparameterization of the three canopy dimensions, so the fit is the same as model 2."

# ╔═╡ f7b08496-35a0-4289-944e-4a7241f40db7
mesq_x4 = [:log_canopy_volume, :log_canopy_area, :log_canopy_shape, :log_total_height, :log_density, :group_MCD];

# ╔═╡ eef91321-7fc7-414e-8ee9-3225af1b568a
mesq_fit_4 = fit_reg(mesquite, :log_weight, mesq_x4);

# ╔═╡ 5defff6f-b0b2-4208-bf47-404e9c551194
mesq_fit_4.ms

# ╔═╡ f491d046-da87-4b13-9b30-67ce7014290b
mesq_loo_4 = loo_summary(mesq_fit_4, mesquite.log_weight);

# ╔═╡ 05bd0b20-3412-4057-a1c9-ead5d3e04304
compare_loos(mesq_loo_2.loos, mesq_loo_4.loos)

# ╔═╡ 5210ed90-f858-45c7-9f66-53fd4a0b991e
md" ###### Keeping canopy volume, shape and group:"

# ╔═╡ 950d1966-eb13-4f0f-af55-3fecb118252d
mesq_fit_5 = fit_reg(mesquite, :log_weight, [:log_canopy_volume, :log_canopy_shape, :group_MCD]);

# ╔═╡ 9f661b49-4cab-4c1c-a98f-cb5c1e9e1e75
mesq_fit_5.ms

# ╔═╡ b4495cc2-f3f9-45a6-a3b3-e9666be42867
mesq_loo_5 = loo_summary(mesq_fit_5, mesquite.log_weight);

# ╔═╡ 234a3584-b489-4f2c-a682-b99ee32d4618
compare_loos(mesq_loo_4.loos, mesq_loo_5.loos)

# ╔═╡ 3332b7f3-efb4-4ae1-a28d-e21c7ba2779d
md" ### 12.7 Models for regression coefficients.

###### The final mathematics grade (G3mat) of 343 Portuguese high school students with a positive grade, predicted from 26 predictors."

# ╔═╡ 82263fec-ae73-49c9-abaf-104a6f09b36c
student_predictors = [:school, :sex, :age, :address, :famsize, :Pstatus, :Medu, :Fedu, :traveltime, :studytime,
	:failures, :schoolsup, :famsup, :paid, :activities, :nursery, :higher, :internet, :romantic, :famrel,
	:freetime, :goout, :Dalc, :Walc, :health, :absences];

# ╔═╡ ea0e1127-8bf9-49dc-bbdb-46430c067494
student = let
	df = CSV.read(ros_datadir("Student", "student-merged.csv"), DataFrame)
	df = df[df.G3mat .> 0, [:G3mat; student_predictors]]
	df = transform(df, student_predictors .=> (v -> Float64.(v)); renamecols=false)
end;

# ╔═╡ 549bd2d9-d554-4cac-8ec5-791d2e8f4ff3
student_std = transform(student, student_predictors .=> (v -> (v .- mean(v)) ./ std(v)); renamecols=false);

# ╔═╡ 9cfb606a-8bcd-4abd-9d52-610f004488ac
md" ###### Figure 12.10: posterior medians with 50% (thick) and 90% (thin) intervals, (a) without and (b) with standardized predictors, both with the default weak priors."

# ╔═╡ 0fe840aa-12bf-467d-92ae-b19fefd77c5a
function coef_plot!(ax, post, xs)
	for (i, v) in enumerate(string.(xs))
		q = quantile(post[:, v], [0.05, 0.25, 0.5, 0.75, 0.95])
		lines!(ax, [q[1], q[5]], [i, i]; color=:black, linewidth=1)
		lines!(ax, [q[2], q[4]], [i, i]; color=:black, linewidth=3)
		scatter!(ax, [q[3]], [i]; color=:black, markersize=6)
	end
	vlines!(ax, [0]; color=:grey, linestyle=:dash)
end

# ╔═╡ de21037f-f484-4778-9808-43eb56d96bcc
st_fit0 = fit_reg(student, :G3mat, student_predictors);

# ╔═╡ 5cf4eb95-a254-4fbe-900e-a276dce84c6d
st_fit1 = fit_reg(student_std, :G3mat, student_predictors);

# ╔═╡ aed9829b-0df6-4b34-ad6c-7aa8a8755bdb
let
	f = Figure(; size=(1000, 600))
	for (i, (fit, title)) in enumerate([(st_fit0, "Predictors as they are"), (st_fit1, "Standardized predictors")])
		ax = Axis(f[1, i]; title, yticks=(1:26, string.(student_predictors)), yreversed=true)
		coef_plot!(ax, fit.post, student_predictors)
	end
	f
end

# ╔═╡ 735edccd-e927-4d11-b442-223975166414
st_loo1 = loo_summary(st_fit1, student_std.G3mat);

# ╔═╡ 971f363e-f623-4d2c-8610-23e708fdc0f1
md" ###### LOO R² is much lower than Bayesian R², and p_loo is close to the 26 coefficients: the model overfits."

# ╔═╡ f884ca1a-6ccf-4510-a4ad-6e8ff8bf597a
loo_table(st_loo1)

# ╔═╡ 2108dd53-0077-41b9-b5af-abaf432c3a96
md" ###### The implied prior distribution of Bayesian R² (figure 12.11), simulated from the priors of three models with standardized predictors: (a) the default prior, normal(0, 2.5 sd(y)); (b) normal(0, √(0.3/26) sd(y)) with σ of prior mean √0.7 sd(y); (c) the regularized horseshoe, expecting about p₀ = 6 relevant predictors."

# ╔═╡ f63b0a83-b84d-4e5d-84ee-78e9f320ea32
st_hs = let
	n, p, p0 = nrow(student_std), length(student_predictors), 6
	(global_scale = (p0 / (p - p0)) / sqrt(n), slab_scale = sqrt(0.3 / p0) * std(student_std.G3mat))
end

# ╔═╡ f54f4042-7c93-4c4e-821e-143d88fa0123
prior_R2 = let
	rng = MersenneTwister(127)
	X = Matrix(student_std[:, student_predictors])
	sy = std(student_std.G3mat)
	K, S = size(X, 2), 4000
	r2(β, σ) = (v = var(X * β); v / (v + σ^2))
	default = [r2(2.5sy .* randn(rng, K), rand(rng, Exponential(sy))) for _ in 1:S]
	scaled = [r2(sqrt(0.3 / K) * sy .* randn(rng, K), rand(rng, Exponential(sqrt(0.7) * sy))) for _ in 1:S]
	hs = map(1:S) do _
		σ = rand(rng, Exponential(sy))
		τ = abs(rand(rng, Cauchy(0, st_hs.global_scale * σ)))
		λ = abs.(rand(rng, Cauchy(0, 1), K))
		c = st_hs.slab_scale * sqrt(rand(rng, InverseGamma(2, 2)))
		λt = sqrt.(c^2 .* λ .^ 2 ./ (c^2 .+ τ^2 .* λ .^ 2))
		r2(randn(rng, K) .* λt .* τ, σ)
	end
	(default = default, scaled = scaled, hs = hs)
end;

# ╔═╡ 6d23469c-a7db-4434-91e5-d0b3628846f4
md" ###### The model with the prior scaled by the number of predictors, and the model with the regularized horseshoe prior:"

# ╔═╡ 4efbe059-2082-4685-bdfb-d230d9ea36f1
st_fit2 = fit_reg(student_std, :G3mat, student_predictors; prior=:normal, beta_scale=std(student_std.G3mat) * sqrt(0.3 / 26));

# ╔═╡ 2070cb0e-a239-447b-88ce-d28716714636
st_fit3 = fit_reg(student_std, :G3mat, student_predictors; prior=:hs, st_hs...);

# ╔═╡ a74cecbe-d588-4359-905e-72033885c158
let
	f = Figure(; size=(1200, 550))
	fits = [(prior_R2.default, st_fit1, "Default prior"), (prior_R2.scaled, st_fit2, "Scaled normal prior"),
		(prior_R2.hs, st_fit3, "Regularized horseshoe prior")]
	for (i, (pr, fit, title)) in enumerate(fits)
		ax1 = Axis(f[1, i]; title="Prior: " * title)
		hist!(ax1, pr; bins=0:0.025:1, color=:lightgrey, strokewidth=1, strokecolor=:grey)
		ax2 = Axis(f[2, i]; title="Posterior", xlabel="Bayesian R²")
		hist!(ax2, bayes_R2(fit.mu, fit.post.sigma); bins=0:0.0125:1, color=:lightgrey, strokewidth=1, strokecolor=:grey)
		xlims!(ax2, 0, 1)
	end
	f
end

# ╔═╡ 2a372e15-6c02-47d7-a579-417e3c6fbae5
md" ###### Figure 12.12: the coefficients with (a) the scaled normal prior and (b) the regularized horseshoe prior."

# ╔═╡ 3425d640-3ba5-4e8f-a0c5-eab7fb2b42c0
let
	f = Figure(; size=(1000, 600))
	for (i, (fit, title)) in enumerate([(st_fit2, "Scaled normal prior"), (st_fit3, "Regularized horseshoe prior")])
		ax = Axis(f[1, i]; title, yticks=(1:26, string.(student_predictors)), yreversed=true)
		coef_plot!(ax, fit.post, student_predictors)
	end
	f
end

# ╔═╡ 1f457288-8eb5-4b9a-b8ee-f7604a398833
md" ###### A model with only the four predictors that stand out with the horseshoe prior: failures, school support, going out and absences."

# ╔═╡ 7b6366f8-368f-4315-94db-990a460ab37a
st_fit4 = fit_reg(student_std, :G3mat, [:failures, :schoolsup, :goout, :absences]);

# ╔═╡ 8841d6a3-d390-4e52-9123-2fb16b8a0dff
st_fit4.ms

# ╔═╡ e416b4c6-2ace-4d57-b822-3713c289ab33
st_loos = [(; model = m, loo_table(l)...) for (m, l) in [
	("default prior", st_loo1),
	("scaled normal prior", loo_summary(st_fit2, student_std.G3mat)),
	("regularized horseshoe", loo_summary(st_fit3, student_std.G3mat)),
	("four predictors", loo_summary(st_fit4, student_std.G3mat))]];

# ╔═╡ b58d3cfd-7121-42ca-9d48-4d6dc5c77db7
DataFrames.select(DataFrame(st_loos), Not(:pareto_k))

# ╔═╡ 877729f4-5577-4a05-9b29-557591ec4a9a
md" ###### Other priors, such as the lasso-like Laplace prior, also shrink coefficients towards zero. When only a few predictors are expected to matter, the book recommends the horseshoe family."

# ╔═╡ Cell order:
# ╠═9907d073-9cfb-4b88-8bfe-b29849cd69ed
# ╠═80adac34-3d48-4ea5-bb0e-a45f39c9fcd4
# ╠═202cf1a6-a69f-4c54-9ecc-66e98f24f626
# ╟─d4446f77-25ef-4ba6-a686-984266b04531
# ╟─ad07cfdb-84cd-4077-b80d-d60da248ac50
# ╟─c9769202-98a9-4482-9709-ed2a5461df2f
# ╟─d9b38c4f-7984-43a6-9a1b-40c96051e58e
# ╠═a63a2cf5-59eb-43db-9b17-afb6ede2ab25
# ╠═aad5b065-d0ed-4033-a243-13f6e7654e68
# ╠═04d297bc-5780-4a16-bd54-0f2251579a75
# ╟─8f5edabf-fd9f-4c00-8313-f85cc7ab0d7b
# ╠═ba9c1a79-c549-4829-99df-bc3f7062e588
# ╠═0ad6d355-19d5-4bc2-82b0-989d205166d1
# ╠═58e65e87-c0f6-425c-865f-30e9edbfe0d1
# ╠═068b64af-4c1c-4b3b-8bb3-546f4d0f68db
# ╠═bc837b9d-3fd9-4d3f-a3ce-48098a2dcd90
# ╠═8c077e0f-aa15-4f96-877f-d6c92f57c1ea
# ╟─4d1653f8-52dc-4200-85d0-56a2d54c2043
# ╠═a29a15fb-311e-4807-8ac9-ed4f240c0f5e
# ╠═dbfc5311-7fb2-409e-bbbb-38a761251723
# ╠═fa40130a-81a6-4afa-908e-62609bdc944f
# ╠═fe98f70c-03a1-40f1-ac8e-2a3cebe31148
# ╟─cc06bb0c-833d-4f4f-9a17-4a5cfc965659
# ╠═d6a31d11-55f1-4ccd-91ac-c6be0dc9a3a7
# ╠═9b87f182-a53a-4065-bbb3-996e5413052a
# ╟─6168dc10-dbad-4fd8-8c2d-31efc0cbbe53
# ╠═ef68f13c-d745-4171-a83a-387a1705063f
# ╠═26e3c739-9b38-42a7-8fca-ae27ada450cd
# ╟─bfe6469d-b382-45f8-897a-d63867b1b878
# ╠═93727a04-12aa-4b4d-ad4c-eead9d95fa84
# ╟─1b930a0c-11a5-41f4-99d0-83a22c888ff0
# ╠═aedcad8b-8e76-41e4-9cc4-02e1edadb0b5
# ╠═cdbb6731-596d-4faf-8e8d-09c037e989bc
# ╠═2fa3cd4b-d2cd-47eb-a8a6-1fbf52c76f9f
# ╠═c3c6ee53-e508-4894-a3d4-0576e5dec583
# ╠═d79d2415-51a1-4e8d-b194-3ca22973768d
# ╟─6c8bfa12-ad5a-4820-af8c-3516bc7e27f0
# ╠═adb71999-abfd-4ffe-97f9-0eb5d0bcd12d
# ╟─fabad0df-8f00-4294-836c-1c5c221105e4
# ╠═df0b65e5-dabd-4660-af97-a7a4ced0da22
# ╟─c33658bb-adbf-45eb-95dc-ed508f8a37f0
# ╠═254a3042-4e0b-4d3c-b5a1-fc885888d89b
# ╟─958ea177-477a-4570-946c-0d5dda732315
# ╠═d41903f0-0059-4062-adc7-9afea3e58d1d
# ╠═a1737592-a509-405a-97a3-470e7cc9c0cf
# ╠═444b979f-e42c-4d53-8817-372d24ee5f52
# ╠═b1a4a288-e0f8-4098-a314-4af9ae22d1ab
# ╟─d381aaba-73f6-44ac-8619-37c07a15fd3c
# ╠═f7b08496-35a0-4289-944e-4a7241f40db7
# ╠═eef91321-7fc7-414e-8ee9-3225af1b568a
# ╠═5defff6f-b0b2-4208-bf47-404e9c551194
# ╠═f491d046-da87-4b13-9b30-67ce7014290b
# ╠═05bd0b20-3412-4057-a1c9-ead5d3e04304
# ╟─5210ed90-f858-45c7-9f66-53fd4a0b991e
# ╠═950d1966-eb13-4f0f-af55-3fecb118252d
# ╠═9f661b49-4cab-4c1c-a98f-cb5c1e9e1e75
# ╠═b4495cc2-f3f9-45a6-a3b3-e9666be42867
# ╠═234a3584-b489-4f2c-a682-b99ee32d4618
# ╟─3332b7f3-efb4-4ae1-a28d-e21c7ba2779d
# ╠═82263fec-ae73-49c9-abaf-104a6f09b36c
# ╠═ea0e1127-8bf9-49dc-bbdb-46430c067494
# ╠═549bd2d9-d554-4cac-8ec5-791d2e8f4ff3
# ╟─9cfb606a-8bcd-4abd-9d52-610f004488ac
# ╠═0fe840aa-12bf-467d-92ae-b19fefd77c5a
# ╠═de21037f-f484-4778-9808-43eb56d96bcc
# ╠═5cf4eb95-a254-4fbe-900e-a276dce84c6d
# ╠═aed9829b-0df6-4b34-ad6c-7aa8a8755bdb
# ╠═735edccd-e927-4d11-b442-223975166414
# ╟─971f363e-f623-4d2c-8610-23e708fdc0f1
# ╠═f884ca1a-6ccf-4510-a4ad-6e8ff8bf597a
# ╟─2108dd53-0077-41b9-b5af-abaf432c3a96
# ╠═f63b0a83-b84d-4e5d-84ee-78e9f320ea32
# ╠═f54f4042-7c93-4c4e-821e-143d88fa0123
# ╟─6d23469c-a7db-4434-91e5-d0b3628846f4
# ╠═4efbe059-2082-4685-bdfb-d230d9ea36f1
# ╠═2070cb0e-a239-447b-88ce-d28716714636
# ╠═a74cecbe-d588-4359-905e-72033885c158
# ╟─2a372e15-6c02-47d7-a579-417e3c6fbae5
# ╠═3425d640-3ba5-4e8f-a0c5-eab7fb2b42c0
# ╟─1f457288-8eb5-4b9a-b8ee-f7604a398833
# ╠═7b6366f8-368f-4315-94db-990a460ab37a
# ╠═8841d6a3-d390-4e52-9123-2fb16b8a0dff
# ╠═e416b4c6-2ace-4d57-b822-3713c289ab33
# ╠═b58d3cfd-7121-42ca-9d48-4d6dc5c77db7
# ╟─877729f4-5577-4a05-9b29-557591ec4a9a
