# RegressionAndOtherStoriesCmdStanPluto

## Purpose

This project contains two sets of Pluto notebooks with Julia versions of selected examples explained in the books:

1. ["Regression and Other Stories" (`ROS`)](https://www.cambridge.org/highereducation/books/regression-and-other-stories/DD20DD6C9057118581076E54E40C372C#overview)
2. ["Data Analysis Using Regression and Multilevel/Hierarchical Models" (`ARM`)](http://www.stat.columbia.edu/~gelman/arm/)

These notebooks are intended to be used in conjunction with above books. Each notebook contains a chapter. It is not the intention to cover each example in all books, just to get the reader going.

The notebooks use Stan (the `cmdstan` executable) through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl). Support functions and datasets come from RegressionAndOtherStoriesCmdStanPlutoSupport.jl. Where notebooks need additional packages, they use the same ones as StatisticalRethinking, e.g. Loo.jl, PSIS.jl, CausalInference.jl and StanARM.jl, together with their package extensions.

## Status

* `notebooks/ROS`: chapters 1–13 and appendix A, plus the health expenditure example. Chapters 11 and 12 are stubs,
  and chapter 13 (logistic regression) has not yet been checked against the book.
* `notebooks/ARM`: chapters 1–8, 12 and 13. Chapter 1 is a placeholder; chapters 6–8 ("Template" in their name) are still to be written.
* `research` and `scripts`: copied unchanged from ROSStanPluto; some files use packages that are not in this project.

Notebook names start with the chapter number, with a leading zero so they sort in order. A chapter with more than one
notebook numbers them by section, e.g. `02.01-Data and Measurement.jl` and `02.02-Health expenditure.jl`.

## Usage

The notebooks need a CmdStan installation (≥ 2.40). Point CmdStan.jl to it with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`); see the CmdStan.jl README for details.

1. Place this project and RegressionAndOtherStoriesCmdStanPlutoSupport next to each other in `~/.julia/dev` (`Project.toml` finds the support package through `[sources]`) and install the dependencies:

```
$ cd ~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./ROS/`.

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager.

## Testing

`test/runtests.jl` runs every notebook, each in its own Julia process:

```
$ julia --project=. test/runtests.jl
```

`ROS_NOTEBOOKS` (run only notebooks whose path contains this text), `ROS_NTASKS` (notebooks run at once, default 4) and `ROS_TIMEOUT` (seconds per notebook, default 1200) control the run. The test checks that every cell runs; it does not check plots or interactive behaviour.
