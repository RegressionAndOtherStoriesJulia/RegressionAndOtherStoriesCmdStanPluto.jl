# RegressionAndOtherStoriesCmdStanPluto.jl

[![Notebooks](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesCmdStanPluto.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesCmdStanPluto.jl/actions/workflows/CI.yml)

## Purpose

This project contains two sets of Pluto notebooks with Julia versions of selected examples explained in the books:

1. ["Regression and Other Stories" (`ROS`)](https://www.cambridge.org/highereducation/books/regression-and-other-stories/DD20DD6C9057118581076E54E40C372C#overview)
2. ["Data Analysis Using Regression and Multilevel/Hierarchical Models" (`ARM`)](http://www.stat.columbia.edu/~gelman/arm/)

These notebooks are intended to be used in conjunction with above books. Each notebook covers a chapter, or part of one. The ROS notebooks follow the book's examples, figures and numbers closely; [`docs/Todo.md`](docs/Todo.md) lists where they differ from the book or leave something out.

The notebooks use Stan (the `cmdstan` executable) through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl). Support functions and datasets come from RegressionAndOtherStoriesCmdStanPlutoSupport.jl. Where notebooks need additional packages, they use the same ones as StatisticalRethinking, e.g. Loo.jl, PSIS.jl, CausalInference.jl and StanARM.jl, together with their package extensions.

## Usage

The notebooks need:

* Julia 1.11 or later.
* A CmdStan installation (≥ 2.40). Point CmdStan.jl to it with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README for details.

1. Clone this project into `~/.julia/dev` and install the dependencies. The support package, RegressionAndOtherStoriesCmdStanPlutoSupport.jl (version 0.3, which loads RegressionAndOtherStories.jl v2 with the datasets), is registered and is installed from the General registry:

```
$ cd ~/.julia/dev
$ git clone https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesCmdStanPluto.jl.git RegressionAndOtherStoriesCmdStanPluto
$ cd RegressionAndOtherStoriesCmdStanPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

   To work on the support package itself, clone it next to this project and use that copy instead of the registered one:

```
$ julia --project=. -e 'using Pkg; Pkg.develop(path="../RegressionAndOtherStoriesCmdStanPlutoSupport")'
```

   `Pkg.free("RegressionAndOtherStoriesCmdStanPlutoSupport")` switches back to the registered version.

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./ROS/`.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesCmdStanPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be cloned in `~/.julia/dev` as shown above. Switching between notebooks is also much faster this way.

## Notebooks

* `notebooks/ROS`: chapters 1–22 and appendix A, plus the health expenditure example, all checked against the book.
* `notebooks/ARM`: chapters 1–8, 12 and 13. Chapter 1 is a placeholder; chapters 6–8 ("Template" in their name) are still to be written.
* `research` and `scripts`: copied unchanged from ROSStanPluto; some files use packages that are not in this project.

Notebook names start with the chapter number, with a leading zero so they sort in order. A chapter with more than one
notebook numbers them by section, e.g. `02.01-Data and Measurement.jl` and `02.02-Health expenditure.jl`.

Any feedback is appreciated. Please open an issue if you have questions or suggestions.

## Testing

`test/runtests.jl` runs every notebook, each in its own Julia process:

```
$ julia --project=. test/runtests.jl
```

`ROS_NOTEBOOKS` (run only notebooks whose path contains this text; several texts can be given, separated by commas, e.g. `ROS/11,ROS/12`), `ROS_NTASKS` (notebooks run at once, default 4) and `ROS_TIMEOUT` (seconds per notebook, default 1200) control the run. The test checks that every cell runs; it does not check plots or interactive behaviour. It runs the cells in the order they are saved in the file, not in Pluto's dependency order, so a cell must come after the cells it uses.

GitHub Actions runs the same test (`.github/workflows/CI.yml`) with CmdStan 2.40.0 on every push to `main`, on pull requests, weekly (to catch breakage from new versions of the registered packages) and when started by hand (Actions > Notebooks > Run workflow). The notebooks are split over 4 jobs that run in parallel (ARM, ROS chapters 1–10, 11–15 and 16–22 with appendix A); if a job fails, its notebook logs are attached to the run.

## Acknowledgements

Of course, without the books by Andrew Gelman, Jennifer Hill and Aki Vehtari, this project would not have been possible. The ROS datasets come from their [ROS-Examples](https://github.com/avehtari/ROS-Examples) repository.

This project started as a copy of [ROSStanPluto.jl](https://github.com/RegressionAndOtherStoriesJulia/ROSStanPluto.jl), which uses StanSample.jl, and follows the structure of [StatisticalRethinkingCmdStanPluto.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingCmdStanPluto.jl).
