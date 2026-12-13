# Todo: deviations from the book and open issues

The ROS notebooks were checked chapter by chapter against *Regression and Other Stories*. This file lists the places where a notebook differs from the book, leaves something out, or needs another look. Book values are in brackets.

Most differences come from three sources:

* **Simulated data.** Julia's random numbers are not R's, so simulated examples give different numbers than the book; only the conclusions carry over.
* **rstanarm and brms.** The notebooks fit hand-written Stan models with rstanarm's default priors (or the priors of the book's `brm` calls). Small differences in the last digit are expected and are not listed below.
* **Data not in ROS-Examples.** Some examples cannot be reproduced.

## Left out (no data in ROS-Examples)

- [ ] 2.01: figure 2.5 (redistricting); ROS-Examples has the plot but not its data.
- [ ] 2.01: figure 2.13 (death rates by region).
- [ ] 11.02: figures 11.15 and 11.16 (adult survey); the notebook makes the same point with the earnings data.
- [ ] 11.02: section 11.7, kid IQ split by birth year; no birth years in the data.
- [ ] 12.01: figure 12.6 (handedness histogram).
- [ ] 15.01: the death sentence example.
- [ ] 17.01: the Xbox survey (figures 17.3 to 17.5).
- [ ] 17.02: censored waiting times for death penalty appeals (figure 17.8).

## Left out or replaced by choice

- [ ] 14.02: figure 14.7, a made-up illustration in the book.
- [ ] 19.02: the arsenic illustration at the end of chapter 19, which only discusses a chapter 13 model.
- [ ] 21.02: section 21.4 has no data in the book; the notebook uses its own twin-pairs simulation. Difference-in-differences is text only.
- [ ] 22: sections 22.1 to 22.5 and the Gaussian process and BART parts of 22.7 are text only.
- [ ] 22: the book's `stan_gamm4` spline is replaced by a penalized B-spline (binomial) model in Stan, and R's `loess` by a small Julia loess with R's defaults. There are no book numbers to compare, only figure 22.6.
- [ ] 22: the 10,000 × 100 logistic regression in 22.8 is simulated; the book gives no results for it.
- [ ] Appendix B (ten tips) has no notebook. It is text only.

## Numbers that differ from the book

- [ ] 7: coverage simulation runs 100 fake datasets, not the book's 1000, to keep Pluto fast. Coverage 72% / 95% [63% / 93%].
- [ ] 7: forecast 52.4 and 73% [52.3 and 72%]; the book rounds coefficients first.
- [ ] 8.4: Fibonacci fit −13.7 (7.1), 5.1 (1.1), σ 10.3 (2.8) [−13.8 (6.7), 5.1 (1.1), 10.0 (2.5)].
- [ ] 10.01: interaction fit differs by less than one standard error; least squares gives a mom_iq slope of 0.97 [1.1].
- [ ] 11.02: K-fold example (simulated): 16 points with Pareto k > 0.7 [14]; 10-fold elpd −152.5 [−155.4]; horseshoe better by 24 (5.6) [13].
- [ ] 12.02: mesquite log model, difference 55 (24) [62 (28)]; the 10 folds are random.
- [x] 12.02: figure 12.11(c), the prior R² for the regularized horseshoe, piles up near 0 while the book's text calls it fairly flat. Checked against the book's figure: all six panels have the same shapes, so the notebook is right.
- [ ] 13, 14: simulated examples (13.5 prior simulation, figure 14.1: 0.8 + 2.3x [1.3 + 3.6x]) differ from the book's draws.
- [ ] 14.02: the 1968 NES subset has 847 respondents [876].
- [ ] 14.02: number of binned residuals outside the bounds changes slightly from run to run [1].
- [ ] 15.03: one apartment in the roaches zero-inflated model has Pareto k > 1, so that LOO value is uncertain.
- [ ] 16.01: Rosado sample size 172 [180]; the book rounds 2.34 to 2.4.
- [ ] 18: the design simulation (section 18.6) adds twin and individual deviations to the book's tables, which otherwise make blocking trivially perfect. This is an addition, not the book's.
- [ ] 19.01: interaction model 14.6 and −0.12 [11.61 and −0.09], within one standard error (about 9).
- [ ] 19.02: figure 19.10 regression −1.62 [−1.5]. This is the exact population regression with half the families treated; treating 40% or 60% gives −2.3 or −0.86, so no simple share gives −1.5. ROS-Examples has no code for this example, so the book's value probably comes from a finite simulation or rounding. Left as is.
- [ ] 20.02: 13 treated propensity scores above all controls [12].
- [ ] 20.02: matching with replacement is unstable. With posterior-mode propensity scores: 8.1 ± 2.2 (MLE scores give 10.8) [10.6]; with states: 9.3 ± 2.2 [6.7]; IPTW 8.1 [8.6]. Matched SD ratios differ a little because the matches differ.
- [ ] 21.01: two-stage least squares standard errors 4.10 and 3.94 [4.04 and 3.89]; joint Stan model 8.1 (4.5) and 13.9 (3.8) [brms 8.0 (4.7) and 14.1 (4.0)].

## Other issues

- [ ] ARM: chapter 1 is a placeholder (a copy of ROS chapter 1), and chapters 6 to 8 ("Template") are still to be written. The ARM notebooks have not been checked against the ARM book.
- [ ] Register RegressionAndOtherStoriesCmdStanPlutoSupport 0.2.0 after 0.1.0 (JuliaRegistries/General#180028) is merged; the notebooks need the data added in 0.2.0.
- [ ] The test (`test/runtests.jl`) runs each notebook top to bottom, not in Pluto's dependency order. A notebook whose cells are saved out of order passes in Pluto but fails the test (fixed once, in chapter 7).
