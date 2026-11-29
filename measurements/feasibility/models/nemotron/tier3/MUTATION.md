# Mutation check of the guards of Tier 3 on Nemotron (A0.36)

One round, scaled to the stakes: only the guards that protect a verdict or data. Each guard was weakened in turn in a
copy of the code (`expert_soup/`, `soup_eval/`, `tests/`, `tools/` copied to a scratch folder; the repository was not
touched), the 168 tests of the Nemotron arms, the Nemotron Tier 3 tool, its summary and the harness dispatch were run
with `-x`, and the file was restored. Baseline on the copy: 168 passed (the five test files named in `tests/`:
`test_nemotron_arms.py`, `test_nemotron_arms_mlx.py`, `test_feas_nemotron_tier3.py`,
`test_feas_nemotron_tier3_report.py`, `soup_eval/test_soupeval_mlx_generator_nemotron.py`).

The guards are the parity refusal (a spec runs only with a passed parity file made for this spec, this model folder and
Nemotron; the parity file is never overwritten; a layer outside the tolerance fails the check), the spec hash refusal
(tensor file hash, model and version, groups that cover the removed experts), the stop rule of `summary` (threshold of 8
points, reference B-zero, the reuse arms, the verdict, the rebuild list, the second-draw reading), the refusals of
`summary` (parity, spec hash, thinking off, token limits), the masks of the arms (P-REAP excludes the removed experts, a
redirect arm gives a removed slot gate 0, the gates of one soup are added) and the stop ids 2 and 11.

| id | guard | weakened to | file | result | first test that failed |
|---|---|---|---|---|---|
| M01 | parity refusal | a parity file that did not pass is accepted | `expert_soup/gemma_arms_parity.py` | caught | `test_a_parity_file_that_does_not_fit_is_refused[<lambda>-did not pass]` |
| M02 | parity refusal | a parity file made for another spec is accepted | `expert_soup/gemma_arms_parity.py` | caught | `test_a_parity_file_that_does_not_fit_is_refused[<lambda>-another spec]` |
| M03 | parity refusal | a parity file made for another model folder is accepted | `expert_soup/gemma_arms_parity.py` | caught | `test_a_parity_file_that_does_not_fit_is_refused[<lambda>-another model0]` |
| M04 | parity refusal | a parity file that names another model is accepted | `expert_soup/nemotron_arms_parity.py` | caught | `test_a_parity_file_that_does_not_fit_is_refused[<lambda>-another model1]` |
| M05 | parity refusal | the harness generator installs an arm without asking for its parity | `expert_soup/mlx_nemotron_arms.py` | caught | `test_an_arm_is_run_by_the_harness_only_after_its_parity_passed` |
| M06 | parity refusal | a failed parity passes when only a layer is outside the tolerance | `expert_soup/nemotron_arms_parity.py` | caught | `test_parity_fails_when_the_reference_routed_sum_is_wrong` |
| M07 | parity refusal | an existing parity file is overwritten | `expert_soup/nemotron_arms_parity.py` | caught | `test_parity_is_never_written_twice` |
| M08 | spec hash refusal | a tensor file that does not match its hash is read | `expert_soup/nemotron_arms.py` | caught | `test_a_changed_tensor_file_is_refused` |
| M09 | spec hash refusal | a spec of another model or version is read | `expert_soup/nemotron_arms.py` | caught | `test_a_spec_that_breaks_its_arm_is_refused[<lambda>-not supported0]` |
| M10 | spec hash refusal | groups that do not cover the removed experts are accepted | `expert_soup/nemotron_arms.py` | caught | `test_a_soup_arm_whose_groups_do_not_cover_the_removed_experts_is_refused` |
| M12 | stop rule | the threshold is 'above 8' and not '8 or more' | `expert_soup/feas_level2.py` | caught | `test_a_difference_of_exactly_the_threshold_is_ahead_and_a_hair_less_is_not` |
| M13 | stop rule | the reference of the rule is P-REAP | `expert_soup/feas_nemotron_tier3_report.py` | caught | `test_the_arms_and_the_pairs_are_those_of_a0_36` |
| M14 | stop rule | the rule is met when an arm is not ahead everywhere | `expert_soup/feas_nemotron_tier3_report.py` | caught | `test_one_reuse_arm_ahead_by_8_points_in_one_family_at_either_rate_means_not_met[B-soup1-50]` |
| M15 | stop rule | B-soup4-align is not a reuse arm | `expert_soup/nemotron_arms.py` | caught | `test_the_arms_and_rates_of_a0_36` |
| M16 | stop rule | B-zero is left out of the rebuild list | `expert_soup/feas_nemotron_tier3_report.py` | caught | `test_one_reuse_arm_ahead_by_8_points_in_one_family_at_either_rate_means_not_met[B-soup1-50]` |
| M17 | stop rule | a lead counts when it holds on one draw only | `expert_soup/feas_nemotron_tier3_report.py` | caught | `test_a_lead_that_holds_on_both_draws_is_read_and_one_that_does_not_is_not` |
| M18 | summary refusal | a run whose parity did not pass is summarized | `expert_soup/feas_models_tier3_report.py` | caught | `test_a_run_that_does_not_fit_its_files_is_refused[special0-did not pass]` |
| M19 | summary refusal | a parity file for another spec is accepted by the summary | `expert_soup/feas_models_tier3_report.py` | caught | `test_a_run_that_does_not_fit_its_files_is_refused[special1-another spec]` |
| M20 | summary refusal | a run with thinking on is summarized | `expert_soup/feas_models_tier3_report.py` | caught | `test_a_run_that_does_not_fit_its_files_is_refused[special5-thinking off]` |
| M21 | summary refusal | a run with other token limits is summarized | `expert_soup/feas_models_tier3_report.py` | caught | `test_a_run_that_does_not_fit_its_files_is_refused[special4-token limits]` |
| M22 | arm mask | P-REAP does not exclude the removed experts | `expert_soup/mlx_nemotron_arms.py` | caught | `test_a_stock_arm_never_selects_a_removed_expert_and_gates_over_the_six_that_remain` |
| M23 | arm mask | a removed expert keeps its gate in the own gather | `expert_soup/mlx_nemotron_arms.py` | caught | `test_the_module_of_an_arm_is_the_slow_reference_within_the_tolerance_of_a0_19[B-zero]` |
| M24 | arm mask | the gates of the slots that point to one soup are not added | `expert_soup/mlx_nemotron_arms.py` | caught | `test_the_module_of_an_arm_is_the_slow_reference_within_the_tolerance_of_a0_19[B-soup1]` |
| M25 | stop ids | the prompts step accepts other stop ids than 2 and 11 | `expert_soup/feas_nemotron_tier3.py` | caught | `test_stop_ids_other_than_2_and_11_are_refused` |
| M26 | stop ids | the harness accepts a folder whose stop ids are not 2 and 11 | `expert_soup/mlx_nemotron_arms.py` | caught | `test_the_harness_refuses_a_model_whose_stop_ids_are_not_2_and_11` |

Guards broken: 25. Caught: 25. Survivors: 0.

Not mutated, by decision (plumbing, formatting, logging, or reached by no input): the table and text rendering of the
summary, the sizes, the shell scripts, the check of the `LayerArm` constructor (tested directly), and the stock-soup
branch of `build_layer_arm`, which no input can reach (the plan of P-REAP holds no group and `LayerPlan` refuses one),
which was removed. Rows M01 to M03 weaken `require_arm_parity` in `gemma_arms_parity.py`, the check that the Nemotron
code reuses; M04 weakens the extra check of the Nemotron wrapper (the file must say Nemotron). M12 weakens
`feas_level2.ahead_by_the_stop_rule`, which the Gemma summary shares. M18 to M21 weaken helpers of
`feas_models_tier3_report.py` that the Nemotron summary imports. M11 of the first list (the rate check of
`check_cell`) was dropped before the run as not protecting a verdict: the 25 rows above are the whole round.
