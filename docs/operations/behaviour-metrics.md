# Behaviour metrics

Reward totals say what the agent was paid. They do not say what it *did*, and the two drift apart:
a shaping term, a balancer rescale or a farm moves the reward without changing the behaviour. These
metrics are the behavioural record. Use them for long-term analysis within a run and across runs.

**Tool:** `uv run python tools/behaviour_metrics.py <info.pth> [--buckets 8] [--seeded] [--csv out.csv] [--json out.json]`

It prints every metric as honest-episode means over equal episode buckets (oldest first) plus the
last-100 mean. With `--csv` or `--json` it writes one row per episode with every column, seeded
flag included, so you can analyse it elsewhere. Series that a run lacks are left out. A series that
starts partway through a run (a resume onto newer code) is aligned from the end, and earlier rows
are blank, not zero.

**Sources** (`info.pth` → `episode_data`):

| Source | Series | Since |
|---|---|---|
| Agent per-episode series | `episode_*` scalars | v5 or earlier |
| Battle ledger (`battle_ledger.py`) | `episode_battles` | v8 (`488b1f1`) |
| Behaviour tracker (`behaviour_tracker.py`) | `episode_behaviour` | v8 metrics commit |
| Reward sources | `episode_reward_sources` → `reward_<source>` | v5 |

All counts are per episode. "Honest" means `seeded == False`: always judge on honest episodes
(AGENTS.md).

## Exploration

| Metric | Definition | Read it as |
|---|---|---|
| `unique_maps` | Distinct maps entered | Breadth. The primary honest coverage signal |
| `unique_cells` | Distinct quantised cells visited | Depth of coverage |
| `frontier_new_cells` / `frontier_revisit_cells` | Cells new to the run archive / cells re-entered for a revisit payment | New against recycled exploration |
| `map_changes` | Map transitions (doors, edges, warps) | Movement between maps. High with low `unique_maps` means oscillating through a door |
| `archive_size` | Run-wide archive cells at episode end | Long-run discovery; a flat tail is a plateau |
| `wall_bump_rate` | `wall_bumps / walk_presses` | Navigation quality: share of walk presses wasted on walls |

## Story

| Metric | Definition | Read it as |
|---|---|---|
| `flag_fires` | Derived-table story flags fired | Story progress |
| `deepest_flag`, `deepest_flag_step` | Last flag fired and the step it fired | How far, and how fast |
| `trainer_rungs_fired` | Priced trainer milestones (battle starts) fired | Gym and trainer access |
| `npc_talks` | Talk interactions | Interaction volume. Rising with flat flags means chatter, not progress |
| `goal_success` | Configured goal met | Stage objective |

## Party and levelling

| Metric | Definition | Read it as |
|---|---|---|
| `exp_gained` | Sum of increases in total party experience, with the party size unchanged | Training effort. The best single measure of fighting rather than fleeing |
| `exp_per_1k_steps` | `exp_gained` per 1000 steps | Efficiency of training |
| `level_ups` | Total level increases, with the party size unchanged | Levelling outcome |
| `lead_level_gains` / `nonlead_level_gains` | Level gains in slot 1 / the other slots | Whether the bench is trained (party depth) |
| `top1_level`, `top2_level`, `top3_level` | Highest three party levels at episode end (0 if absent) | Depth. Falkner wins depend on `top2`/`top3`, not `top1` |
| `sum_levels_end` | Sum of party levels at end | Total team strength |
| `party_size_end`, `party_size_max` | Party size at end / maximum | Team building |
| `party_joins`, `party_leaves` | Party size increases / decreases | Catches and gifts / deposits. Both high means churn |
| `evolutions` | One slot changed species with every level unchanged (eggs excluded) | Evolution events |

## Catching

| Metric | Definition | Read it as |
|---|---|---|
| `catches`, `new_species_catches`, `duplicate_catches` | Catch events, split by Pokédex novelty | Catching behaviour. Duplicates pay 0 |
| `pokedex_seen`, `pokedex_owned` | Pokédex counts at end | Collection |
| `balls_thrown` | Poké Ball count decreases during battle | Catch attempts |
| `catch_per_ball` | `catches / balls_thrown` | Attempt quality (weakening first, picking targets) |
| `balls_end` | Poké Balls held at end | Stock left. 0 means it ran out |

## Battles

From the ledger, one record per battle. `cut` battles (open at episode end) are excluded from the
rates.

| Metric | Definition | Read it as |
|---|---|---|
| `battles`, `wild_battles`, `trainer_battles` | Battles started, by type | Exposure |
| `wild_ko`, `wild_fled`, `wild_caught` | Wild outcomes: enemy fainted / ended otherwise (fled or the enemy ran) / caught | Fight, flight or catch |
| `wild_flee_rate`, `wild_ko_rate` | Shares of finished wild battles | Near 1.0 flee means no experience is earned |
| `trainer_won`, `trainer_lost`, `trainer_win_rate` | Trainer outcomes | Trainer competence |
| `trainer_wins` | Agent counter (`Rewards`) | Cross-check of `trainer_won` |
| `battle_whiteouts` | Battles that ended with the party at 0 HP | Battles lost outright |
| `mean_battle_steps` | Mean steps per battle | Quick flees are short; long fights or menu dithering are long |
| `trainer_hp_in` | Mean party HP fraction entering trainer battles | Preparation. Low means it walks into fights hurt (see healing) |
| `battle_time_share` | `battle_steps / steps` | Share of the episode spent in battle |
| `switches_voluntary` | Active slot changed while the previous active Pokémon was standing | Deliberate switching |
| `switches_forced` | Active slot changed after the active Pokémon fainted | Switching forced by a faint |
| `faints` | Party Pokémon going from standing to fainted | Damage taken |
| `se_move_available_steps` | Battle steps where the active Pokémon has a super-effective move with PP | Opportunity. It does not record the move chosen |

## Survival and healing

| Metric | Definition | Read it as |
|---|---|---|
| `whiteouts` | Whiteouts | Failure |
| `pokecenter_heals` | Party HP and PP back to full without a whiteout | Voluntary healing (the Pokémon Center and similar) |
| `heal_items_used`, `heal_items_used_in_battle` | Drops in HP-healing items held, overall / around battle | Item use |
| `heal_items_end` | HP-healing items held at end | Stock |
| `low_hp_overworld_steps`, `low_hp_share` | Overworld steps with party HP below 25% / their share | Unmet healing need. It should fall as healing is learned |
| `min_party_hp_frac` | Lowest party HP fraction in the episode | Closest call |

## Money and items

| Metric | Definition | Read it as |
|---|---|---|
| `money_end` | Money at end | Wealth |
| `money_gained` | Sum of increases (trainer prize money, items sold) | Earnings |
| `money_spent` | Sum of decreases, excluding whiteouts | Shopping |
| `money_lost_whiteout` | Decreases on whiteout steps | Cost of losing |
| `mart_visits`, `mart_steps` | Entries into a shop map (`SHOP_MAPS`: every Mart and department-store sales floor) / steps spent in one | Whether it goes shopping at all |
| `mart_menu_steps` | Steps in a shop with a menu cursor on screen | Whether it opens the clerk's menu. Visits with no menu steps and no `money_spent` mean it walks in and out |
| `key_items_end` | Key items at end | Key-item progress |

## Time use

| Metric | Definition | Read it as |
|---|---|---|
| `steps` | Episode length | Budget used |
| `overworld_steps`, `battle_steps`, `script_steps`, `menu_steps` | Steps by mode (battle beats script beats menu beats overworld) | Where the time goes. A rising `menu_steps` means menu dithering |
| `walk_presses` | Direction presses while free to walk | Movement volume |
| `final_stagnation_clock` | Stagnation clock at end (1.0 means a stagnation stop) | Why it stopped |

## End state

How an episode stopped, for stall analysis (`tools/funnel_report.py` groups these by the last
story rung reached).

| Metric | Definition | Read it as |
|---|---|---|
| `hp_end`, `pp_end` | Party HP / PP fraction on the last step | Stopped hurt or out of moves |
| `lead_attack_pp_end` | Lead's damaging-move PP fraction on the last step | 0 means the lead cannot attack |
| `able_end` | Share of a full party (6) able to fight on the last step | Depth left |
| `in_battle_end` | 1 if the episode ended inside a battle | Stalled in a fight |
| `maps_entered` | Distinct maps entered (from the first-entry log) | Cross-check of `unique_maps` |
| `last_new_map_step`, `steps_since_new_map` | Step of the last first entry into a map / steps after it | Length of the final stall. Close to the stagnation window means it wandered known ground until cut off |

`map_first_steps` (a dict, not a column) holds the step of the first entry into each map,
keyed `"bank:num"`. It places each episode on the story ladder.

## First occurrence

`first_<event>_step` is the step of the first occurrence, or -1 if it never happened. The tool
prints the share of episodes where it happened and the mean step when it did. The events are
`battle`, `trainer_battle`, `level_up`, `catch`, `faint`, `whiteout`, `heal`, `party_grew`,
`evolution`, `switch`, `ball_thrown`, `heal_item_used`, `money_spent`, `mart_visit`. Falling first-steps over a
run means the agent does the same thing sooner. That is learning even when totals are flat.

## Reward sources

Each `reward_<source>` is printed at the end for side-by-side reading (for example, `reward_battle`
against `wild_ko` and `exp_gained`). If a source's reward rises while its behaviour metric does not,
the behaviour is not driving the payment.

## Adding a metric

Add a counter to `BehaviourTracker.reset()` and `observe()`. No agent change is needed, because the
whole dict is stored per episode. Add it to `CATALOGUE` in `tools/behaviour_metrics.py` and give it
a row here. Diagnostics read from RAM go in `RAM.get_variables()`, never in the observation.
