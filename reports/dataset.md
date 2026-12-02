# Dataset provenance and quality

Chávez-Sánchez, M., Torres-Ramos, S., Roman-Godinez, I., and Salido-Ruiz, R. A. (2026). *An electroencephalographic and behavioral dataset from the Iowa Gambling Task application on non-clinical participants*, version 2. Mendeley Data, DOI 10.17632/2pw2m39yct.2, published January 9, 2026. Data are licensed under CC BY 4.0. [Dataset record](https://data.mendeley.com/datasets/2pw2m39yct/2) · [License terms](https://creativecommons.org/licenses/by/4.0/)

The archived data description and the accompanying *Scientific Data* paper describe a computerized four-deck task with 100 choices, a rest break, and 100 more choices. Subjects were de-identified University of Guadalajara students. The archive's actual folder labels are `s-01` through `s-59`. The version 2 file index and folder listing were joined on Mendeley's folder IDs to create the pinned manifest. It records the public URL and publisher SHA-256 for every downloaded file. [Companion publication](https://doi.org/10.1038/s41597-026-06662-0)

| Raw identifier or field | Verified meaning | Processed representation |
| --- | --- | --- |
| Folder name | Pseudonymous participant identifier | `participant`, preserved |
| `iteration` | Integer trial number from 1 to 200 | `trial` |
| `decision` | Chosen deck, A/B/C/D | `deck` |
| `win` | Nonnegative gain in credits | `gain` |
| `lose` | Signed penalty, zero or negative | `loss = -lose` |
| Derived | Gain minus nonnegative loss | `net = win + lose` |
| `balance` | Account credits after current outcome | `balance`, validated against initial credits plus cumulative net |
| Derived | Segment before or after the documented pause | `session`, 1 or 2 |
| Derived | Nonoverlapping groups of 20 trials | `block`, 1 to 10 |
| `EEG sample` | Synchronization sample index | Used for the missing-cell inventory only |

The raw header has no explicit reaction-time column. Each trial provides a gain and may also provide a loss, including trials with zero net outcome. Decks A and B pay 100 credits before any penalty. C and D pay 50. Observed penalty magnitudes are 250 on A, 1,250 on B, 50 on C, and 250 on D. The raw files contain realized outcomes for the chosen deck. Observed reward and loss pairs match across participants at every shared within-deck draw index.

All 59 behavioral CSVs and the descriptor matched their publisher checksums. Ingestion validated 11,800 trials, 5,900 in each segment, with zero blank cells in the raw schema, zero exclusions, and no balance discrepancies using 2,000 initial credits. Invalid behavioral sequences are excluded as a unit and logged in the audit. An inventory or checksum mismatch stops ingestion. No source values were imputed. The processed file adds the fields in the table and omits the synchronization column. Demographic, clinical, and EEG files were outside the behavioral analysis.

Processed and derived data in this project are adaptations of the credited CC BY 4.0 source. Saved results include the exact processed input hash and the raw manifest hash. See [the ingestion audit](../results/primary/run.json) and [the pinned source manifest](../configs/mendeley-v2.json).
