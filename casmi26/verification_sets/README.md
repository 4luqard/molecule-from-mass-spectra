# casmi26/verification_sets/

The hidden test is a mix of three scorable kinds of molecule, in shares measured on the public leaderboard
(`registry.json`, `shares`):

| class | share | stands for | judged on |
|---|---|---|---|
| library | 19% | test molecules whose public reference spectra exist | `np`, `srecord` |
| pool | 40% | no public spectra, but in the curated candidate pool | `enovel` |
| pubchem | 26% | no public spectra, only in PubChem | `eoutside` |

(The remaining ~15%, in no database at all, score about 0 for every approach.)

No single held-out split looks like the test, so each class is judged on molecules **built to resemble that class**:
each set below lists molecule identities, and validation withholds them (and every structure sharing their identity
group) from every library the pipeline can see before scoring them.

| file | set | what it is |
|---|---|---|
| (built in) | panel | timsTOF natural products from the competition's example library: the closest data to the test's instrument |
| `dev.txt` | dev | natural products from other instruments that no network but one had seen |
| `devce.txt` | devce | natural products the simulators never saw, read only from spectra with a known collision energy (as the test's) |
| `seen.txt`, `seenlow.txt` | seen, seenlow | rare natural products the simulators did see: the library class at the test's documentation level |
| `fresh.txt`, `freshrec.txt` | fresh, freshrec | a later draw, **not read by any version until a change was chosen**: the untouched confirmation sets |
| `match.txt` | match | natural products drawn toward the test's profile (documentation, nearest relatives, mass, coverage) |
| `rowtrain.txt` | rowtrain | training rows for a learned score; never used to judge |
| `profile.csv` | | the profile of each set against the test's (documentation, mass, relatives, coverage) |
| `registry.json` | | the classes, sets, splits, measured shares and every revision of the protocol, with its reason |

Each set is split again by what is withheld: `novel` (the answer's spectra removed from every library), `outside`
(also removed from the candidate pool, so only PubChem holds it), `record` (a second library's record kept). A
change is judged by `scripts/validation/verify_change.py` on these splits, class by class, before any leaderboard reading.
