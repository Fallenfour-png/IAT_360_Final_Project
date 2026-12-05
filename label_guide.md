# Label guide: the five outcome classes

Copied from the team's "Label Guide" tab. How clearly the labels are defined is the biggest factor in model quality.

| Label | Definition | Example | Not this label |
|---|---|---|---|
| `worked_well` | Reports a positive effect on the skin | "Acne cleared in 2 weeks", "dark spots faded" | Praise for texture, scent or packaging only → `no_outcome` |
| `no_effect` | Used it and saw no change | "Finished the bottle, no difference" | "Just started" → `no_outcome` |
| `caused_reaction` | A negative effect on the skin: breakouts, rash, burning, stinging, redness, itching, peeling, swelling | "Broke me out in tiny bumps" | Mild tingling the reviewer calls fine |
| `mixed` | A positive effect and either a reaction or no effect on another concern | "Cleared my acne but made me peel" | Two positives |
| `no_outcome` | No skin result mentioned | Texture, scent, price, shipping, gift, "will update" | Any reported skin effect |

## Tie-break rules
- Label from the text only, never from the star rating.
- A reaction plus no effect, with no positive → `caused_reaction`.
- "Purging" that ended well → `mixed`. A breakout only → `caused_reaction`.
- If unsure, flag the review for the second annotator instead of guessing.

## Annotation process
1. **Candidate pools.** Most Sephora reviews are positive (64% are 5★), so rarer classes were found on purpose: 1–2★ plus reaction keywords (broke out, rash, burn, itch) for `caused_reaction`; 2–3★ plus "didn't do anything" / "no difference" for `no_effect`; 3★ for `mixed`; short reviews and "just started" for `no_outcome`. The rating only picks candidates. The label always comes from reading the text.
2. **AI pre-labelling, human check.** An AI suggested a label and a team member checked every one.
3. **Agreement check.** Two annotators label the same subset and compute Cohen's kappa, settle disagreements, then update this guide.
4. **Team test set.** Each member collected 30 reviews (6 per class) from outside the Kaggle files (Amazon, Paula's Choice, Sephora after March 2023, etc.), recorded the source URL, and left out usernames.
