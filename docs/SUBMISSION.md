# Submission checklist

What's done for the Lexsi submission, and what still has to be clicked through by hand.

## Done

- **The page judges open.** Article and all results, live and free:
  https://huggingface.co/spaces/shahanxd/magpie (the Article tab is the article).
- **Hardened model** with weights and a model card (CC-BY-NC-4.0):
  https://huggingface.co/shahanxd/fire_rr
- **Dataset card** corrected: https://huggingface.co/datasets/shahanxd/magpie-core-v1
  (it holds the final v2 Aya core; the "v1" in the name is just history).
- **Code on `main`**, which is what the judges look at.
- Organizer answers: publishing is fine, and tagging teammates is fine (judges see a PII-masked copy).

## Still to do

### 1. Open the dataset to judges

It's private, so judges currently get a 404. In
https://huggingface.co/datasets/shahanxd/magpie-core-v1/settings:

- **Change repository visibility** -> **Public**
- **Gated access** -> **Enable**, approval **Automatic**.
  The terms form (affiliation and intended use) is already in the card.

### 2. Finish the HF collection

https://huggingface.co/collections/shahanxd/lexsi-6aedf40eefc742173da5acbc -> **Add to collection**,
add the Space `shahanxd/magpie` and the model `shahanxd/fire_rr` (keep the dataset).
The API token can't edit collections, so this one is manual.

### 3. Article link for the form

HF articles need PRO now, so we submit the Space as the article:
https://huggingface.co/spaces/shahanxd/magpie.
Worth confirming on Discord that a Space page is fine as the article.

### 4. Native-speaker check

Download https://huggingface.co/datasets/shahanxd/magpie-core-v1/blob/main/native_review_15pct.csv,
fill the `ok (y/n)` column, and `fixed_translation` wherever a line reads wrong. Then fold it back
in and report the agreement rate.

### 5. Upstream PRs (C5)

These can be done entirely in the browser, a few minutes each.

**SafeTune**

1. Fork https://github.com/Lexsi-Labs/SafeTune.
2. In the fork: **Add file -> Create new file**, named `src/safetune/multilingual_refusal.py`.
3. Paste in [`contrib/safetune_multilingual_refusal.py`](../contrib/safetune_multilingual_refusal.py) (open Raw, copy all).
4. **Commit changes** -> **Create a new branch** -> **Propose changes**.
5. **Create pull request**, with the title and description from section 1 of [`contrib/README.md`](../contrib/README.md).

**AuditKIT**: same steps, with

- repo https://github.com/Lexsi-Labs/AuditKIT
- new file `src/auditkit/redteam/probes/indic.py`
- contents of [`contrib/auditkit_indic_redteam.py`](../contrib/auditkit_indic_redteam.py), PR text from section 3 of `contrib/README.md`.

### 6. Laptop demo

Skipped for now.
