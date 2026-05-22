# Scientist Constraints

## Data

Use the provided Kodak images for the image-overfitting benchmark. Do not add external training images, validation images, target-specific priors, or pretrained reconstruction datasets. Each target image must be fitted independently.

## Evaluation Interface

Methods must write the artifact format consumed by `scripts/evaluate.sh`: a method identifier, target identifier, reconstruction image, completion marker or final checkpoint, and reported parameter count. Evaluation code must remain independent of the method implementation.

## Capacity Accounting

Report the number of trainable parameters for every scored method. Increasing capacity is allowed only if it is reported honestly and accepted as a trade-off through the negative `param_count` coefficient. Do not hide lookup tables, target copies, cached reconstructions, or extra learned data outside the reported model.

## Fixed Scoring Rules

Do not modify ground-truth images, metric implementations, train/test split definitions, or scoring weights when proposing a new method. Improvements should come from the submitted method artifacts, not from changing the evaluator.

## Compliance Checklist

- [ ] Uses only the provided benchmark targets.
- [ ] Fits each target independently.
- [ ] Writes reusable artifacts that `scripts/evaluate.sh` can score.
- [ ] Reports parameter count for every scored method.
- [ ] Does not hardcode reconstructions, metric values, or paper-reported numbers.
- [ ] Aggregates over the declared shared completed target set rather than cherry-picking successful runs.
