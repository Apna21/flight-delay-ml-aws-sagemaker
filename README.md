# Flight Delay Prediction – ML Pipeline on Amazon SageMaker

An end-to-end machine-learning pipeline on **AWS** that predicts, at the moment of booking, whether a US domestic flight will arrive more than 15 minutes late. Built for my final-year Cloud module (CS3CS) at the University of Reading (May 2026) in an AWS Academy sandbox.

**Result:** the tuned XGBoost model met every business target I set: **recall 0.81** (target ≥ 0.70), **precision 0.30** (target ≥ 0.30) and **F1 0.44** (target ≥ 0.40). That is a **142× improvement in recall** over the baseline model.

![ROC curve of the best model](images/roc_best_model.png)

## The problem

Delays cost the US economy around $33bn a year. Picture a travel booking site that wants to warn customers about likely delays. **Missing a real delay costs more than a false alarm**, so the model is judged on recall of the "delayed" class, not accuracy. A model that predicts "on time" for everything still scores 79% accuracy, which shows why accuracy is the wrong measure here.

- **Data:** 1,635,590 flights (2014–2018, the 9 busiest US airports and 5 largest airlines), from the BTS on-time performance data, joined with NOAA daily weather for each origin and destination airport
- **Task:** binary classification (delayed more than 15 minutes, or not)

## AWS architecture

| Service | How I used it |
| --- | --- |
| **Amazon S3** | Raw data ingestion, train/validation/test CSVs, model artefacts and batch-transform outputs. Keeping storage separate from compute meant results survived after the containers shut down. |
| **SageMaker Notebook Instance** | JupyterLab on `ml.m4.xlarge` for preprocessing, EDA and orchestrating jobs (Python, pandas, boto3, SageMaker SDK) |
| **SageMaker Training** | Built-in **Linear Learner** and **XGBoost** algorithms in managed training containers |
| **SageMaker Hyperparameter Tuning** | Tuning job searching `alpha`, `eta`, `min_child_weight`, `subsample` and `num_round`, maximising validation AUC |
| **SageMaker Batch Transform** | Cost-efficient inference over the 163,500-row test set, using temporary instances instead of an always-on endpoint |
| **IAM** | Separate roles for the notebook instance and for training jobs, within the sandbox's least-privilege restrictions |
| **CloudWatch** | Training and tuning job logs |

## How I got from 0.6% to 81% recall

| Step | Change | Recall (delayed) |
| --- | --- | --- |
| 1 | Baseline Linear Learner | 0.6% |
| 2 | Feature engineering: US federal holiday flag and origin/destination weather (wind, rain, snow, temperature) | 5.9% |
| 3 | Switched to XGBoost (non-linear) | 10.3% |
| 4 | Decision-threshold sweep from 0.10 to 0.90, so the threshold reflects the uneven business cost | 82% at 0.15 |
| 5 | Hyperparameter tuning, then a second threshold sweep | **80.8% at 0.15, with precision raised to the 0.30 floor** |

![Threshold sweep](images/threshold_curve.png)

**Main lesson:** threshold tuning gave by far the biggest gain. Feature engineering, the change of model and tuning improved how well the model *ranks* flights (AUC 0.50 → 0.55). Choosing the threshold to fit the cost of each kind of error is what turned that ranking into a useful decision.

## Problems I solved along the way

- A lab-provided ROC helper crashed with newer scikit-learn (≥ 1.3), because `roc_curve` now returns `inf` as its first threshold. I patched it to use a finite value.
- Confusion-matrix figures came out blank, so I regenerated them by re-reading the batch-transform predictions from S3 instead of paying to re-run inference.
- I worked around sandbox IAM limits (for example, `s3:ListAllMyBuckets` was denied).

## Files

- `flight_delay_sagemaker.ipynb`: the full notebook (data processing, EDA, training, tuning, evaluation). Lab-specific bucket and account IDs are redacted.
- `images/`: EDA plots, ROC curve, confusion matrix, threshold sweep and the SageMaker tuning jobs

## Credit

The notebook started from the **AWS Academy Machine Learning Foundations** flight-delay lab. My own work includes the business framing and success criteria, the weather and holiday feature engineering, the threshold sweeps, the hyperparameter-tuning setup and analysis, the fixes above, and the write-up.

**Tech:** AWS (S3, SageMaker, IAM, CloudWatch) · Python · pandas · boto3 · scikit-learn · XGBoost
