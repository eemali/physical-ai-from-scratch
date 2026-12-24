# Evaluation and calibration

**Phase:** 1 · **Code:** [`evaluation.py`](../code/evaluation.py) · **Related:** [logistic regression](logistic-regression.md), [linear regression](linear-regression.md), [probability](../../00-math/notes/probability.md)

> [!NOTE]
> A model is only as good as the way it is measured. This note covers the metrics computed from the confusion matrix, the ROC and precision–recall curves, how to choose a decision threshold, calibration, regression metrics, and how to split the data so that the measured score can be trusted.

## Introduction

- **Threshold metrics:** a classifier that outputs a score becomes a decision rule once a threshold is chosen. Accuracy, precision, recall and F1 describe that one decision rule.
- **Ranking metrics:** the ROC and precision–recall curves describe every threshold at once, so they measure how well the scores rank positives above negatives.
- **Calibration:** a separate question from ranking, namely whether a predicted probability of 0.8 is correct 80% of the time.
- **Protocol:** every metric is only meaningful on data that the model and every choice made about it never saw.

## Core

### 1. Confusion matrix and metrics at one threshold

A classifier outputs a score $s(\mathbf{x})$, and a threshold $t$ turns it into a label: $\hat{y} = 1$ when $s(\mathbf{x}) \geq t$ and $\hat{y} = 0$ otherwise. Comparing the predicted label with the true label gives four possible outcomes, and counting them over the dataset gives the confusion matrix:

| | Predicted positive ($\hat{y} = 1$) | Predicted negative ($\hat{y} = 0$) | Row total |
| --- | --- | --- | --- |
| **Actually positive** ($y = 1$) | True positives, TP | False negatives, FN | $P = TP + FN$ |
| **Actually negative** ($y = 0$) | False positives, FP | True negatives, TN | $N = FP + TN$ |

The first word says whether the prediction was right (true) or wrong (false), and the second word says what was predicted. Every sample falls into exactly one cell, so the four counts add up to the number of samples, $n = TP + FP + FN + TN$. The correct predictions lie on the diagonal (TP and TN), and the two kinds of error lie off it: a false positive is a false alarm, and a false negative is a miss.

Every metric at one threshold is a ratio of these counts. What a metric divides by decides which question it answers:

| Metric | Formula | Divides by | Question it answers |
| --- | --- | --- | --- |
| Accuracy | $\frac{TP + TN}{n}$ | All samples | What fraction of all predictions is correct? |
| Precision | $\frac{TP}{TP + FP}$ | Predicted positives (column) | Of the samples predicted as positive, what fraction is actually positive? |
| Recall, also called true positive rate or sensitivity | $\frac{TP}{TP + FN}$ | Actual positives (row) | Of the actual positives, what fraction is found? |
| Specificity, also called true negative rate | $\frac{TN}{TN + FP}$ | Actual negatives (row) | Of the actual negatives, what fraction is correctly left alone? |
| False positive rate | $\frac{FP}{FP + TN} = 1 - \text{specificity}$ | Actual negatives (row) | Of the actual negatives, what fraction raises a false alarm? |
| $F_1$ | $\frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}} = \frac{2 TP}{2 TP + FP + FN}$ | | How good is the balance between precision and recall? |

- **Accuracy is misleading when one class is rare.**

    Let $\pi = P/n$ be the fraction of positive samples. The true positives are the positives that are found, $TP = \pi n \cdot \text{recall}$, and the true negatives are the negatives that are left alone, $TN = (1 - \pi) n \cdot \text{specificity}$. Dividing their sum by $n$ shows that accuracy is a weighted average of the two per-class rates, with each class weighted by its size: accuracy $= \pi \cdot \text{recall} + (1 - \pi) \cdot \text{specificity}$. With 99% negative samples, a model that always predicts "negative" has recall 0 and specificity 1, so it reaches 99% accuracy and finds no positives at all. Accuracy should always be compared with the majority-class baseline $1 - \pi$, and on imbalanced data the metrics of the rare class are more informative.

- **Precision and recall answer different questions.**

    Precision looks at the samples predicted as positive and measures the cost of false alarms. Recall looks at the samples that are actually positive and measures the cost of misses. Raising the threshold predicts fewer samples as positive, which usually raises precision and lowers recall.

- **Rates computed within one row do not depend on the class balance, but precision does.**

    Recall, specificity and the false positive rate each divide by one row, that is, by one true class, so they stay the same if the number of negatives doubles. Precision divides by a column, which mixes both classes: doubling the negatives roughly doubles FP and lowers precision, even though the model has not changed.

- **F1 is high only when both precision and recall are high.**

    The harmonic mean is dominated by the smaller of the two values: a precision of 1.0 with a recall of 0.1 gives an F1 of 0.18, while the arithmetic mean would be 0.55. The count form $2TP/(2TP + FP + FN)$ shows that F1 ignores the true negatives, which suits problems where the negatives are many and uninteresting.

- **The $F_\beta$ score shifts the weight between precision and recall.**

    $F_1$ is the harmonic mean with equal weights, $1/F_1 = \frac{1}{2} \cdot \frac{1}{\text{precision}} + \frac{1}{2} \cdot \frac{1}{\text{recall}}$. $F_\beta$ is the weighted harmonic mean that puts $\beta^2$ times as much weight on recall as on precision: $1/F_\beta = \frac{1}{1 + \beta^2} \cdot \frac{1}{\text{precision}} + \frac{\beta^2}{1 + \beta^2} \cdot \frac{1}{\text{recall}}$. Solving for $F_\beta$ gives $F_\beta = \frac{(1 + \beta^2) \cdot \text{precision} \cdot \text{recall}}{\beta^2 \cdot \text{precision} + \text{recall}}$, and in counts $F_\beta = \frac{(1 + \beta^2) TP}{(1 + \beta^2) TP + \beta^2 FN + FP}$, so each miss lowers the score as much as $\beta^2$ false alarms. $F_2$ favors recall, for problems where a miss is expensive, such as detecting defects or pedestrians. $F_{0.5}$ favors precision, for problems where a false alarm is expensive, such as automatic alerts.

    **Example:** a model with precision 1.0 and recall 0.1 and a model with precision 0.1 and recall 1.0 both have $F_1 = 0.18$. $F_2$ is 0.12 for the first and 0.36 for the second, and $F_{0.5}$ is the reverse.

**Example:** the test set of the model in [Code](#code) has 20,000 samples, of which 1,175 are positive ($\pi = 0.059$). At the threshold 0.5, the counts are:

| | Predicted positive | Predicted negative | Row total |
| --- | --- | --- | --- |
| **Actually positive** | TP = 523 | FN = 652 | 1,175 |
| **Actually negative** | FP = 723 | TN = 18,102 | 18,825 |

The accuracy is $(523 + 18{,}102)/20{,}000 = 0.931$, below the $18{,}825/20{,}000 = 0.941$ of always predicting "negative". The recall is $523/1{,}175 = 0.45$ and the specificity is $18{,}102/18{,}825 = 0.96$, so the weighted average $0.059 \cdot 0.45 + 0.941 \cdot 0.96 = 0.931$ is almost entirely the specificity term. The model predicts "positive" for $523 + 723 = 1{,}246$ samples, of which only the 523 true positives are actually positive, so the precision is $523/1{,}246 = 0.42$. Fewer than half of the positive predictions are correct: there are $723/523 = 1.4$ false alarms for every true positive.

### 2. ROC curve and AUC

The ROC (receiver operating characteristic) curve shows how well the scores rank positives above negatives, at every threshold at once. The name comes from radar, where it plotted the probability of detection against the probability of false alarm over all detection thresholds. It is built in three steps.

**Step 1: sort the samples by score.** A good model puts most positives near the top of the sorted list and most negatives near the bottom. As a running example, take 10 test samples, 4 positive (P) and 6 negative (N):

| Rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Score | 0.95 | 0.90 | 0.80 | 0.70 | 0.60 | 0.50 | 0.40 | 0.30 | 0.20 | 0.10 |
| True label | P | P | N | P | N | N | P | N | N | N |

**Step 2: every cut of the sorted list is one threshold.** A threshold predicts "positive" for every sample above the cut and "negative" for every sample below it. Each cut gives two rates, each computed within one true class:

$$
\text{TPR} = \frac{TP}{P}, \qquad \text{FPR} = \frac{FP}{N}
$$

The true positive rate (the recall) is the fraction of positives above the cut, and the false positive rate is the fraction of negatives above the cut. The ROC curve is the set of points $(\text{FPR}, \text{TPR})$ over all cuts.

**Step 3: moving the cut down traces the curve.** Starting above rank 1, where nothing is predicted positive, the cut moves down one sample at a time:

| Cut below rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sample passed | | P | P | N | P | N | N | P | N | N | N |
| TP, FP | 0, 0 | 1, 0 | 2, 0 | 2, 1 | 3, 1 | 3, 2 | 3, 3 | 4, 3 | 4, 4 | 4, 5 | 4, 6 |
| TPR = TP/4 | 0 | 0.25 | 0.50 | 0.50 | 0.75 | 0.75 | 0.75 | 1 | 1 | 1 | 1 |
| FPR = FP/6 | 0 | 0 | 0 | 0.17 | 0.17 | 0.33 | 0.50 | 0.50 | 0.67 | 0.83 | 1 |

Passing a positive moves the curve up by $1/P$, and passing a negative moves it right by $1/N$. The curve therefore always runs from $(0, 0)$, where nothing is predicted positive, to $(1, 1)$, where everything is.

The figure shows the same curve. Each shaded rectangle lies under a step to the right, and its label is the number of positives ranked above that negative, divided by $P$.

![ROC curve of the 10-sample example, with a shaded rectangle under each step to the right, compared with the random diagonal and the perfect ranking](../assets/roc-example.png)

- **A random ranking gives the diagonal.**

    If the scores carry no information, the top fraction $q$ of the sorted list contains on average a fraction $q$ of the positives and a fraction $q$ of the negatives, so $\text{TPR} = \text{FPR} = q$ at every cut.

- **A perfect ranking passes through the top-left corner.**

    If every positive is scored above every negative, the curve rises from $(0, 0)$ to $(0, 1)$ while the cut passes the positives, and then moves right to $(1, 1)$ while it passes the negatives. At the corner $(0, 1)$, every positive is found with no false alarm. A real model lies between the two curves, and a curve below the diagonal ranks worse than chance.

The area under the curve, AUC (also written ROC-AUC), summarizes the curve as one number. It equals the fraction of positive–negative pairs in which the positive has the higher score:

$$
\text{AUC} = \frac{1}{P N} \sum_{i=1}^{P} \sum_{j=1}^{N} \mathbb{1}\big[ s(\mathbf{x}^+_i) > s(\mathbf{x}^-_j) \big] = P\big( s(\mathbf{x}^+) > s(\mathbf{x}^-) \big)
$$

where $\mathbf{x}^+_i$ are the positives, $\mathbf{x}^-_j$ are the negatives, $s$ is the model's score and $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise.

- **AUC is the probability that a random positive is scored above a random negative.**

    Picking one positive and one negative at random makes each of the $P N$ pairs equally likely, so the fraction of correctly ranked pairs is that probability. A perfect ranking gets every pair right (AUC = 1), and a random ranking gets half of them right on average (AUC = 0.5). Ties count as one half. The pair count is the Mann–Whitney U statistic divided by $P N$.

<details markdown="1">
<summary>Derivation: from the area to the pairs, with the example</summary>

1. Only the steps to the right add area. When the cut passes negative $j$, the curve moves right by $1/N$ at its current height, $\text{TPR} = TP/P$. At that moment the cut has passed exactly the positives ranked above negative $j$, so if $c_j$ is their number, the height is $c_j / P$.
2. Adding the rectangles gives $\text{AUC} = \sum_j \frac{1}{N} \cdot \frac{c_j}{P} = \frac{1}{P N} \sum_j c_j$.
3. The count $c_j$ is the number of correctly ranked pairs that contain negative $j$, so $\sum_j c_j$ counts every correctly ranked pair exactly once. Dividing by the $P N$ pairs gives the formula above.
4. A positive and a negative with the same score are passed by the cut together, so the curve takes a diagonal step. The area under that step is a triangle, half of the rectangle, which is why a tie counts as one half.

**Example:** in the running example, each cell below is one of the $4 \cdot 6 = 24$ pairs, marked 1 if the positive is ranked above the negative:

| | N at rank 3 | N at rank 5 | N at rank 6 | N at rank 8 | N at rank 9 | N at rank 10 | Row sum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **P at rank 1** | 1 | 1 | 1 | 1 | 1 | 1 | 6 |
| **P at rank 2** | 1 | 1 | 1 | 1 | 1 | 1 | 6 |
| **P at rank 4** | 0 | 1 | 1 | 1 | 1 | 1 | 5 |
| **P at rank 7** | 0 | 0 | 0 | 1 | 1 | 1 | 3 |
| **Column sum** $c_j$ | 2 | 3 | 3 | 4 | 4 | 4 | **20** |

The column sums are the rectangle heights times $P$: as areas, $\frac{1}{6} (0.50 + 0.75 + 0.75 + 1 + 1 + 1) = 0.833$. As pairs, $20/24 = 0.833$. The four zeros are the wrongly ranked pairs.

</details>

- **AUC does not depend on the threshold, the score values or the class balance.**

    It uses every cut, so no threshold is chosen. It uses only the order of the scores, so any increasing transformation, such as the sigmoid, Platt scaling or doubling the logits, leaves it unchanged; this is also why it says nothing about calibration. Both rates are computed within one true class, so duplicating every negative doubles both FP and $N$ and leaves the curve unchanged.

- **On rare positives, the ROC curve can look better than the model is.**

    With 1,000 positives and 99,000 negatives, a threshold that finds 800 positives with 1,000 false alarms gives $\text{TPR} = 0.80$ and $\text{FPR} = 1{,}000/99{,}000 = 0.01$, a point near the top-left corner. Its precision is only $800/1{,}800 = 0.44$, because the false positive rate divides the false alarms by the large number of negatives. Section 3 shows this directly.

**Example:** the model in [Code](#code) has an AUC of 0.80 on the test set.

### 3. Precision–recall curve and average precision

The precision–recall curve uses the same cuts of the sorted list as the ROC curve, but plots precision against recall:

$$
\text{recall} = \frac{TP}{P}, \qquad \text{precision} = \frac{TP}{TP + FP}
$$

Recall is the true positive rate from section 2. Precision takes the place of the false positive rate: it divides by the number of samples above the cut instead of by the number of negatives.

**Example:** for the running example of section 2, the cuts give:

| Cut below rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sample passed | P | P | N | P | N | N | P | N | N | N |
| TP, FP | 1, 0 | 2, 0 | 2, 1 | 3, 1 | 3, 2 | 3, 3 | 4, 3 | 4, 4 | 4, 5 | 4, 6 |
| Recall = TP/4 | 0.25 | 0.50 | 0.50 | 0.75 | 0.75 | 0.75 | 1 | 1 | 1 | 1 |
| Precision | 1.00 | 1.00 | 0.67 | 0.75 | 0.60 | 0.50 | 0.57 | 0.50 | 0.44 | 0.40 |

Passing a positive raises the recall by $1/P$ and raises the precision. Passing a negative leaves the recall unchanged and lowers the precision. Unlike the ROC curve, the precision–recall curve therefore zigzags rather than moving in one direction. At the last cut every sample is predicted positive, so the precision equals the fraction of positives, $P/n = 0.40$.

Average precision (AP) summarizes the curve as the sum of the precision at each cut, weighted by the increase in recall:

$$
\text{AP} = \sum_{k=1}^{n} (r_k - r_{k-1}) p_k
$$

where $p_k$ and $r_k$ are the precision and recall with the cut below rank $k$, so that the top $k$ samples are predicted positive, and $r_0 = 0$.

- **AP is the average of the precision measured at each positive.**

    Moving the cut past one sample changes the recall only if that sample is a positive: $r_k - r_{k-1} = 1/P$ when the sample at rank $k$ is a positive, and $r_k - r_{k-1} = 0$ when it is a negative. Every negative therefore contributes nothing to the sum, and the positive at rank $k$ contributes $\frac{1}{P} p_k$, where $p_k$ is the precision with the cut below that positive. Adding the contributions of the $P$ positives gives $\text{AP} = \frac{1}{P} \sum_{k \text{ positive}} p_k$, which is the average of the precision measured at the positives. In the example, the positives are at ranks 1, 2, 4 and 7, where the precision is 1.00, 1.00, 0.75 and 0.57, so $\text{AP} = (1.00 + 1.00 + 0.75 + 0.57)/4 = 0.83$.

- **AP adds steps, not trapezoids.**

    Precision is a ratio, $TP/(TP + FP)$, so it does not change linearly between two cuts. Joining the points with straight lines, as the trapezoid rule does for the ROC curve, would credit precision values that no threshold achieves, and it overstates the area. AP uses the precision at each positive as a flat step, which is how scikit-learn computes it. In the example, between recall 0.50 and 0.75 a trapezoid adds $0.25 \cdot (1.00 + 0.75)/2 = 0.219$ while the step adds $0.25 \cdot 0.75 = 0.188$, and over the whole curve trapezoids give 0.88 instead of 0.83.

    ![Steps and trapezoids under the precision–recall points of the 10-sample example: the steps give an area of 0.83, and the trapezoids give 0.88](../assets/ap-steps-vs-trapezoids.png)

- **A random ranking has an AP close to the fraction of positives, not 0.5.**

    For a random ranking, the top $k$ samples are a random subset, so on average $TP = k \cdot P/n$ and the precision is $P/n$ at every cut; its AP is therefore close to $P/n$. On data with 1% positives this is 0.01, so an AP of 0.3 is thirty times better than chance. AUC is 0.5 for a random ranking because it compares one positive with one negative, while precision divides by all the samples above the cut. On very small datasets the chance level is higher than $P/n$, because the first cuts are noisy: for the 10-sample example a random ranking averages an AP of 0.53, not 0.40.

- **Precision depends on the class balance, while the ROC curve does not.**

    Writing $TP = \text{TPR} \cdot P$ and $FP = \text{FPR} \cdot N$ gives $\text{precision} = \frac{\text{TPR}}{\text{TPR} + \text{FPR} \cdot N/P}$. The same ROC point gives a lower precision when the negatives outnumber the positives more. For the rare-positive case of section 2, $0.80/(0.80 + 0.0101 \cdot 99) = 0.44$, although the ROC point looked excellent.

- **Prefer the precision–recall curve when positives are rare and the positive predictions matter.**

    Precision shows false alarms directly, whatever the number of negatives. Fraud detection, defect detection and rare-event detection in robotics are usually judged this way. The ROC curve is a fair choice when both classes matter equally or when the class balance will change after deployment.

The left panel of the figure shows the example: each shaded step has the width $1/P$ and the height of the precision at one positive, so the shaded area is the AP. The right panel uses the same two score distributions at three positive rates. Their ROC curves are identical, with AUC 0.86, while their precision–recall curves fall as the positives become rare.

![Precision–recall points of the 10-sample example with AP as shaded steps, and precision–recall curves of the same score distributions at 50%, 10% and 1% positives](../assets/pr-curves.png)

**Example:** the model in [Code](#code) has an AP of 0.43, compared with 0.059 for a random ranking.

### 4. Choosing a threshold

- **The best threshold follows from the cost of each type of error.**

    If a false positive costs $c_{\text{FP}}$, a false negative costs $c_{\text{FN}}$ and the probability $p$ is calibrated, predicting positive has the expected cost $(1 - p) c_{\text{FP}}$ and predicting negative has the expected cost $p c_{\text{FN}}$. Predicting positive is therefore cheaper when $p \geq c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}})$. With equal costs the threshold is 0.5. If a missed defect costs nine times as much as a false alarm, the threshold is 0.1.

- **Without known costs, choose the threshold on validation data to meet a requirement.**

    Typical requirements are "the highest recall with a precision of at least 0.9" or "at most one false alarm per hour". The threshold is chosen on the validation set and then reported on the test set, never chosen on the test set.

- **A change in the class balance changes the right threshold.**

    If the positive rate in deployment differs from the training data, the calibrated probabilities change while the ranking does not, so the threshold has to be recomputed from validation data that matches deployment. In logistic regression, this shift moves only the bias, so the boundary moves parallel to itself (see [logistic regression](logistic-regression.md)).

### 5. Calibration

A model is calibrated when its predicted probabilities match the observed frequencies:

$$
P\big( y = 1 \mid \hat{p}(\mathbf{x}) = p \big) = p \quad \text{for every } p
$$

The condition reads: among the samples to which the model gives probability $p$, a fraction $p$ is actually positive, and this holds at every level of $p$, not only on average.

**Example:** grouping 1,000 test samples by their predicted probability gives:

| Model's prediction $p$ | Samples given $p$ | Actually positive | Observed fraction |
| --- | --- | --- | --- |
| 0.1 | 400 | 40 | 0.10 |
| 0.5 | 200 | 100 | 0.50 |
| 0.8 | 300 | 240 | 0.80 |
| 0.95 | 100 | 95 | 0.95 |

In every row the observed fraction equals the prediction, so this model is calibrated. An overconfident model would instead have, for example, only 70 positives among the 100 samples given 0.95.

Calibration alone is not enough: a model that gives every sample, positive or negative, the same probability, equal to the fraction of positives in the data, is calibrated, because that one prediction is correct on average, but it cannot tell any two samples apart, so its AUC is 0.5.

A reliability diagram groups the predictions into bins by predicted probability and plots the observed fraction of positives in each bin against the mean prediction. A calibrated model lies on the diagonal. The expected calibration error (ECE) and the Brier score summarize it:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{n} \big\lvert \bar{p} _b - \bar{y} _b \big\rvert, \qquad \text{Brier} = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)^2
$$

where $n_b$ is the number of samples in bin $b$, $\bar{p} _b$ is their mean predicted probability and $\bar{y} _b$ is their observed fraction of positives.

The figure shows the three typical shapes on synthetic data whose labels are drawn from known probabilities: an overconfident model's curve is flatter than the diagonal, because its predictions are more extreme than the truth, and an underconfident model's curve is steeper. All three rank the samples identically.

![Reliability diagrams and histograms of predicted probabilities for a calibrated, an overconfident and an underconfident model with the same ranking](../assets/calibration-shapes.png)

- **A model can rank well and still be badly calibrated.**

    AUC measures only the order of the scores, while calibration measures their values. Doubling every logit keeps the AUC but makes the probabilities overconfident.

- **Overfitting makes models overconfident.**

    A model that fits its training data too closely pushes its training probabilities towards 0 and 1, and on new data those confident predictions are wrong more often than they claim. Large neural networks trained to low cross-entropy are typically overconfident for the same reason. Strong regularization has the opposite effect, pulling probabilities towards the middle, and re-weighting the classes shifts them.

- **Platt scaling and temperature scaling fix calibration after training, without changing the ranking.**

    Platt scaling fits two numbers $a$ and $b$ on a held-out set so that $\sigma(a z + b)$ has the lowest cross-entropy, where $z$ is the model's logit. Temperature scaling is the special case $b = 0$: it divides the logits by a temperature $T = 1/a$, and for several classes it divides all the logits by the same $T$ before the softmax. When $a > 0$, both are increasing functions of the logit, so the AUC and the accuracy at the matching threshold are unchanged. Isotonic regression is a more flexible alternative that needs more held-out data.

- **ECE depends on the binning and hides errors in sparse bins.**

    Each bin is weighted by its number of samples. On imbalanced data most predictions fall in the lowest bins, so a large gap at high probabilities, where few samples lie, barely changes the ECE. The Brier score needs no bins and mixes calibration with how well the model separates the classes. Predicting the positive rate $\pi$ for every sample gives a Brier score of $\pi (1 - \pi)$, which is the score to beat.

**Example:** the overfitted model in [Code](#code) is overconfident: its Brier score of 0.056 is worse than the 0.055 of always predicting the positive rate. Platt scaling fitted on a validation set gives $a = 0.29$, which shrinks its logits, and reduces the ECE on the test set from 0.053 to 0.011 and the Brier score to 0.043, with the same AUC. The reliability diagram in [Code](#code) shows both.

**In ML:** probabilities that are passed on to other components must be calibrated, for example a detector's confidence used by a tracker, a grasp-success probability used to choose between grasps, or the uncertainty that decides when a robot asks for help (Phases 6 to 8).

### 6. Regression metrics

A regression model predicts a number $\hat{y}_i$ for each target $y_i$, and each metric below is computed from the errors $y_i - \hat{y}_i$.

#### MSE and RMSE

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y} _i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}
$$

Squaring makes large errors dominate: one error of 10 adds as much as one hundred errors of 1. A model trained with MSE predicts the conditional mean of $y$ given $\mathbf{x}$, because the constant $c$ that minimizes $\frac{1}{n} \sum_i (y_i - c)^2$ is the mean. RMSE is in the units of $y$, which makes it easier to read.

#### MAE

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y} _i \rvert
$$

Every error counts in proportion to its size, so outliers matter less than in MSE. A model trained with MAE predicts the conditional median, because the constant that minimizes the MAE has as many targets below it as above it. Its gradient is $\pm 1$ whatever the size of the error, so it does not shrink near the optimum.

**Example:** for the targets 1, 2, 3, 4 and 100, the constant with the lowest MSE is the mean, 22, and the constant with the lowest MAE is the median, 3. The single outlier moves the MSE answer far from most of the data, but does not move the MAE answer.

#### Huber loss

$$
L_\delta(e) = \frac{1}{2} e^2 \quad \text{if } \lvert e \rvert \leq \delta, \qquad L_\delta(e) = \delta \Big( \lvert e \rvert - \frac{1}{2} \delta \Big) \quad \text{otherwise}
$$

where $e = y - \hat{y}$. The Huber loss behaves like MSE for small errors and like MAE for large ones. Its gradient is $e$ when $\lvert e \rvert \leq \delta$ and $\pm \delta$ beyond, so an outlier pulls on the model with a bounded force, while small errors keep a gradient that shrinks to zero. The threshold $\delta$ is in the units of $y$. Object detectors use it, as smooth L1 with $\delta = 1$, for box regression (Phase 2).

#### R²

$$
R^2 = 1 - \frac{\sum_i (y_i - \hat{y} _i)^2}{\sum_i (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}}{\text{Var}(y)}
$$

The numerator is the squared error of the model and the denominator that of always predicting the mean $\bar{y}$. A perfect model scores 1, predicting the mean scores 0, and a model worse than the mean scores below 0.

- **For least squares, $R^2$ is the share of the variance of $y$ that the model explains.**

    On its training data, the total variation $\text{SS} _{\text{tot}} = \sum_i (y_i - \bar{y})^2$ splits exactly into an explained part $\text{SS} _{\text{reg}} = \sum_i (\hat{y} _i - \bar{y})^2$ and a residual part $\text{SS} _{\text{res}} = \sum_i (y_i - \hat{y} _i)^2$, so $\text{SS} _{\text{tot}} = \text{SS} _{\text{reg}} + \text{SS} _{\text{res}}$ and $R^2 = \text{SS} _{\text{reg}} / \text{SS} _{\text{tot}}$.

<details markdown="1">
<summary>Derivation: why the variation splits into explained and residual parts</summary>

1. Each target's deviation from the mean splits into the part the model predicts and the residual:

    $$\underbrace{y_i - \bar{y}} _{\text{distance from the mean}} = \underbrace{(\hat{y} _i - \bar{y})} _{\text{part the model predicts}} + \underbrace{(y_i - \hat{y} _i)} _{\text{residual}}$$

2. Squaring and summing gives the two sums plus a cross term, $2 \sum_i (\hat{y} _i - \bar{y})(y_i - \hat{y} _i)$. For least squares with a bias, this cross term is zero, because the residuals are orthogonal to every column of the design matrix, including the column of ones, and therefore to the predictions. This is the projection picture of [linear regression](linear-regression.md): $\hat{\mathbf{y}}$ is the projection of $\mathbf{y}$, and the squared lengths add up like Pythagoras.

    $$\sum_i (y_i - \bar{y})^2 = \sum_i (\hat{y} _i - \bar{y})^2 + \sum_i (y_i - \hat{y} _i)^2, \qquad \text{SS} _{\text{tot}} = \text{SS} _{\text{reg}} + \text{SS} _{\text{res}}$$

3. Dividing by $\text{SS} _{\text{tot}}$ turns the two parts into shares that sum to 1:

    $$1 = \underbrace{\frac{\text{SS} _{\text{reg}}}{\text{SS} _{\text{tot}}}} _{\text{explained share}} + \underbrace{\frac{\text{SS} _{\text{res}}}{\text{SS} _{\text{tot}}}} _{\text{unexplained share}} \quad \Rightarrow \quad R^2 = \frac{\text{SS} _{\text{reg}}}{\text{SS} _{\text{tot}}}$$

</details>

**Example:** for the inputs $x = 1, 2, 3, 4$ and the targets $y = 3, 6, 6, 9$, with mean $\bar{y} = 6$, the least-squares line is $\hat{y} = 1.5 + 1.8x$:

| $x$ | $y$ | $\hat{y}$ | $y - \bar{y}$ | $\hat{y} - \bar{y}$ (explained) | $y - \hat{y}$ (residual) |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 3.3 | −3 | −2.7 | −0.3 |
| 2 | 6 | 5.1 | 0 | −0.9 | 0.9 |
| 3 | 6 | 6.9 | 0 | 0.9 | −0.9 |
| 4 | 9 | 8.7 | 3 | 2.7 | 0.3 |

Squaring and summing each column gives $\text{SS} _{\text{tot}} = 18$, $\text{SS} _{\text{reg}} = 16.2$ and $\text{SS} _{\text{res}} = 1.8$, and indeed $16.2 + 1.8 = 18$. The line explains $16.2/18$, or 90%, of the variation, so $R^2 = 0.9$.

- **On test data, $R^2$ is a relative error, not a share.**

    On test data, or for a model not fitted by least squares with a bias, the cross term is generally not zero and the parts do not add up. $R^2$ is then the model's squared error relative to predicting the mean, which is why it can be negative.

- **$R^2$ has no units and grows with the spread of the targets.**

    It cannot be compared across datasets and does not say whether the errors are small enough for the task, so report RMSE or MAE alongside it.

**In ML:** choose the metric by what errors cost in the task, and train with the loss that matches it. A model trained with MSE predicts the average, which fails when there are several correct answers: a robot can pass an obstacle on the left or on the right, but the average of the two drives straight into it. This is why later phases use policies that predict all the possible actions instead of their average (Phase 6).

### 7. Validation protocol

A common split is 70% training, 15% validation and 15% test. With very large datasets the validation and test sets can be much smaller fractions, because a few thousand samples already estimate a metric precisely.

- **The data is split three ways, and the test set is used once.**

    The training set fits the weights, the validation set chooses the hyperparameters, the threshold and the calibration, and the test set gives the final estimate. Every decision made by looking at a set makes that set's score optimistic, so a test set used to choose between models stops measuring generalization.

- **k-fold cross-validation gives a less noisy estimate on small datasets.**

    The data is split into $k$ folds, usually 5 or 10, a new model is trained from scratch $k$ times, with each fold held out once, and the result is reported as the mean and standard deviation of the $k$ scores. The spread shows how much the score depends on the split. Stratified folds keep the class balance the same in every fold, which matters when a class is rare. Cross-validation costs $k$ trainings, and once it has chosen the hyperparameters, the final model is trained once on all the data.

    ![5-fold cross-validation: five training runs, each holding out a different fold and giving one score](../assets/kfold.png)

- **Data leakage makes validation scores too good.**

    Leakage is any information from the held-out data that reaches training. Common cases are preprocessing fitted on all the data, such as standardizing with the mean and standard deviation of the full dataset instead of the training set only, duplicates or near-duplicates across the split, and features that are only recorded after the moment of prediction, such as the gripper width after lifting when predicting whether a grasp will succeed.

- **The split must match how the model will be used.**

    Samples that are not independent must stay together: all frames of one recording, all images of one patient or all episodes in one scene go to the same side of the split. Time series are split by time, training on the past and testing on the future. Splitting correlated frames at random puts near-copies in both sets and overstates the score, which is a common mistake with robot and driving data.

### 8. Metrics in later phases

These are defined here because they are built from the same counts, and are covered in their own phases:

- **Intersection over union (IoU)** is the area of overlap between a predicted and a true box or mask, divided by the area of their union. A detection counts as a true positive when its IoU with an unmatched true object is above a threshold, often 0.5 (Phase 2).
- **Mean average precision (mAP)** for object detection is the AP of each class, averaged over the classes, and in COCO also over IoU thresholds from 0.5 to 0.95 (Phase 2).
- **Success rate** for a robot policy is the fraction of evaluation episodes that complete the task. It is a proportion estimated from few episodes, so it should be reported with its number of trials or a confidence interval: 8 successes in 10 trials has a 95% interval of roughly 0.49 to 0.94 (Phases 6 and 7).

## Code

[`evaluation.py`](../code/evaluation.py) computes the threshold metrics, the ROC and precision–recall curves with their areas, the Brier score, ECE and Platt scaling in PyTorch, and contains its own tests.

```bash
uv run python 01-classical-ml/code/evaluation.py   # add --save to rewrite the figures
uv run pytest 01-classical-ml
```

The ROC and precision–recall curves come from one sort and two cumulative sums:

```python
order = torch.argsort(scores, descending=True)
tps = torch.cumsum(y[order], 0)         # true positives above each threshold
fps = torch.cumsum(1 - y[order], 0)     # false positives above each threshold
tpr, fpr = tps / tps[-1], fps / fps[-1] # ROC curve (keep only the last index of tied scores)
precision, recall = tps / (tps + fps), tpr
```

The tests check every metric against scikit-learn, including scores with ties, check that the AUC equals the fraction of positive–negative pairs that are ranked correctly, check the numbers of the 10-sample example and the chance level of AP for a random ranking, and check that Platt scaling reduces the ECE without changing the AUC.

**Results.** The demo trains logistic regression without regularization on only 300 samples of a synthetic dataset with 40 features, 5.9% positives and 2% flipped labels, so that it overfits. Platt scaling is fitted on 5,000 validation samples, and every number is reported on 20,000 test samples:

| Metric | Value | Reference |
| --- | --- | --- |
| Accuracy | 93.1% | 94.1% for always predicting "negative" |
| Precision, recall, F1 at 0.5 | 0.42, 0.45, 0.43 | |
| ROC-AUC | 0.80 | 0.5 for a random ranking |
| Average precision | 0.43 | 0.059 for a random ranking |
| ECE before and after Platt scaling | 0.053 and 0.011 | 0 for perfect calibration |
| Brier score before and after Platt scaling | 0.056 and 0.043 | |

![ROC curve, precision–recall curve, and reliability diagram before and after Platt scaling](../assets/evaluation.png)

The ROC curve looks reasonable, while the precision–recall curve shows that precision is below 0.5 for most of the recall range. In the reliability diagram, the model before scaling predicts probabilities far above the observed frequencies. After Platt scaling, the low bins, which hold most of the samples, lie on the diagonal. The high bins hold few samples and remain off the diagonal, which barely affects the ECE, as section 5 explains.

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. -->

<details markdown="1">
<summary>Why is accuracy misleading on a dataset that is 99% negative, and what would you measure instead?</summary>

**Always predicting "negative" already scores 99%, so accuracy says almost nothing about the rare class.**

- Compare any accuracy with the majority-class baseline. A model can beat a weak baseline on accuracy while finding few positives, or even score below it while being useful.
- Measure precision and recall on the positive class at the chosen threshold, and the precision–recall curve with average precision across thresholds, whose chance level is the positive rate of 0.01.
- ROC-AUC is still useful for comparing rankings, but with many negatives a small false positive rate can hide a large number of false alarms.
- Choose the final threshold from the cost of each error or from a requirement such as a minimum precision, on validation data.

</details>

<details markdown="1">
<summary>What does ROC-AUC measure, and when would you use the precision–recall curve instead?</summary>

**AUC is the probability that a random positive is scored above a random negative; the precision–recall curve is better when positives are rare and false alarms matter.**

- AUC depends only on the ranking, so it ignores the threshold, the class balance and calibration. A random ranking scores 0.5.
- The false positive rate divides by the number of negatives, so with many negatives a large number of false positives still gives a small rate and a good-looking ROC curve.
- Precision divides by the number of predicted positives, so the precision–recall curve shows false alarms directly. A random ranking has an average precision close to the positive rate.
- Use the ROC curve when both classes matter equally or the class balance will change; use the precision–recall curve for rare-event detection.

</details>

<details markdown="1">
<summary>How would you choose the decision threshold for a classifier?</summary>

**From the costs of the two errors if they are known, otherwise from a requirement measured on validation data.**

- With calibrated probabilities, predicting positive is cheaper when $p \geq c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}})$. Equal costs give 0.5, and a miss that costs nine times as much as a false alarm gives 0.1.
- Without known costs, pick the threshold that meets a requirement, such as a minimum precision or a maximum false alarm rate, on the validation set.
- Report the result on the test set, and recompute the threshold if the class balance in deployment differs from the training data.

</details>

<details markdown="1">
<summary>What does it mean for a classifier to be well calibrated, and how would you check it?</summary>

**Among the samples given probability p, a fraction p is actually positive; a reliability diagram and the ECE check this on held-out data.**

- The reliability diagram bins the predictions by probability and plots the observed fraction of positives against the mean prediction in each bin. A calibrated model lies on the diagonal.
- The expected calibration error averages the gap between the two, weighted by the number of samples in each bin. The Brier score, the mean squared error of the probabilities, needs no bins.
- Calibration is separate from ranking: doubling every logit keeps the AUC but makes the model overconfident.
- ECE hides large gaps in bins with few samples, so look at the diagram and the bin counts, not only the number.

</details>

<details markdown="1">
<summary>Your model is overconfident. How do you fix it without retraining?</summary>

**Fit Platt scaling or temperature scaling on a held-out set; both rescale the logits without changing the ranking.**

- Temperature scaling divides the logits by one number $T$, chosen to minimize the cross-entropy on the validation set. An overconfident model gets $T > 1$. For several classes, the same $T$ divides all the logits before the softmax.
- Platt scaling fits $\sigma(a z + b)$, so it also corrects a shift in the probabilities. Isotonic regression is more flexible but needs more data.
- Both are increasing functions of the logit, so AUC and the ranking are unchanged. The calibration set must be separate from the test set.
- Overconfidence usually comes from overfitting, so stronger regularization, more data or early stopping also help, but they need retraining.

</details>

<details markdown="1">
<summary>What is data leakage, and how have you seen it inflate results?</summary>

**Leakage is information from the held-out data reaching training, which makes validation scores better than the deployed model will be.**

- Preprocessing fitted on all the data, such as standardization statistics, feature selection or oversampling done before the split.
- Correlated samples across the split: neighboring frames of one recording, several images of one object or one patient, or duplicates. Split by recording, scene, patient or time instead.
- Features that are only recorded after the moment of prediction, or that encode the label indirectly, such as an identifier that correlates with the class.
- Choosing hyperparameters or the threshold on the test set, which leaks the test set through the decisions.

</details>

<details markdown="1">
<summary>How do k-fold and stratified cross-validation work, and when is random splitting wrong?</summary>

**k-fold trains k new models from scratch, holding out each fold once, and averages the scores; random splitting is wrong whenever samples are not independent.**

- With $k$ folds, each sample is in the held-out fold exactly once, so all the data is used for both training and evaluation. The spread of the $k$ scores shows how much the result depends on the split.
- Stratified folds keep the class proportions the same in every fold, which keeps the scores comparable when a class is rare.
- Random splitting is wrong for time series, which must be split by time, and for grouped data such as frames of one driving sequence or episodes in one scene, which must be split by group.
- Hyperparameters chosen by cross-validation still need a final untouched test set, or nested cross-validation.

</details>

<details markdown="1">
<summary>A robot policy succeeds in 8 of 10 trials and another in 9 of 10. Is the second one better?</summary>

**Not shown: with 10 trials each, the uncertainty in each success rate is far larger than the difference.**

- A success rate from $n$ trials is a binomial proportion with a standard error of about $\sqrt{p(1 - p)/n}$, which is 0.13 for 8 of 10.
- The 95% interval for 8 of 10 is roughly 0.49 to 0.94, and for 9 of 10 roughly 0.60 to 0.98, so the intervals overlap almost entirely.
- Use more trials, the same set of initial conditions for both policies so that their results are paired, and report the number of trials with every success rate.

</details>

## References

- *An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani), sections 4.4 and 5.1 on classification error rates, the ROC curve and cross-validation.
- [Davis and Goadrich, *The Relationship Between Precision–Recall and ROC Curves*](https://doi.org/10.1145/1143844.1143874) (2006): one curve dominates another in ROC space exactly when it does in precision–recall space, and the precision–recall view shows more on imbalanced data.
- [Guo and others, *On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599) (2017): deep networks are overconfident, and temperature scaling fixes it with one parameter.
- [Niculescu-Mizil and Caruana, *Predicting Good Probabilities with Supervised Learning*](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf) (2005): which models are miscalibrated, and Platt scaling compared with isotonic regression.
- [scikit-learn user guide on model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html): definitions of every metric used here, including the step-wise average precision.
