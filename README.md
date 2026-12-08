# Spotify Track Popularity Prediction

Final project for the Data Mining course.

**Team:**
- Aigerim Manat: Part 1 (data preprocessing) and Part 3 (modeling and evaluation)
- Kabidulla Akzhol: Part 2 (EDA and feature engineering)

## Project goal

We predict whether a Spotify track is popular or not. This is a binary classification task. A track is labeled popular ("is_popular" = 1) if its "popularity" is 50 or higher.

## Dataset

Spotify Tracks Dataset (Kaggle, by maharshipandya):
https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

The dataset has about 114000 tracks with audio features ("danceability", "energy", "valence", "tempo" and others), genre, artists and popularity score.

The dataset is included in this repository as "dataset.csv".

## Report and presentation

- Report: "report.pdf" (in this repository)
- Presentation: "presentation.pdf" (in this repository), online version: https://canva.link/b1ab63v1wh9j72v

## Repository structure

| File / folder | Description |
|---|---|
| jupyter_nb.ipynb | Main notebook with all three parts of the project |
| dataset.csv | Original dataset from Kaggle |
| features.csv | Dataset after feature engineering (output of Part 2) |
| clean.csv | Dataset after preprocessing (output of Part 1) |
| final_model.pkl | Saved final model (Gradient Boosting pipeline) |
| report.pdf | Final project report |
| presentation.pdf | Presentation slides for the defense |
| figures/ | All figures used in the report and presentation |
| requirements.txt | Python libraries needed to run the notebook |
| README.md | This file |


## Notebook structure

1. **Part 1. Data preprocessing:** data loading, checking missing values and duplicates, creating the target "is_popular", class balance check.
2. **Part 2. EDA and feature engineering:** distributions, correlations, statistical tests (t-test, chi-square, ANOVA), PCA, mutual information, new features such as "mood", "dance_energy", "n_artists", "is_collab".
3. **Part 3. Modeling and evaluation:** five models (Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting), hyperparameter tuning with GridSearchCV and RandomizedSearchCV, threshold tuning, permutation importance, final test results.

## How to run

1. Install Python 3.10 or higher.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Make sure "dataset.csv" is in the same folder as the notebook.
4. Open the notebook:
   ```
   jupyter notebook jupyter_nb.ipynb
   ```
5. Run all cells from top to bottom (Kernel > Restart & Run All).
6. The notebook saves the figures to the project folder. Copies of all figures are in "figures/".

## Results

The best model was Gradient Boosting (validation PR-AUC 0.7319). With the decision threshold set to 0.28, the results on the test set were:

| Metric | Value |
|---|---|
| Accuracy | 0.8117 |
| Precision | 0.6141 |
| Recall | 0.7750 |
| F1-score | 0.6852 |
| ROC-AUC | 0.8756 |
| PR-AUC | 0.7189 |

**Main findings:**
- Genre is the most important feature for the model.
- Audio features alone give a weaker result (ROC-AUC about 0.70), so popularity depends a lot on things that are not in the audio, such as genre and artist.
- We chose a lower threshold (0.28) to find more popular tracks (higher recall), even if a few more predictions are wrong.

## Research questions and answers

**RQ1: Can the popularity of a track be predicted from its audio features only?**

Only weakly. Logistic Regression with audio features has ROC-AUC 0.64, and Gradient Boosting with audio features reaches ROC-AUC 0.7016 and PR-AUC 0.4492.

**RQ2: How much do genre and artist information improve the prediction?**

They give the largest improvement. Adding the genre raises the ROC-AUC of Gradient Boosting from 0.7016 to 0.8700 and PR-AUC from 0.4492 to 0.7114. Adding the artist features raises them to 0.8761 and 0.7319. "track_genre" is the most important feature of the final model.

**RQ3: Do popular and non-popular tracks differ significantly in danceability, loudness and energy?**

Yes, but the differences are small. Welch t-tests show significant differences (p < 0.001) in all three features. Popular tracks are slightly more danceable (+0.0223) and louder (+0.29 dB), but slightly less energetic (-0.0260). The classes overlap a lot, so these features alone are not enough for prediction.

**RQ4: Is explicit content related to track popularity?**

Yes. Explicit tracks are popular more often (35.88% vs 25.56%), and the chi-square test shows a significant relationship (chi2 = 346.3651, p < 0.001). But only 8.65% of tracks are explicit, so "explicit" has a small importance in the final model (0.0048).

## Team contribution

| Member | Contribution |
|---|---|
| Aigerim Manat | Part 1 (preprocessing), Part 3 (modeling, tuning, evaluation), report, presentation |
| Kabidulla Akzhol | Part 2 (EDA, statistical tests, feature engineering), report sections on EDA, README |
