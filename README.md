# DataScienceProject
Class project for WSU CPT_S 475 (Data Science)

## Project layout

```
DataScienceProject/
├── data/
│   ├── features/              raw Kaggle CSVs
│   └── processed/             cleaned data
├── results/                   tables, plots and saved models, one folder per model
├── src/
│   ├── clean_data.py          data cleaning
│   ├── evaluation.py          shared data loading, split, metrics and plots
│   ├── baseline.py            Random, Popularity and Same Genre baselines
│   ├── autoencoder.py         autoencoder recommender
│   ├── pca_recommender.py     PCA recommender
│   ├── knn_recommender.py     KNN recommender
│   ├── rf_recommender.py      random forest recommender
│   ├── kmeans_recommender.py  K-Means recommender
│   ├── GM_recommender.py      Gaussian Mixture recommender
│   ├── metric_recommender.py  Metric recommender
│   └── demo.py                console demo
├── requirements.txt
├── .env
├── SpotifyRecommenderPresentation.pdf
├── CPTS475 Final Project Report.pdf
└── README.md
```

## Running the analysis

From the project root:

```
pip install -r requirements.txt 
python src/clean_data.py --Will download cleaned data from MongoDB rather than clean data.
python src/baseline.py
python src/autoencoder.py
python src/pca_recommender.py
python src/knn_recommender.py
python src/rf_recommender.py
python src/kmeans_recommender.py
python src/GM_recommender.py
python src/metric_recommender.py
python src/demo.py
```
