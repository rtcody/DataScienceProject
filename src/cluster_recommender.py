import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
import numpy as np 
import matplotlib.pyplot as plt

clean_tracks = pd.read_csv('data/processed/tracks_clean.csv')

FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "mode", "duration_ms"]

x = clean_tracks[FEATURES]

#Need to scale the data to prevent certrian attributes 
# from having strong influence on the cluster making

scaler = StandardScaler()

x_scaled = scaler.fit_transform(x)


#expirementing w dif k means and a small sample of data
# that way it does not take forever to run

x_scaled_sample = x_scaled[0:10000]

kmeans2 = KMeans(n_clusters=2, random_state=67, n_init =5)
kmeans4 = KMeans(n_clusters=4, random_state=67, n_init =5)
kmeans6 = KMeans(n_clusters=6, random_state=67, n_init =5)
kmeans8 = KMeans(n_clusters=8, random_state=67, n_init =5)
kmeans10 = KMeans(n_clusters=10, random_state=67, n_init =5)
kmeans12 = KMeans(n_clusters=12, random_state=67, n_init =5)


kmeans2.fit(x_scaled_sample)
kmeans4.fit(x_scaled_sample)
kmeans6.fit(x_scaled_sample)
kmeans8.fit(x_scaled_sample)
kmeans10.fit(x_scaled_sample)
kmeans12.fit(x_scaled_sample)

sil_score_table = pd.DataFrame(
    {
        'k' : [2, 4, 6, 8, 10, 12],
        'silhouette_score' : [
            metrics.silhouette_score(x_scaled_sample, kmeans2.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans4.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans6.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans8.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans10.labels_),
            metrics.silhouette_score(x_scaled_sample, kmeans12.labels_)
                            ],
        'inertia' : [
            kmeans2.inertia_,
            kmeans4.inertia_,
            kmeans6.inertia_,
            kmeans8.inertia_,
            kmeans10.inertia_,
            kmeans12.inertia_
                     ]
    }
)


#Reused code to get sil score for dif sample sizes by just changing 
# sample size and renaming the title of chart, forgot to change it for 100k samples whoops
# not planning to rerun it since it takes long just over title 
plt.plot(sil_score_table['k'], sil_score_table['silhouette_score'])
plt.xticks(sil_score_table['k'])
plt.title('Silhouette Scores for Different K Values')
plt.xlabel('K Value')
plt.ylabel('Silhouette Score')
plt.show()

plt.plot(sil_score_table['k'],sil_score_table['inertia'])
plt.xticks(sil_score_table['k'])
plt.title('Inertia for Different K Values')
plt.xlabel('K Value')
plt.ylabel('Inertia')
plt.show()


